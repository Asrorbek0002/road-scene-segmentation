"""Train the U-Net road-scene segmenter and report metrics that survive scrutiny.

    python train.py                 # 8 fine-tuning epochs, the shipped settings
    python train.py --epochs 16
    python train.py --arch resnet18

Run data.py first, or let this script download the dataset itself.

Per-pixel accuracy is not enough here. Road, Building and Sky are 66% of all
pixels, so a model that predicts only those three already scores well. Mean IoU
over the classes that actually appear is the number that moves when the model
gets better at the things a car would need to see.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from config import (IMG_SIZE, METRICS_PATH, MODEL_ONNX, MODEL_ONNX_INT8,
                    MODEL_PKL, SEED, VALID_PCT)
from data import dataloaders, download, load_codes, void_index


def acc_camvid(pred, target, void=None):
    """Per-pixel accuracy with the Void class masked out.

    Void marks pixels the annotators could not identify. Scoring the model on
    them measures nothing -- there is no right answer to get.
    """
    target = target.squeeze(1)
    keep = target != (void if void is not None else void_index())
    return (pred.argmax(dim=1)[keep] == target[keep]).float().mean()


def confusion(predicted, truth, n_classes):
    """n x n confusion matrix, rows = ground truth, columns = prediction.

    Both arrays are plain integer masks read off disk, not fastai tensors.
    That matters: scoring through `learn.get_preds()` gave a slightly different
    set of "classes present" than reading the label PNGs did, and a metric
    whose denominator depends on which API produced the array is not a metric.
    Everything here -- training, the notebook, predict.py -- now counts pixels
    the same way.
    """
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (truth.ravel(), predicted.ravel()), 1)
    return matrix


def predict_masks(learn, files):
    """Class-index mask per file, straight through the model on CPU."""
    import torch
    from PIL import Image
    from config import MEAN, STD

    model = learn.model.eval()
    device = next(model.parameters()).device
    mean = np.array(MEAN, dtype=np.float32)
    std = np.array(STD, dtype=np.float32)

    out = []
    with torch.no_grad():
        for f in files:
            x = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0
            x = np.transpose((x - mean) / std, (2, 0, 1))[None]
            logits = model(torch.from_numpy(x).to(device))
            out.append(logits.argmax(dim=1)[0].cpu().numpy())
    return np.stack(out)


def load_truth(files, root):
    from PIL import Image
    from data import label_path
    return np.stack([np.array(Image.open(label_path(f, root))) for f in files])


def iou_from_confusion(matrix, codes, void):
    """Per-class IoU for every class that appears in the ground truth.

    A class the validation set never contains has an undefined IoU -- not zero.
    Averaging zeros for absent classes is how mean IoU gets quietly deflated.
    """
    keep = [i for i in range(len(codes)) if i != void and matrix[i].sum() > 0]
    ious = {}
    for i in keep:
        tp = matrix[i, i]
        fn = matrix[i].sum() - tp
        fp = matrix[:, i].sum() - tp - matrix[void, i]   # Void pixels are not errors
        denom = tp + fn + fp
        ious[codes[i]] = round(float(tp / denom), 4) if denom else 0.0
    return ious


def export_onnx(learn, path, quantized_path, size):
    """Plain-PyTorch ONNX, so inference needs neither fastai nor torch.

    dynamo=False for the same reason as the transport classifier: on torch 2.13
    the default exporter fails inside its opset converter and still writes a
    weightless file that loads happily and predicts nonsense.
    """
    model = learn.model.eval().cpu()
    dummy = torch.randn(1, 3, size[0], size[1])
    torch.onnx.export(
        model, dummy, path, export_params=True, opset_version=13,
        do_constant_folding=True, dynamo=False,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    if os.path.getsize(path) < 10_000_000:
        raise SystemExit(f"{path} is only {os.path.getsize(path)} bytes -- export lost the weights")
    sidecar = path + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(path, quantized_path, weight_type=QuantType.QUInt8)
    if torch.cuda.is_available():
        learn.model.cuda()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--arch", default="resnet34", choices=["resnet18", "resnet34", "resnet50"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-onnx", action="store_true", help="skip the ONNX export")
    args = p.parse_args()

    from fastai.vision.all import resnet18, resnet34, resnet50, unet_learner
    archs = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}

    torch.manual_seed(SEED)
    path = download()
    dls = dataloaders(path, batch_size=args.batch_size)
    codes = load_codes()
    void = void_index(codes)
    print(f"train {len(dls.train_ds)} / valid {len(dls.valid_ds)} images, "
          f"{len(codes)} classes\n")

    metric = lambda pred, targ: acc_camvid(pred, targ, void)
    metric.__name__ = "acc_camvid"
    learn = unet_learner(dls, archs[args.arch], metrics=metric)

    started = time.time()
    learn.fine_tune(args.epochs)
    minutes = (time.time() - started) / 60

    valid_files = list(dls.valid_ds.items)
    matrix = confusion(predict_masks(learn, valid_files),
                       load_truth(valid_files, path), len(codes))
    ious = iou_from_confusion(matrix, codes, void)
    mean_iou = float(np.mean(list(ious.values())))

    keep = np.arange(len(codes)) != void
    correct = int(np.trace(matrix)[()] - matrix[void, void])
    labelled = int(matrix[keep].sum())
    pixel_acc = 100 * correct / labelled

    print(f"\ntrained in {minutes:.1f} min")
    print(f"pixel accuracy (Void excluded): {pixel_acc:.2f}%")
    print(f"mean IoU over {len(ious)} present classes: {mean_iou:.4f}\n")
    print("per-class IoU:")
    for name, v in sorted(ious.items(), key=lambda kv: -kv[1]):
        share = 100 * matrix[codes.index(name)].sum() / labelled
        print(f"  {name:<18s} {v:.4f}   ({share:5.2f}% of pixels)")

    learn.export(MODEL_PKL)
    print(f"\nSaved learner -> {MODEL_PKL} ({os.path.getsize(MODEL_PKL) / 1e6:.0f} MB)")
    if not args.no_onnx:
        export_onnx(learn, MODEL_ONNX, MODEL_ONNX_INT8, IMG_SIZE)
        print(f"Saved ONNX    -> {MODEL_ONNX} ({os.path.getsize(MODEL_ONNX) / 1e6:.0f} MB)")
        print(f"Saved INT8    -> {MODEL_ONNX_INT8} ({os.path.getsize(MODEL_ONNX_INT8) / 1e6:.0f} MB)")

    with open(METRICS_PATH, "w") as f:
        json.dump({
            "architecture": args.arch,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "image_size": list(IMG_SIZE),
            "n_train": len(dls.train_ds),
            "n_valid": len(dls.valid_ds),
            "n_classes": len(codes),
            "classes_present": len(ious),
            "pixel_accuracy": round(pixel_acc, 2),
            "mean_iou": round(mean_iou, 4),
            "per_class_iou": ious,
            "pixel_share": {c: round(100 * float(matrix[codes.index(c)].sum()) / labelled, 3)
                            for c in ious},
            "train_minutes": round(minutes, 1),
            "valid_pct": VALID_PCT,
            "seed": SEED,
        }, f, indent=2)
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
