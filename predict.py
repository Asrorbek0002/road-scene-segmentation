"""Segment a road scene with the exported ONNX model. No fastai, no PyTorch.

    python predict.py samples/scene1.png
    python predict.py samples/*.png --out-dir predictions
    python predict.py photo.jpg --model segmentation_model.onnx   # full precision

Writes a three-panel PNG next to each input: the frame, the predicted mask,
and the mask blended over the frame.
"""

import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

from config import (IMG_SIZE, MEAN, MODEL_ONNX_INT8, PALETTE, SAMPLES_DIR, STD)
from data import load_codes

_session = None


def session(model_path=MODEL_ONNX_INT8):
    global _session
    if _session is None:
        if not os.path.exists(model_path):
            sys.exit(f"Model not found: {model_path}\nRun `python train.py` first.")
        _session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return _session


def preprocess(img):
    """PIL image -> NCHW float32, matching what fastai fed the encoder."""
    img = img.convert("RGB").resize((IMG_SIZE[1], IMG_SIZE[0]), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return np.transpose(x, (2, 0, 1))[np.newaxis].astype(np.float32)


def segment(img, model_path=MODEL_ONNX_INT8):
    """PIL image -> (class-index mask HxW, per-class pixel share)."""
    sess = session(model_path)
    logits = sess.run(None, {sess.get_inputs()[0].name: preprocess(img)})[0][0]
    mask = logits.argmax(axis=0).astype(np.uint8)
    codes = load_codes()
    counts = np.bincount(mask.ravel(), minlength=len(codes))
    share = {codes[i]: 100 * counts[i] / mask.size
             for i in np.argsort(counts)[::-1] if counts[i]}
    return mask, share


def colourise(mask, codes=None):
    """Class-index mask -> RGB image, using the fixed palette from config."""
    codes = codes or load_codes()
    lut = np.array([PALETTE.get(c, (0, 0, 0)) for c in codes], dtype=np.uint8)
    return Image.fromarray(lut[mask])


def panel(img, mask, scale=3):
    """Original | mask | blend, side by side and scaled up for readability."""
    h, w = mask.shape
    original = img.convert("RGB").resize((w, h), Image.BILINEAR)
    coloured = colourise(mask)
    blend = Image.blend(original, coloured, 0.55)

    out = Image.new("RGB", (w * 3 + 8, h), (255, 255, 255))
    for i, part in enumerate((original, coloured, blend)):
        out.paste(part, (i * (w + 4), 0))
    return out.resize((out.width * scale, out.height * scale), Image.NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=MODEL_ONNX_INT8)
    p.add_argument("--out-dir", default=SAMPLES_DIR)
    p.add_argument("--top", type=int, default=5, help="how many classes to list")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.images:
        try:
            img = Image.open(path)
        except Exception as e:
            print(f"{os.path.basename(path)}: {e}")
            continue
        mask, share = segment(img, args.model)
        out_path = os.path.join(args.out_dir,
                                f"{os.path.splitext(os.path.basename(path))[0]}_segmented.png")
        panel(img, mask).save(out_path)

        print(f"\n{os.path.basename(path)}  ({img.size[0]}x{img.size[1]})")
        for name, pct in list(share.items())[:args.top]:
            print(f"  {name:<16s} {pct:5.1f}%")
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
