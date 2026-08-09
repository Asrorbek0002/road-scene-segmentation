<div align="center">

# 🛣️ Road-Scene Segmentation

**82% of pixels correct. Zero pedestrians found.**

A U-Net over a pretrained ResNet-34 labelling every pixel of a driving-camera frame, on
fastai's CamVid Tiny. Exported to a 41 MB INT8 ONNX model that runs at 39 fps on a CPU.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![fastai](https://img.shields.io/badge/fastai-2.8-012B5D?style=flat-square)](https://docs.fast.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

![Two validation frames shown as input, ground truth and prediction; pixel accuracy of 81.6% against a mean IoU of 0.180; per-class IoU showing six classes learned and eighteen at zero; and Pedestrian, Bicyclist, Child, TrafficLight, SignSymbol and Column_Pole all at IoU 0.000](images/results.png)

</div>

---

## 📖 Overview

Semantic segmentation is the perception task underneath a self-driving stack: not *is there
a car in this image*, but *which pixels are car*. This project trains one on
[CamVid](http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) — road scenes filmed
from a moving vehicle in Cambridge — using fastai's 100-frame `CAMVID_TINY` subset.

| | |
|---|---|
| **Architecture** | U-Net decoder on an ImageNet-pretrained ResNet-34 encoder |
| **Data** | 100 frames at 128 × 96, 80 train / 20 validation, 32 classes |
| **Training** | `fine_tune(8)` — 1 frozen epoch, then 8 unfrozen |
| **Pixel accuracy** | **81.6%** (Void excluded) |
| **Mean IoU** | **0.180** over the 24 classes present |
| **Deployment** | 41 MB INT8 ONNX, 25.5 ms per frame on CPU (39 fps) |
| **Training time** | ~1 minute on a GPU |

## 📊 Results

The two numbers disagree, and the disagreement is the whole point.

| Metric | Value |
|---|---|
| Pixel accuracy (Void excluded) | **81.6%** |
| Mean IoU over 24 present classes | **0.180** |
| Classes with IoU above 0.01 | **7 of 24** |

Per class:

| Class | IoU | Share of pixels |
|---|---|---|
| Sky | 0.901 | 17.4% |
| Road | 0.872 | 28.1% |
| Building | 0.610 | 20.4% |
| Sidewalk | 0.603 | 7.0% |
| Tree | 0.516 | 13.0% |
| Car | 0.472 | 3.8% |
| **everything else (18 classes)** | **0.000** | 10.3% |

Road, Building and Sky alone are **two thirds of every pixel in the dataset**. A model that
predicts only those three, plus sidewalk, tree and car, already gets four pixels in five
right — which is exactly what this one does.

### What it cannot see

| Class | IoU | Share of pixels |
|---|---|---|
| Pedestrian | **0.000** | 0.84% |
| Bicyclist | **0.000** | 0.63% |
| Child | **0.000** | 0.01% |
| TrafficLight | **0.000** | 0.25% |
| SignSymbol | **0.000** | 0.06% |
| Column_Pole | **0.000** | 0.87% |

Look at the second row of the figure: the ground-truth mask has a cyclist in cyan and
several poles picked out, and the prediction contains none of them. **A perception model
that cannot see pedestrians is not a perception model.** That is not a bug in this code —
it is what 100 training frames at 128 × 96 buys you, and reporting it is the honest thing
to do.

> Run-to-run spread across five training runs: pixel accuracy **78.7% – 82.5%**, mean IoU
> **0.166 – 0.192**. With 20 validation frames and non-deterministic cuDNN kernels, treat
> ~81% and ~0.18 as the figures, not the exact decimals.

---

## 🐛 Three silent traps in the setup

The original version of this project built its dataloaders in four lines. Three things went
wrong in them, none of which raises an error.

### `from_label_func` has no `splitter` parameter

```python
SegmentationDataLoaders.from_label_func(path, fnames, label_func,
                                        valid_pct=0.2, seed=None, codes=None, ...)
```

It takes `valid_pct` and `seed` **directly**. Hand it a `RandomSplitter(seed=42)` and the
argument lands in `**kwargs` and is dropped — the split runs unseeded, and every
"reproducible" run validates on different frames.

### `get_image_files` does not sort

It walks the directory with `os.scandir`, whose order is whatever the filesystem returns.
Seeding a shuffle of an unordered list is not reproducible either. Both fixes are in
[`data.py`](data.py):

```python
fnames = sorted(get_image_files(path / "images"))
...
valid_pct=valid_pct, seed=seed,          # where they are actually read
```

Between them, these two cost an hour of chasing metrics that would not reproduce between
two processes — the class count kept moving, which moves the denominator of mean IoU.

### `unet_learner` normalises behind your back

It adds ImageNet normalisation to whatever dataloaders it is given. Train through it, then
evaluate on a *freshly built* set of the same dataloaders, and the model scores **nine
points worse** — which looks exactly like a broken ONNX export rather than a missing
transform. `data.dataloaders()` now spells `Normalize.from_stats(*imagenet_stats)` out.

### And one more: Void

CamVid labels pixels the annotators could not identify as `Void` — 3.4% of the dataset.
fastai's default `accuracy` metric counts them, which measures nothing, since there is no
right answer to get. Every number here masks them out first.

---

## 🧠 How It Works

```mermaid
flowchart LR
    A["Frame<br/>128x96 RGB"] --> B["ImageNet<br/>normalisation"]
    B --> C["ResNet-34 encoder<br/>pretrained"]
    C --> D["U-Net decoder<br/>skip connections"]
    D --> E["32 logits<br/>per pixel"]
    E --> F["argmax"]
    F --> G["Class mask<br/>96 x 128"]
    G --> H["Palette overlay"]
```

A U-Net downsamples through the encoder and then upsamples back, wiring each decoder stage
to the encoder stage of matching resolution. Those skip connections are what let the output
keep sharp edges: the deep layers know *what* the region is, the shallow ones still know
*where* it starts.

### Three ways to ship it

| Format | Size | CPU speed | Pixel accuracy | Agreement with fastai |
|---|---|---|---|---|
| `segmentation_model.pkl` | 166 MB | needs fastai + torch | 81.6% | — |
| `segmentation_model.onnx` | 165 MB | 31 ms (32 fps) | 81.6% | **100.00%** |
| **`segmentation_model_int8.onnx`** | **41 MB** | **25.5 ms (39 fps)** | 81.6% | 98.0% |

The INT8 model is four times smaller *and* faster, and disagrees with the full-precision one
on 2% of pixels — almost all of them on class boundaries. It is the one committed here.

> **`dynamo=False` is not optional.** On torch 2.13 the default ONNX exporter fails inside
> its opset version converter and still writes a file — a graph with no weights in it, which
> loads without complaint and predicts nonsense. [`train.py`](train.py) uses the legacy
> exporter and asserts the result is at least 10 MB.

---

## 🚀 Installation

```bash
git clone https://github.com/Asrorbek0002/road-scene-segmentation.git
cd road-scene-segmentation

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install numpy pillow onnxruntime
```

Three packages is all inference needs. `segmentation_model_int8.onnx` ships with the
repository, so segmentation works immediately — no training and no dataset download.

For training, install everything: `pip install -r requirements.txt`.

---

## ▶️ Usage

```bash
python predict.py samples/scene1.png
python predict.py samples/*.png --out-dir predictions
python predict.py frame.jpg --model segmentation_model.onnx   # full precision
```

```
scene1.png  (128x96)
  Building          40.5%
  Road              33.6%
  Car               12.6%
  Sky               10.8%
  Sidewalk           2.5%
  -> samples/scene1_segmented.png
```

Each run writes a three-panel PNG: the frame, the predicted mask, and the mask blended over
the frame.

### From your own code

```python
from PIL import Image
from predict import segment, colourise

mask, share = segment(Image.open("frame.png"))
colourise(mask).save("mask.png")
print(share)          # {'Building': 40.5, 'Road': 33.6, ...}
```

---

## 🏋️ Retraining

```bash
pip install -r requirements.txt      # adds fastai, PyTorch and Jupyter

python data.py       # downloads CamVid Tiny (2.3 MB) and reports what arrived
python train.py      # ~1 minute on a GPU
python train.py --epochs 20 --arch resnet50
```

`train.py` writes the fastai learner, both ONNX exports, and `metrics.json`.
[`notebook.ipynb`](notebook.ipynb) walks through the same pipeline with the confusion
matrix, the per-class table and the sample predictions plotted inline.

---

## 📂 Project Structure

```text
road-scene-segmentation/
├── config.py                      # Paths, image size, class palette, Void handling
├── data.py                        # Download, reproducible split, dataloaders
├── train.py                       # Train, score (IoU + masked accuracy), export ONNX
├── predict.py                     # ONNX inference + overlay rendering
├── notebook.ipynb                 # The same pipeline, explained, with outputs
├── segmentation_model_int8.onnx   # Trained model, 41 MB (committed)
├── data/codes.txt                 # Class names, so inference needs no dataset
├── metrics.json                   # Written by train.py
├── samples/                       # Four validation frames + their labels
├── images/results.png             # The figure above
├── requirements.txt               # Inference deps, plus training deps marked with a comment
├── .gitignore
└── LICENSE
```

`config.py` holds everything training and inference must agree on — image size,
normalisation, the class palette — so the two cannot drift apart.

Not committed: the 166 MB pickle and the 165 MB full-precision ONNX (both rebuilt by
`python train.py` in about a minute), and `~/.fastai/data` where the dataset lives.

---

## ⚠️ Limitations

- **It cannot see people.** Pedestrian, Bicyclist and Child are all at IoU 0.000. Nothing
  here belongs anywhere near a vehicle.
- **100 frames.** CamVid Tiny is a teaching subset. The full CamVid has 701 annotated
  frames at 960 × 720; Cityscapes has 5,000 at 2048 × 1024.
- **128 × 96 input.** A pedestrian forty metres away is a handful of pixels at this
  resolution — the information is not in the image to begin with.
- **Validation, not test.** The 20 held-out frames guided the epoch count, so the reported
  numbers are mildly optimistic. And 20 frames is a small enough sample that the run-to-run
  spread above (nearly four points) swamps most differences you might want to measure.
- **Frames are not independent.** CamVid is video: consecutive frames of the same street
  land in both splits, so the validation set is easier than genuinely unseen roads would be.
- **One city, daylight, dry.** No night, no rain, no snow, no other country's road markings.
- **No temporal consistency.** Each frame is segmented alone; a real stack would use the
  previous frames.

## 🎯 Future Improvements

- Train on the **full CamVid** or **Cityscapes** — the single biggest change available
- **Class-weighted loss** or focal loss, so rare classes stop being free to ignore
- **Higher input resolution**, which is what small objects actually need
- Report the **confusion matrix** for the six learned classes — what does Car become?
- **Augmentation** (`aug_transforms`) — flips, lighting, warping
- **Split by video sequence** rather than by frame, for an honest validation set
- A **lighter decoder** (MobileNetV3 / DeepLabV3+) for genuine embedded deployment

---

## 👨‍💻 Author

**Asrorbek Abdurazoqov**

AI Engineer | Python Developer

GitHub: [@Asrorbek0002](https://github.com/Asrorbek0002)

## 🙏 Credits

Dataset: **CamVid** — Brostow, Fauqueur & Cipolla, *[Semantic Object Classes in Video: A
High-Definition Ground Truth Database](https://doi.org/10.1016/j.patrec.2008.04.005)*
(2009), University of Cambridge. Distributed here in the 100-frame form fastai ships as
`URLs.CAMVID_TINY`.

Architecture: **U-Net** — Ronneberger, Fischer & Brox, *[U-Net: Convolutional Networks for
Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)* (2015).

## 📄 License

Released under the [MIT License](LICENSE). CamVid carries its own terms.
