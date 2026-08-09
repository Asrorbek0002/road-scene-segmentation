"""Fetching CamVid Tiny and turning it into DataLoaders.

    python data.py        # download and report what arrived

The dataset is 2.3 MB and fastai keeps it in ~/.fastai/data. This module
copies `codes.txt` into the project so inference knows the class names without
needing fastai or the dataset installed.
"""

import os
import shutil

import numpy as np

from config import CODES_PATH, DATA_DIR, SEED, VALID_PCT, VOID_CLASS


def download():
    """Fetch CAMVID_TINY via fastai and return its path."""
    from fastai.data.external import URLs, untar_data
    path = untar_data(URLs.CAMVID_TINY)
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CODES_PATH):
        shutil.copy(path / "codes.txt", CODES_PATH)
    return path


def load_codes(path=CODES_PATH):
    """Class names, in the order the model's output channels are in."""
    return [str(c) for c in np.loadtxt(path, dtype=str)]


def void_index(codes=None):
    return (codes or load_codes()).index(VOID_CLASS)


def label_path(image_file, root):
    """CamVid pairs images/<name>.png with labels/<name>_P.png."""
    return root / "labels" / f"{image_file.stem}_P{image_file.suffix}"


def dataloaders(path, batch_size=8, valid_pct=VALID_PCT, seed=SEED):
    """Segmentation DataLoaders, normalised the way the encoder expects.

    The Normalize transform is spelled out rather than left implicit.
    `unet_learner` adds ImageNet normalisation to whatever dataloaders it is
    handed, so a model trained through it and then evaluated on a *fresh*
    un-normalised set of the same dataloaders scores 9 points worse -- which
    looks like a broken export rather than a missing transform.
    """
    from fastai.vision.all import (Normalize, SegmentationDataLoaders,
                                   get_image_files, imagenet_stats)

    # Two reproducibility traps, both silent.
    #
    # `from_label_func` takes `valid_pct` and `seed` directly -- it has no
    # `splitter` parameter, so passing one lands in **kwargs and is dropped.
    # The split then runs unseeded and every "identical" run validates on
    # different frames.
    #
    # And `get_image_files` walks the directory with os.scandir, whose order
    # is whatever the filesystem hands back. Seeding a shuffle of an unordered
    # list is not reproducible either, hence the sort.
    fnames = sorted(get_image_files(path / "images"))

    return SegmentationDataLoaders.from_label_func(
        path, bs=batch_size,
        fnames=fnames,
        label_func=lambda f: label_path(f, path),
        codes=np.loadtxt(path / "codes.txt", dtype=str),
        valid_pct=valid_pct,
        seed=seed,
        batch_tfms=[Normalize.from_stats(*imagenet_stats)],
    )


def main():
    path = download()
    from fastai.vision.all import get_image_files
    files = get_image_files(path / "images")
    codes = load_codes()
    print(f"dataset : {path}")
    print(f"images  : {len(files)}")
    print(f"classes : {len(codes)}  (Void is index {void_index(codes)})")
    print(f"codes   : copied to {CODES_PATH}")

    from PIL import Image
    im = Image.open(files[0])
    print(f"size    : {im.size[0]}x{im.size[1]}")

    # How much of the data is actually usable signal?
    counts = np.zeros(len(codes), dtype=np.int64)
    for f in files:
        counts += np.bincount(np.array(Image.open(label_path(f, path))).ravel(),
                              minlength=len(codes))
    total = counts.sum()
    void = counts[void_index(codes)]
    print(f"\nlabelled pixels: {total - void:,} of {total:,} "
          f"({100 * (total - void) / total:.1f}%; the rest is Void)")
    print("\nmost common classes:")
    for i in np.argsort(counts)[::-1][:8]:
        print(f"  {codes[i]:<16s} {100 * counts[i] / total:5.2f}%")


if __name__ == "__main__":
    main()
