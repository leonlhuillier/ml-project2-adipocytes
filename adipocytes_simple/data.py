"""Load the lab data, remove duplicate crops, split train/val/test, rescale ndpi slides.

What is in `ground_truth_round_2/` (checked on 11 Nov 2026):
- train/images + train/masks: 263 files but only 130 different crops. Most crops exist twice,
  once with a UUID name (`010cdb72-..._r1.tif`) and once with a readable name (`350.tif_r1.tif`).
- test/images + test/masks: 29 files, 15 different crops.
- Masks are instance images (uint16): 0 = background, 1, 2, 3... = one adipocyte each.
  They look black in an image viewer because the values are tiny compared with 65535.
- Two image sources with different scales:
    * numbered slides (`NNN.tif`) and UUID slides: adipocytes ~24 px wide;
    * `H18....ndpi` slides: adipocytes ~93 px wide (4x bigger) -> we shrink them by 0.25.

A "crop" here is a plain dict:
    {"name", "folder", "image", "mask", "slide", "family", "scale", "missing"}
"""

import hashlib
from pathlib import Path

import numpy as np
import tifffile
from skimage.transform import rescale, resize

DATASET = "ground_truth_round_2"
SCALE = {"ndpi": 0.25, "numbered": 1.0, "uuid": 1.0}

# Crops whose mask is EMPTY although the image is full of adipocytes (missing annotation).
# They are removed from training/validation and reported separately on the test set.
MISSING_ANNOTATION = {
    ("test", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r1.tif"),
    ("train", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r5.tif"),
}


def find_data_dir():
    """Look for data/ground_truth_round_2 or 'data 2'/ground_truth_round_2 here or above."""
    here = Path(__file__).resolve().parent
    for folder in [here, *here.parents]:
        for sub in ["data", "data 2"]:
            if (folder / sub / DATASET).is_dir():
                return folder / sub / DATASET
    raise FileNotFoundError(f"Put the lab data in data/{DATASET}/")


def slide_of(filename):
    """Slide name = everything before the last '_rN' (e.g. '608.tif_r2.tif' -> '608.tif')."""
    return filename.rsplit("_r", 1)[0]


def is_uuid(slide):
    return len(slide) == 36


def family_of(slide):
    if ".ndpi" in slide:
        return "ndpi"
    if slide.split(".tif")[0].isdigit():
        return "numbered"
    return "uuid"


def pixel_hash(path):
    img = tifffile.imread(path)
    return hashlib.md5(img.tobytes() + str(img.shape).encode()).hexdigest()


def list_crops(data_dir=None):
    """List every different crop once (duplicates have identical pixels)."""
    data_dir = Path(data_dir or find_data_dir())

    # 1. group files by pixel content: same hash = same crop
    groups = {}
    for folder in ["train", "test"]:
        for path in sorted((data_dir / folder / "images").glob("*.tif")):
            groups.setdefault(pixel_hash(path), []).append((folder, path.name))

    # 2. a UUID slide name and a readable slide name sharing a crop are the same slide
    readable_name = {}
    for files in groups.values():
        slides = {slide_of(name) for _, name in files}
        readable = sorted(s for s in slides if not is_uuid(s))
        for s in slides:
            if is_uuid(s) and readable:
                readable_name[s] = readable[0]

    # 3. one dict per crop, keeping the readable file name when there is one
    crops = []
    for files in groups.values():
        files = sorted(files, key=lambda f: (is_uuid(slide_of(f[1])), f[1]))
        folder, name = files[0]
        slide = readable_name.get(slide_of(name), slide_of(name))
        crops.append({
            "name": name,
            "folder": folder,
            "image": data_dir / folder / "images" / name,
            "mask": data_dir / folder / "masks" / name,
            "slide": slide,
            "family": family_of(slide),
            "scale": SCALE[family_of(slide)],
            "missing": any(f in MISSING_ANNOTATION for f in files),
        })
    crops.sort(key=lambda c: (c["slide"], c["folder"], c["name"]))
    print(f"{sum(len(f) for f in groups.values())} files -> {len(crops)} unique crops")
    return crops


def split_crops(crops, val_frac=0.25, seed=42):
    """Keep the lab's test folder as test; randomly split the train crops 75% / 25% into
    train and val. Returns {image path: 'train' | 'val' | 'test'}.

    Warning: crops from the same slide can end up in both train and val/test, so the
    scores are optimistic (the crops are not independent samples)."""
    split = {}
    train_crops = []
    for c in crops:
        if c["folder"] == "test":
            split[c["image"]] = "test"
        else:
            train_crops.append(c)
    train_crops.sort(key=lambda c: str(c["image"]))
    np.random.default_rng(seed).shuffle(train_crops)
    n_val = round(len(train_crops) * val_frac)
    for i, c in enumerate(train_crops):
        split[c["image"]] = "val" if i < n_val else "train"
    return split


def load_image(path):
    return tifffile.imread(path)                       # RGB uint8 (H, W, 3)


def load_mask(path):
    return tifffile.imread(path).astype(np.int32)     # instances (H, W)


def rescale_pair(img, mask, factor):
    """Resize an image (smooth) and its mask (nearest neighbour, keeps object ids)."""
    if factor == 1.0:
        return img, mask
    img = rescale(img, factor, channel_axis=-1, anti_aliasing=True,
                  preserve_range=True).round().astype(np.uint8)
    if mask is not None:
        mask = rescale(mask, factor, order=0, anti_aliasing=False,
                       preserve_range=True).astype(np.int32)
    return img, mask


def resize_labels(labels, shape):
    """Bring a predicted instance image back to the original crop size."""
    if labels.shape == tuple(shape):
        return labels
    return resize(labels, shape, order=0, anti_aliasing=False,
                  preserve_range=True).astype(np.int32)


def load_split(crops, split, part, use_scale=True, drop_missing=False):
    """Return images X, masks Y and crop dicts for one part ('train', 'val' or 'test')."""
    X, Y, kept = [], [], []
    for c in crops:
        if split[c["image"]] != part or (drop_missing and c["missing"]):
            continue
        img, mask = load_image(c["image"]), load_mask(c["mask"])
        if use_scale:
            img, mask = rescale_pair(img, mask, c["scale"])
        X.append(img)
        Y.append(mask)
        kept.append(c)
    return X, Y, kept
