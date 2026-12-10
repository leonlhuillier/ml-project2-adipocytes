"""Two baselines without deep learning. Both find the 'fat' pixels, then separate touching
adipocytes with a watershed on the distance map.

1. threshold : fat = pixels whiter than 215 (threshold chosen on the validation set)
2. logreg    : fat = pixels a logistic regression (course, lecture 'Logistic Regression')
               classifies as fat, from the colour of the pixel and of its neighbourhood

Run (from this folder):  python baseline.py   -> results/baselines.json
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label
from skimage.morphology import disk, opening
from skimage.segmentation import watershed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import list_crops, load_image, load_mask, load_split, rescale_pair, resize_labels, split_crops
from metrics import evaluate, relabel, summary_line

ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- fat -> objects
def fat_to_instances(fat, min_diameter=10, min_distance=13, remove_border_blobs=True):
    """Turn a binary fat mask into separate adipocytes (distance transform + watershed)."""
    fat = opening(fat, disk(1))                            # cut thin bridges
    min_area = int(np.pi * (min_diameter / 2) ** 2)
    comp = label(fat)
    sizes = np.bincount(comp.ravel())
    fat = fat & (sizes[comp] > min_area) & (comp > 0)      # remove small white spots
    dist = ndi.distance_transform_edt(fat)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=label(fat), exclude_border=False)
    markers = np.zeros(fat.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)   # one seed per adipocyte
    labels = watershed(-dist, markers, mask=fat)
    if remove_border_blobs:
        # a very large white region touching the border is usually the glass, not fat
        sizes = np.bincount(labels.ravel())
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        for r in border:
            if r and sizes[r] > 40 * min_area:
                labels[labels == r] = 0
    return relabel(labels)


def threshold_segmentation(img, thresh=215, min_distance=13):
    """Baseline 1: images must be at the harmonised scale (adipocytes ~24 px)."""
    gray = img.astype(float).mean(axis=-1)
    return fat_to_instances(gray > thresh, min_distance=min_distance)


# ----------------------------------------------------------------------------- logistic regression
def pixel_features(img):
    """Per-pixel features: RGB, and RGB blurred at 2 scales (neighbourhood colour).
    Returns an array (H*W, 9)."""
    x = img.astype(np.float32) / 255
    feats = [x] + [ndi.gaussian_filter(x, sigma=(s, s, 0)) for s in (2, 4)]
    return np.concatenate(feats, axis=-1).reshape(-1, 9)


def fit_logreg(images, masks, n_pixels=2000, seed=0):
    """Fit fat (mask > 0) vs not-fat on random pixels of the training crops."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for img, mask in zip(images, masks):
        f = pixel_features(img)
        idx = rng.choice(len(f), size=n_pixels, replace=False)
        X.append(f[idx])
        y.append(mask.reshape(-1)[idx] > 0)
    X, y = np.concatenate(X), np.concatenate(y)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X), y)
    return scaler, model


def logreg_segmentation(img, scaler, model, prob_thresh=0.5, min_distance=13):
    prob = model.predict_proba(scaler.transform(pixel_features(img)))[:, 1]
    return fat_to_instances(prob.reshape(img.shape[:2]) > prob_thresh, min_distance=min_distance)


# ----------------------------------------------------------------------------- run
def predict_test(segment, crops):
    """Segment each crop at the harmonised scale, compare at the original size."""
    gts, preds = [], []
    for c in crops:
        img, gt = load_image(c["image"]), load_mask(c["mask"])
        small, _ = rescale_pair(img, None, c["scale"])
        preds.append(resize_labels(segment(small), gt.shape))
        gts.append(gt)
    return gts, preds


def f1(gts, preds):
    return evaluate(gts, preds, threshs=(0.5,))[0.5]["f1_pooled"]


def main():
    crops = list_crops()
    split = split_crops(crops)
    X_trn, Y_trn, _ = load_split(crops, split, "train", drop_missing=True)
    X_val, Y_val, _ = load_split(crops, split, "val", drop_missing=True)
    _, _, c_tst = load_split(crops, split, "test")

    # choose the logistic-regression probability threshold on the VALIDATION set.
    # The best one is low (~0.2): fat is the minority class and many white areas are not
    # annotated (glass, partly annotated crops), so the predicted probabilities stay small.
    scaler, model = fit_logreg(X_trn, Y_trn)
    val_f1 = {}
    for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        preds = [logreg_segmentation(x, scaler, model, t) for x in X_val]
        val_f1[t] = f1(Y_val, preds)
        print(f"logreg prob_thresh={t}: val F1@0.5 = {val_f1[t]:.3f}")
    best_t = max(val_f1, key=val_f1.get)

    methods = {
        "threshold_watershed": lambda img: threshold_segmentation(img),
        "logreg_watershed": lambda img: logreg_segmentation(img, scaler, model, best_t),
    }
    keep = [i for i, c in enumerate(c_tst) if not c["missing"]]
    results = {}
    for name, segment in methods.items():
        gts, preds = predict_test(segment, c_tst)
        res = evaluate(gts, preds)
        res_clean = evaluate([gts[i] for i in keep], [preds[i] for i in keep])
        print(summary_line(name, res))
        print(summary_line(name + " (no unannotated)", res_clean))
        results[name] = {"test": {str(k): v for k, v in res.items()},
                         "test_clean": {str(k): v for k, v in res_clean.items()}}
    results["logreg_watershed"]["prob_thresh"] = best_t
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(results, open(ROOT / "results" / "baselines.json", "w"), indent=2)


if __name__ == "__main__":
    main()
