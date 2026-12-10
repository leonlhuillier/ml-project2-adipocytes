"""Evaluation metrics and the pavage count correction.

All functions take instance images: 0 = background, k > 0 = object k.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops

IOU_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


# ----------------------------------------------------------------------------- pixel level
def pixel_iou(gt, pred):
    """IoU of the 'adipocyte' pixels (all objects together). nan if both are empty."""
    a, b = gt > 0, pred > 0
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan


# ----------------------------------------------------------------------------- object level
def iou_matrix(gt, pred):
    """Matrix (n_true, n_pred) of the IoU between every true and every predicted object."""
    gt_ids = [i for i in np.unique(gt) if i > 0]
    pred_ids = [j for j in np.unique(pred) if j > 0]
    pred_index = {j: col for col, j in enumerate(pred_ids)}
    pred_area = dict(zip(*np.unique(pred, return_counts=True)))
    iou = np.zeros((len(gt_ids), len(pred_ids)))
    for row, i in enumerate(gt_ids):
        obj = gt == i
        labels_under, overlap = np.unique(pred[obj], return_counts=True)  # pred objects under i
        for j, inter in zip(labels_under, overlap):
            if j > 0:
                iou[row, pred_index[j]] = inter / (obj.sum() + pred_area[j] - inter)
    return iou


def match(gt, pred, thresh=0.5):
    """One-to-one matching of true and predicted objects (Hungarian algorithm).
    A pair is a true positive if IoU >= thresh."""
    iou = iou_matrix(gt, pred)
    n_true, n_pred = iou.shape
    tp = 0
    if n_true and n_pred:
        rows, cols = linear_sum_assignment(-iou)          # maximise the total IoU
        tp = int((iou[rows, cols] >= thresh).sum())
    fp, fn = n_pred - tp, n_true - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1}


def safe_div(a, b):
    return a / b if b else np.nan


def evaluate(gts, preds, threshs=IOU_THRESHOLDS):
    """Scores over a whole set of images.
    f1_pooled: add TP/FP/FN of all images, then compute F1 (every object counts the same).
    f1_mean_per_image: average of the per-image F1 (every image counts the same)."""
    out = {}
    for t in threshs:
        ms = [match(g, p, t) for g, p in zip(gts, preds)]
        tp, fp, fn = (sum(m[k] for m in ms) for k in ["tp", "fp", "fn"])
        out[t] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": safe_div(tp, tp + fp),
            "recall": safe_div(tp, tp + fn),
            "f1_pooled": safe_div(2 * tp, 2 * tp + fp + fn),
            "f1_mean_per_image": float(np.nanmean([m["f1"] for m in ms])),
        }
    out["pixel_iou_mean"] = float(np.nanmean([pixel_iou(g, p) for g, p in zip(gts, preds)]))
    out["count_abs_error_mean"] = float(np.mean(
        [abs(len(np.unique(p)) - len(np.unique(g))) for g, p in zip(gts, preds)]))
    out["fat_fraction_abs_error_mean"] = float(np.mean(
        [abs((p > 0).mean() - (g > 0).mean()) for g, p in zip(gts, preds)]))
    return out


def summary_line(name, res):
    r = res[0.5]
    return (f"{name:<34} F1@0.5={r['f1_pooled']:.3f}  precision={r['precision']:.3f}  "
            f"recall={r['recall']:.3f}  pixel IoU={res['pixel_iou_mean']:.3f}  "
            f"count error={res['count_abs_error_mean']:.1f} obj/crop")


# ----------------------------------------------------------------------------- pavage
def reference_area(labels):
    """Median area of 'normal' adipocytes: ignore objects touching the border (cut) and the
    10% biggest (often clusters). None if fewer than 5 objects."""
    h, w = labels.shape
    areas = np.array([p.area for p in regionprops(labels)
                      if p.bbox[0] > 0 and p.bbox[1] > 0 and p.bbox[2] < h and p.bbox[3] < w])
    if len(areas) < 5:
        return None
    return float(np.median(areas[areas <= np.percentile(areas, 90)]))


def pavage_count(labels, ref_area=None, cluster_factor=2.0, max_solidity=0.9, max_factor=10.0):
    """Count adipocytes, correcting for clusters of merged adipocytes (lost membranes).

    An object is a cluster if it is BIG (area > cluster_factor x ref) and IRREGULAR
    (solidity = area / convex area < max_solidity). A cluster counts round(area / ref).
    Objects bigger than max_factor x ref count 1 (usually slide background, not fat).
    cluster_factor=2 and max_solidity=0.9 were chosen on the validation set."""
    ref = ref_area or reference_area(labels)
    props = regionprops(labels)
    if ref is None:
        return len(props)
    count = 0
    for p in props:
        is_cluster = cluster_factor * ref < p.area <= max_factor * ref and p.solidity < max_solidity
        count += max(1, round(p.area / ref)) if is_cluster else 1
    return count


def simulate_lost_membranes(labels, frac=0.3, seed=0):
    """Merge a fraction of the adipocytes with their direct neighbours, to TEST the pavage
    (we know the true number of objects)."""
    rng = np.random.default_rng(seed)
    lab = labels.copy()
    ids = [i for i in np.unique(lab) if i]
    rng.shuffle(ids)
    used = set()
    for i in ids[: int(frac * len(ids))]:
        if i in used:
            continue
        obj = lab == i
        ring = ndi.binary_dilation(obj, iterations=3) & ~obj
        neighbours = set(np.unique(lab[ring])) - {0} - used
        if not neighbours:
            continue
        group = {i, *neighbours}
        merged = np.isin(lab, list(group))
        merged = ndi.binary_closing(merged, iterations=3) & (merged | (lab == 0))
        lab[merged] = i
        used |= group
    return relabel(lab)


def relabel(labels):
    """Renumber objects 1..n without gaps."""
    ids = np.unique(labels)
    lut = np.zeros(labels.max() + 1, dtype=np.int32)
    lut[ids[ids > 0]] = np.arange(1, (ids > 0).sum() + 1)
    return lut[labels]
