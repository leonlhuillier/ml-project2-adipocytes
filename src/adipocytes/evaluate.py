import numpy as np
from scipy.optimize import linear_sum_assignment


def object_ids(labels):
    """Find all positive object labels in an instance mask.

    Returns:
        An array of object IDs.
    """
    ids = np.unique(labels)
    return ids[ids > 0]


def iou_matrix(gt, pred):
    """IoU of every (true object, predicted object) pair, rows and columns in the order of
    object_ids(). The overlaps are counted in one pass with np.bincount.

    Returns:
        A matrix of IoU scores for ground-truth and predicted objects.
    """
    _, g = np.unique(gt, return_inverse=True)
    _, p = np.unique(pred, return_inverse=True)
    g, p = g.ravel(), p.ravel()
    n_g, n_p = g.max() + 1, p.max() + 1
    overlap = np.bincount(g * n_p + p, minlength=n_g * n_p).reshape(n_g, n_p)
    union = overlap.sum(1, keepdims=True) + overlap.sum(0, keepdims=True) - overlap
    iou = overlap / np.maximum(union, 1)
    return iou[int((gt == 0).any()):, int((pred == 0).any()):]     # drop the background row / column


def match(gt, pred):
    """One-to-one pairing of true and predicted objects maximising the total IoU (Hungarian
    algorithm). Returns the (true id, predicted id, IoU) of the pairs with IoU >= 0.5:
    they are the true positives (TP); the other objects are false positives / negatives.

    Returns:
        A list of matched ground-truth IDs, prediction IDs and IoU scores.
    """
    iou = iou_matrix(gt, pred)
    if not iou.size:
        return []
    rows, cols = linear_sum_assignment(-iou)
    ids_g, ids_p = object_ids(gt), object_ids(pred)
    return [(ids_g[r], ids_p[c], iou[r, c]) for r, c in zip(rows, cols) if iou[r, c] >= 0.5]


def score_image(gt, pred, host, family):
    """Everything the metrics need about one image. host = original crop (for the bootstrap).

    Returns:
        A dictionary of counts, matching scores and coverage values.
    """
    union = np.logical_or(gt > 0, pred > 0).sum()
    return {"host": host, "family": family,
            "n_true": len(object_ids(gt)), "n_pred": len(object_ids(pred)),
            "matched_ious": [float(iou) for *_, iou in match(gt, pred)],
            "pixel_iou": float(np.logical_and(gt > 0, pred > 0).sum() / union) if union else float("nan"),
            "fat_true": float((gt > 0).mean()), "fat_pred": float((pred > 0).mean())}


def metric(records, name, tau=0.5):
    """One score over a set of images. Object counts are pooled over the images (each adipocyte
    counts the same); pixel IoU is averaged over images. A pair matched at IoU 0.5 is a TP at a
    stricter tau if its IoU >= tau (a pair above 0.5 is unique, so the matching does not change).

    Returns:
        The requested metric value.
    """
    tp = sum(sum(iou >= tau for iou in r["matched_ious"]) for r in records)
    n_true, n_pred = sum(r["n_true"] for r in records), sum(r["n_pred"] for r in records)
    if name == "f1":
        return 2 * tp / (n_true + n_pred) if n_true + n_pred else float("nan")
    if name == "precision":
        return tp / n_pred
    if name == "recall":
        return tp / n_true
    if name == "pixel_iou":
        return float(np.nanmean([r["pixel_iou"] for r in records]))
    if name == "matched_iou":
        return float(np.mean([iou for r in records for iou in r["matched_ious"]]))
    if name == "count_error":
        return float(np.mean([abs(r["n_pred"] - r["n_true"]) for r in records]))
    if name == "fat_error":
        return float(np.mean([abs(r["fat_pred"] - r["fat_true"]) for r in records]))
    raise ValueError(name)


def bootstrap(records, name, tau=0.5, minus=None, n_boot=2000, seed=0):
    """Value and 95% interval of a metric (or of the paired difference with the records `minus`
    of another method on the same images), resampling the original crops with replacement:
    copies of one crop are not independent, so they are always drawn together.

    Returns:
        The metric value and its lower and upper 95% interval bounds.
    """
    hosts = sorted({r["host"] for r in records})
    by_host = {h: [r for r in records if r["host"] == h] for h in hosts}
    by_host_minus = {h: [r for r in minus if r["host"] == h] for h in hosts} if minus else None

    def value(chosen):
        """Calculate the metric, or paired metric difference, for selected crops.

        Returns:
            The metric value or paired difference.
        """
        v = metric([r for h in chosen for r in by_host[h]], name, tau)
        return v - metric([r for h in chosen for r in by_host_minus[h]], name, tau) if minus else v

    rng = np.random.default_rng(seed)
    draws = [value([hosts[i] for i in rng.integers(0, len(hosts), len(hosts))]) for _ in range(n_boot)]
    return value(hosts), tuple(np.nanpercentile(draws, [2.5, 97.5]))
