"""Visualisations : instances en couleurs aléatoires et contours vérité terrain / prédiction."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries


def random_cmap(n: int = 2048, seed: int = 3) -> ListedColormap:
    """Une couleur aléatoire par numéro d'objet (0 = fond, transparent via masked array)."""
    rng = np.random.default_rng(seed)
    colors = rng.uniform(0.25, 1.0, size=(n, 3))
    return ListedColormap(colors)


def show_instances(ax, img, labels, alpha=0.55, title=None):
    """Image + chaque instance remplie d'une couleur aléatoire."""
    ax.imshow(img)
    lab = np.ma.masked_where(labels == 0, labels % 2048)
    ax.imshow(lab, cmap=random_cmap(), alpha=alpha, interpolation="nearest",
              vmin=0, vmax=2047)
    ax.set_title(title or f"{len(np.unique(labels)) - 1} objets")
    ax.axis("off")


def overlay_contours(img, gt=None, pred=None, gt_color=(0.0, 1.0, 0.0),
                     pred_color=(1.0, 0.0, 1.0)) -> np.ndarray:
    """Renvoie une image RGB avec les contours vérité terrain (vert) et prédits (magenta)."""
    out = img.astype(float) / 255 if img.dtype == np.uint8 else img.astype(float).copy()
    if gt is not None:
        out[find_boundaries(gt, mode="outer")] = gt_color
    if pred is not None:
        out[find_boundaries(pred, mode="inner")] = pred_color
    return out


def compare(img, gt, pred, title=""):
    """Figure à 3 panneaux : vérité terrain, prédiction, contours superposés."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    show_instances(ax[0], img, gt, title=f"Vérité terrain : {len(np.unique(gt)) - 1} objets")
    show_instances(ax[1], img, pred, title=f"Prédiction : {len(np.unique(pred)) - 1} objets")
    ax[2].imshow(overlay_contours(img, gt, pred))
    ax[2].set_title("Vert = vérité terrain, magenta = prédiction")
    ax[2].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------
# Comparing methods: each prediction drawn on the image, coloured by its outcome at IoU 0.5
# (the same Hungarian matching as the F1 score, so the picture and the score agree).
# Colours checked for colour-blind readers (aqua / red / amber), and FN is also *filled*.
# --------------------------------------------------------------------------------------------
TP_COLOR, FP_COLOR, FN_COLOR, GT_COLOR = "#00b894", "#dc3c3d", "#f2a600", "#0b0b0b"


def outlines(labels: np.ndarray, ids=None, window=None) -> list[np.ndarray]:
    """Vector outline (x, y) of each object, to draw with matplotlib (sharp at any zoom).
    ids: only these labels; window: (row0, row1, col0, col1), only objects touching it."""
    from skimage.measure import find_contours, regionprops
    out = []
    for r in regionprops(labels):
        if ids is not None and r.label not in ids:
            continue
        r0, c0, r1, c1 = r.bbox
        if window is not None and (r1 < window[0] or r0 > window[1] or c1 < window[2] or c0 > window[3]):
            continue
        for cnt in find_contours(np.pad(r.image, 1).astype(float), 0.5):
            out.append(np.c_[cnt[:, 1] + c0 - 1, cnt[:, 0] + r0 - 1])
    return out


def _frame(ax, shape, window):
    r0, r1, c0, c1 = window if window is not None else (0, shape[0], 0, shape[1])
    ax.set_xlim(c0 - 0.5, c1 - 0.5)
    ax.set_ylim(r1 - 0.5, r0 - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def show_ground_truth(ax, img, gt, window=None, lw=0.7):
    """Colour image with the outline of every annotated adipocyte."""
    from matplotlib.collections import LineCollection
    ax.imshow(img, interpolation="lanczos")
    ax.add_collection(LineCollection(outlines(gt, window=window), colors=GT_COLOR, linewidths=lw))
    _frame(ax, gt.shape, window)


def show_outcomes(ax, img, gt, pred, thresh=0.5, window=None, lw=0.8):
    """Prediction on the image in grey: correct adipocytes (TP, aqua outline), false detections
    (FP, red outline) and missed adipocytes (FN, amber fill). Returns the counts on the whole crop."""
    from matplotlib.collections import LineCollection
    from skimage.color import rgb2gray

    from .evaluate import match_ids
    tp, fp, fn = match_ids(gt, pred, thresh)
    ax.imshow(0.35 + 0.65 * rgb2gray(img), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    fill = np.zeros(gt.shape + (4,))
    fill[np.isin(gt, list(fn))] = (0.95, 0.65, 0.0, 0.45)        # FN_COLOR, half transparent
    ax.imshow(fill, interpolation="nearest")
    ax.add_collection(LineCollection(outlines(gt, fn, window), colors=FN_COLOR, linewidths=lw))
    ax.add_collection(LineCollection(outlines(pred, tp, window), colors=TP_COLOR, linewidths=lw))
    ax.add_collection(LineCollection(outlines(pred, fp, window), colors=FP_COLOR, linewidths=1.3 * lw))
    _frame(ax, gt.shape, window)
    n_tp, n_fp, n_fn = len(tp), len(fp), len(fn)
    f1 = 2 * n_tp / (2 * n_tp + n_fp + n_fn) if n_tp + n_fp + n_fn else float("nan")
    return dict(tp=n_tp, fp=n_fp, fn=n_fn, f1=f1)


def outcome_legend(fig, y=0.0, fontsize=8):
    """One legend for the whole figure (identity is never given by colour alone)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=GT_COLOR, lw=1.2, label="ground truth"),
               Line2D([], [], color=TP_COLOR, lw=1.6, label="correct (TP, IoU $\\geq$ 0.5)"),
               Line2D([], [], color=FP_COLOR, lw=2.0, label="false detection (FP)"),
               Patch(facecolor=(0.95, 0.65, 0.0, 0.45), edgecolor=FN_COLOR, label="missed adipocyte (FN)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=fontsize,
               bbox_to_anchor=(0.5, y), handlelength=1.6, columnspacing=1.4)
