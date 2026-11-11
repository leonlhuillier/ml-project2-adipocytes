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
