"""Baseline classique (sans apprentissage), dans l'esprit d'Adiposoft :
seuillage du blanc + transformée de distance + watershed.

Idée : la graisse est blanche. On isole les pixels blancs, puis on sépare les adipocytes
collés en "remplissant" la carte de distance depuis ses maxima (un par adipocyte).
C'est le point de comparaison minimal : un modèle appris doit faire mieux.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import disk, opening
from skimage.segmentation import watershed


def classical_segmentation(img: np.ndarray, min_diameter: float = 10.0,
                           min_distance: int = 13, thresh: float | None = 215,
                           remove_border_blobs: bool = True) -> np.ndarray:
    """Segmentation d'instances par seuillage + watershed.

    img           : RGB uint8, à l'échelle harmonisée (adipocytes ~24 px de diamètre)
    min_diameter  : objets plus petits ignorés (px)
    min_distance  : distance minimale entre deux centres d'adipocytes (px)
    thresh        : seuil de blanc (0-255) ; None = seuil d'Otsu automatique.
                    min_distance=13 et thresh=215 ont été choisis sur la VALIDATION
                    (F1@0.5 = 0.74), jamais sur le test.
    """
    gray = img.astype(float).mean(axis=-1)
    t = threshold_otsu(gray) if thresh is None else thresh
    fat = gray > t
    fat = opening(fat, disk(1))                       # coupe les ponts fins
    min_area = int(np.pi * (min_diameter / 2) ** 2)
    comp = label(fat)                                  # retire les petites taches blanches
    fat = np.isin(comp, np.flatnonzero(np.bincount(comp.ravel()) > min_area)) & fat
    dist = ndi.distance_transform_edt(fat)
    coords = peak_local_max(dist, min_distance=min_distance, labels=label(fat),
                            exclude_border=False)
    markers = np.zeros(fat.shape, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(-dist, markers, mask=fat)
    if remove_border_blobs:
        # une très grande zone blanche qui touche le bord est souvent le fond de lame
        # (le verre), pas un adipocyte : on la retire
        sizes = np.bincount(labels.ravel())
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        for r in border:
            if r and sizes[r] > 40 * min_area:
                labels[labels == r] = 0
    return _relabel(labels)


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Renumérote les objets 1..n sans trous."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lut = np.zeros(labels.max() + 1, dtype=np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[labels]
