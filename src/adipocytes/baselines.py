"""Baseline without learning, in the spirit of Adiposoft: white threshold + watershed.

Fat is white: keep the white pixels, then split touching adipocytes with a watershed on the
distance map, seeded at its maxima (one per adipocyte). A learned model must beat this.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label
from skimage.morphology import disk, opening
from skimage.segmentation import relabel_sequential, watershed


def threshold_watershed(image, white=215, min_distance=13, min_diameter=10):
    """Instance labels of an RGB image at the harmonised scale (adipocytes ~24 px).

    white: grey level above which a pixel is fat; min_distance: smallest distance between two
    adipocyte centres (px). Both were chosen on the validation crops.
    """
    fat = opening(image.astype(float).mean(axis=-1) > white, disk(1))    # cut thin bridges
    min_area = int(np.pi * (min_diameter / 2) ** 2)
    blobs = label(fat)
    fat &= np.isin(blobs, np.flatnonzero(np.bincount(blobs.ravel()) > min_area))  # drop small spots
    distance = ndi.distance_transform_edt(fat)
    centres = peak_local_max(distance, min_distance=min_distance, labels=label(fat), exclude_border=False)
    markers = np.zeros(fat.shape, dtype=np.int32)
    markers[tuple(centres.T)] = np.arange(1, len(centres) + 1)
    labels = watershed(-distance, markers, mask=fat)
    # a very large white region touching the border is the glass of the slide, not a cell
    sizes = np.bincount(labels.ravel())
    for r in np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])):
        if r and sizes[r] > 40 * min_area:
            labels[labels == r] = 0
    return relabel_sequential(labels)[0]
