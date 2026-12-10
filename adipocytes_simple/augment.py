"""Data augmentation for StarDist training (course: 'CNNs, regularization, data augmentation').

Every function takes a normalised image patch x (H, W, 3, float) and its instance mask y,
and returns a new (x, y). They are applied on the fly, so each epoch sees new versions.

- flip_rotate        : rotations by 90 degrees and mirror (adipocytes have no orientation)
- color_jitter       : brightness / contrast / per-channel colour changes (staining varies)
- add_adipocyte      : paste an adipocyte cut from another training crop (mask gets +1 object)
- erase_membrane     : paint over the membrane between two touching adipocytes and blur it
- max_filter_zone    : local max filter: white fat spreads over thin membranes, like a
                       saturated scanner. The mask is unchanged, so the model must still
                       separate the cells.
"""

import numpy as np
from scipy import ndimage as ndi

rng = np.random.default_rng(42)


def flip_rotate(x, y):
    k = rng.integers(4)
    x, y = np.rot90(x, k), np.rot90(y, k)
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    return x, y


def color_jitter(x, y, strength=0.1):
    x = x * rng.uniform(1 - 2 * strength, 1 + 2 * strength) + rng.uniform(-strength, strength)
    x = x * rng.uniform(1 - strength / 2, 1 + strength / 2, size=3)    # per colour channel
    return x, y


# ----------------------------------------------------------------------------- copy-paste
def cut_donors(images, masks, min_area=100, max_area=3000, per_image=20):
    """Cut out whole adipocytes (with a 2 px membrane margin) from the training crops.
    Images must be normalised and at the harmonised scale (adipocytes ~24 px)."""
    donors = []
    for x, y in zip(images, masks):
        objects = ndi.find_objects(y)
        ids = [i + 1 for i, sl in enumerate(objects) if sl is not None]
        for i in rng.permutation(ids)[:per_image]:
            sl = objects[i - 1]
            if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == y.shape[0] or sl[1].stop == y.shape[1]:
                continue                                   # cut by the crop border
            r0, r1 = max(sl[0].start - 2, 0), sl[0].stop + 2
            c0, c1 = max(sl[1].start - 2, 0), sl[1].stop + 2
            cell = y[r0:r1, c0:c1] == i
            if min_area <= cell.sum() <= max_area:
                donors.append((x[r0:r1, c0:c1].copy(), cell))
    return donors


def add_adipocyte(x, y, donors, tries=20):
    """Paste a random donor adipocyte at a random free place, on tissue (not on white
    areas, which could be adipocytes that nobody annotated)."""
    if not donors:
        return x, y
    patch, cell = donors[rng.integers(len(donors))]
    h, w = cell.shape
    if h >= y.shape[0] or w >= y.shape[1]:
        return x, y
    area = ndi.binary_dilation(cell, iterations=2)          # cell + its membrane
    for _ in range(tries):
        r, c = rng.integers(y.shape[0] - h), rng.integers(y.shape[1] - w)
        y_region, x_region = y[r:r + h, c:c + w], x[r:r + h, c:c + w]
        free = not (y_region[area] > 0).any()
        on_tissue = (x_region[area].mean(axis=-1) > 0.85).mean() < 0.3
        if free and on_tissue:
            x, y = x.copy(), y.copy()
            x[r:r + h, c:c + w][area] = patch[area]
            y[r:r + h, c:c + w][cell] = y.max() + 1
            return x, y
    return x, y


# ----------------------------------------------------------------------------- membranes
def erase_membrane(x, y, gap=2, blur=1.0):
    """Find two adipocytes closer than `gap` px, paint the pixels between them with the
    fat colour and blur them. The mask is NOT changed: they are still two cells."""
    ids = [i for i in np.unique(y) if i > 0]
    for a in rng.permutation(ids):
        near_a = ndi.binary_dilation(y == a, iterations=gap)
        neighbours = [b for b in np.unique(y[near_a]) if b > 0 and b != a]
        if not neighbours:
            continue
        b = rng.choice(neighbours)
        between = near_a & ndi.binary_dilation(y == b, iterations=gap)
        inside = ndi.binary_erosion((y == a) | (y == b), iterations=3)
        if between.sum() < 3 or inside.sum() < 10:
            continue
        x = x.copy()
        x[between] = np.median(x[inside], axis=0)            # fat colour
        blurred = ndi.gaussian_filter(x, sigma=(blur, blur, 0))
        zone = ndi.binary_dilation(between, iterations=2)
        x[zone] = blurred[zone]
        return x, y
    return x, y


def max_filter_zone(x, y, size=3, zone=48):
    """Local max filter in a random square zone: bright fat 'eats' the thin dark membranes.
    Only the adipocytes and their membranes (2 px around them) are changed, not the tissue."""
    r = rng.integers(max(y.shape[0] - zone, 1))
    c = rng.integers(max(y.shape[1] - zone, 1))
    x = x.copy()
    square = x[r:r + zone, c:c + zone]                       # a view: changing it changes x
    filtered = ndi.maximum_filter(square, size=(size, size, 1))
    near_fat = ndi.binary_dilation(y[r:r + zone, c:c + zone] > 0, iterations=2)
    square[near_fat] = filtered[near_fat]
    return x, y


# ----------------------------------------------------------------------------- all together
def make_augmenter(donors=None, p_add=0.3, p_erase=0.3, p_max=0.2):
    """Return the function StarDist calls on every training patch.
    With donors=None only flips/rotations + colour are used (the original augmenter)."""
    def augmenter(x, y):
        x, y = flip_rotate(x, y)
        x, y = color_jitter(x, y)
        if donors is not None:
            if rng.random() < p_add:
                x, y = add_adipocyte(x, y, donors)
            if rng.random() < p_erase:
                x, y = erase_membrane(x, y)
            if rng.random() < p_max:
                x, y = max_filter_zone(x, y)
        return np.ascontiguousarray(x), np.ascontiguousarray(y)
    return augmenter
