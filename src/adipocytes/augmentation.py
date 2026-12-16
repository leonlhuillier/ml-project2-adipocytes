import io

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter


def count_adipocytes(mask):
    """Count the labelled adipocytes in a mask.

    Returns:
        The number of positive instance labels.
    """
    return np.unique(mask[mask > 0]).size


# --------------------------------------------------------------------------- copy-paste
def add_adipocyte(image, mask, donor_image, donor_mask, nuclei, rng, size_scale=1.0):
    """Paste one adipocyte of the donor crop (with its membrane) into the host crop.
    
    The donor cell must be roundish, filled and not cut by the border. It is placed where it
    overlaps no annotated cell, close to existing adipocytes (2-20 px) and on tissue rich in
    nuclei (>= 6 nuclei, >= 5% of its area), never on glass or on unannotated fat; among 1200
    random positions the one with most nuclei is kept. Sizes were tuned on ndpi crops and are
    multiplied by size_scale (0.25 for the smaller numbered crops).

    Returns:
        The modified image and mask, or None if no suitable placement is found.
    """
    if not np.any(nuclei > 0):
        return None
    free_distance = distance_transform_edt(mask == 0)            # distance to annotated cells
    donor_ids = np.unique(donor_mask[donor_mask > 0])
    rng.shuffle(donor_ids)

    for donor_id in donor_ids:
        cell = donor_mask == donor_id
        rows, cols = np.where(cell)
        height, width = np.ptp(rows) + 1, np.ptp(cols) + 1
        if not (1000 * size_scale**2 <= cell.sum() <= 30000 * size_scale**2
                and min(height, width) >= 25 * size_scale             # not too thin
                and min(height, width) / max(height, width) >= 0.55   # not too elongated
                and cell.sum() / (height * width) >= 0.45             # not too irregular
                and not (cell[0].any() or cell[-1].any() or cell[:, 0].any() or cell[:, -1].any())):
            continue

        box = np.s_[max(0, rows.min() - 4):rows.max() + 5, max(0, cols.min() - 4):cols.max() + 5]
        cell_mask, cell_image = cell[box], donor_image[box]
        paste = binary_dilation(cell_mask, iterations=2) & ((donor_mask[box] == 0) | cell_mask)  # + membrane
        h, w = cell_mask.shape

        best, best_score = None, -np.inf
        for _ in range(1200):
            top, left = int(rng.integers(0, mask.shape[0] - h + 1)), int(rng.integers(0, mask.shape[1] - w + 1))
            where = np.s_[top:top + h, left:left + w]
            if np.any(mask[where][paste] != 0):
                continue
            distance = free_distance[where][cell_mask].min()
            under = nuclei[where][cell_mask]
            n_nuclei, nuclei_fraction = np.unique(under[under > 0]).size, np.mean(under > 0)
            if not max(1, 2 * size_scale) <= distance <= 20 * size_scale or n_nuclei < 6 or nuclei_fraction < 0.05:
                continue
            score = nuclei_fraction + 0.2 * (1 / (1 + distance))
            if score > best_score:
                best, best_score = where, score
        if best is None:
            continue

        new_image, new_mask = image.copy(), mask.copy()
        new_image[best][paste] = cell_image[paste]
        new_mask[best][cell_mask] = mask.max() + 1
        return new_image, new_mask
    return None


def add_adipocytes(image, mask, donor_image, donor_mask, nuclei, rng, size_scale=1.0, max_added=10):
    """Paste adipocytes one by one until no place is left or max_added are added.

    Returns:
        The modified image and mask, or None if no cell was added.
    """
    n = 0
    while n < max_added:
        out = add_adipocyte(image, mask, donor_image, donor_mask, nuclei, rng, size_scale)
        if out is None:
            break
        image, mask = out
        n += 1
    return (image, mask) if n else None


# --------------------------------------------------------------------------- membranes
def erase_membrane(image, mask, rng):
    """Paint the membrane between two touching adipocytes with the colour of their inside.
    The mask is unchanged: the network must still separate the two cells.

    Returns:
        The modified image and mask, or None if no suitable membrane is found.
    """
    labels = np.unique(mask[mask > 0])
    rng.shuffle(labels)
    for a in labels:
        cell_a = mask == a
        neighbours = np.unique(mask[binary_dilation(cell_a, iterations=5)])
        neighbours = neighbours[(neighbours > 0) & (neighbours != a)]
        rng.shuffle(neighbours)
        for b in neighbours:
            cell_b = mask == b
            border = (binary_dilation(cell_a) & binary_dilation(cell_b)     # pixels next to both
                      & ((mask == 0) | cell_a | cell_b))
            inside = (distance_transform_edt(cell_a) >= 5) | (distance_transform_edt(cell_b) >= 5)
            if border.sum() < 3 or inside.sum() < 10:
                continue
            new_image = image.copy()
            new_image[border] = np.median(image[inside], axis=0).astype(image.dtype)
            return new_image, mask.copy()
    return None


def erase_membranes(image, mask, rng, n_max=3):
    """Erase 1 to n_max membranes.

    Returns:
        The modified image and mask, or None if no membrane was erased.
    """
    out = None
    for _ in range(int(rng.integers(1, n_max + 1))):
        step = erase_membrane(image, mask, rng)
        if step is None:
            break
        image, mask = out = step
    return out


# --------------------------------------------------------------------------- image-wide changes
def rotate_flip(image, mask, rng):
    """Rotation by a multiple of 90 degrees and random mirror (adipocytes have no orientation).

    Returns:
        The transformed image and mask.
    """
    k = int(rng.integers(4))
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def color_switch(image, mask, rng, contrast=0.1, gain=0.08, offset=10):
    """Staining change: contrast x U(1 +- contrast), then per channel a gain U(1 +- gain)
    and an offset U(+- offset) grey levels.

    Returns:
        The colour-adjusted image and unchanged mask.
    """
    x = image.astype(np.float32)
    mean = x.mean(axis=(0, 1))
    x = (x - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    x = x * rng.uniform(1 - gain, 1 + gain, size=3) + rng.uniform(-offset, offset, size=3)
    return np.clip(x, 0, 255).round().astype(np.uint8), mask


def blur_crop(image, mask, rng, sigma=(0.5, 1.5)):
    """Out-of-focus scan: Gaussian blur with a standard deviation drawn in `sigma` (pixels).

    Returns:
        The blurred image and unchanged mask.
    """
    s = rng.uniform(*sigma)
    x = gaussian_filter(image.astype(np.float32), sigma=(s, s, 0))
    return np.clip(x, 0, 255).round().astype(np.uint8), mask


# perturbations of the robustness test, never used for training
def strong_color(image, mask, rng):
    """Apply a stronger staining change.

    Returns:
        The colour-adjusted image and unchanged mask.
    """
    return color_switch(image, mask, rng, contrast=0.3, gain=0.25, offset=30)


def strong_blur(image, mask, rng):
    """Apply stronger Gaussian blur.

    Returns:
        The blurred image and unchanged mask.
    """
    return blur_crop(image, mask, rng, sigma=(2.0, 3.0))


def gaussian_noise(image, mask, rng):
    """Sensor noise: standard deviation of 8 to 15 grey levels per pixel.

    Returns:
        The noisy image and unchanged mask.
    """
    noise = rng.normal(0, rng.uniform(8, 15), size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).round().astype(np.uint8), mask


def jpeg(image, mask, rng):
    """Strong JPEG compression (quality 15 to 35): 8x8 block artefacts.

    Returns:
        The compressed image and unchanged mask.
    """
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(rng.integers(15, 36)))
    return np.array(Image.open(buffer)), mask


# --------------------------------------------------------------------------- chain
# Fixed order: pasting needs the original orientation (the nuclei were detected on it), and the
# colour and blur come after it so that pasted cells get the same colours as their host.
CHAIN_ORDER = ["add_adipocytes", "erase_membranes", "color_switch", "blur_crop", "rotate_flip"]


def augment_chain(image, mask, rng, donor=None, nuclei=None, size_scale=1.0):
    """Apply 1 to 3 different transformations, drawn at random, to one crop.
    
    donor = (image, mask) of another crop of the same part and image type, nuclei = nuclei
    detected on the host (both needed to add adipocytes). Returns (image, mask, names of the
    applied transformations); if none was possible, the crop is rotated / flipped.

    Returns:
        The transformed image, mask and list of applied transformations.
    """
    possible = ["color_switch", "blur_crop", "rotate_flip"]
    if count_adipocytes(mask) >= 2:
        possible.append("erase_membranes")
    if donor is not None and nuclei is not None:
        possible.append("add_adipocytes")
    k = int(rng.integers(1, 4))
    chosen = set(rng.choice(possible, size=min(k, len(possible)), replace=False))
    applied = []
    for op in CHAIN_ORDER:
        if op not in chosen:
            continue
        if op == "add_adipocytes":
            out = add_adipocytes(image, mask, *donor, nuclei, rng, size_scale)
        else:
            out = {"erase_membranes": erase_membranes, "color_switch": color_switch, "blur_crop": blur_crop,
                   "rotate_flip": rotate_flip}[op](image, mask, rng)
        if out is not None:
            n_before = count_adipocytes(mask)
            image, mask = out
            applied.append(f"add_adipocytes({count_adipocytes(mask) - n_before})" if op == "add_adipocytes" else op)
    if not applied:
        image, mask = rotate_flip(image, mask, rng)
        applied.append("rotate_flip")
    return image, mask, applied


def detect_nuclei(model, image, family):
    """Nuclei (instance labels) found by the pre-trained StarDist H&E model, used to place pasted
    adipocytes. Nuclei of numbered crops are too small for the model: the image is enlarged x4
    for the detection and the labels are shrunk back.

    Returns:
        An instance-labelled array of detected nuclei.
    """
    from csbdeep.utils import normalize
    from skimage.transform import rescale, resize
    up = 1.0 if family == "ndpi" else 4.0
    x = image if up == 1 else rescale(image, up, channel_axis=-1, preserve_range=True).astype(np.uint8)
    labels, _ = model.predict_instances(normalize(x, 1, 99.8, axis=(0, 1, 2)), n_tiles=model._guess_n_tiles(x),
                                        show_tile_progress=False, verbose=False)
    if up != 1:
        labels = resize(labels, image.shape[:2], order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    return labels
