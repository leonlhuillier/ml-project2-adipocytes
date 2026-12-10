
import numpy as np 
from scipy.ndimage import binary_dilation, gaussian_filter, distance_transform_edt, median_filter # image operations



def count_adipocytes(mask):  # count annotated cells
    return np.unique(mask[mask > 0]).size  # ignore background (black color)


def erase_membrane(image, mask, rng):  # weaken a cell membrane
    labels = np.unique(mask[mask > 0]).copy()  # get cell ids
    rng.shuffle(labels)  # randomize cell order

    for label_a in labels:  # examine each cell
        cell_a = mask == label_a  # select first cell
        area_a = binary_dilation(cell_a, iterations=5)  # expand first cell

        neighbors = np.unique(mask[area_a])  # find nearby labels
        neighbors = neighbors[(neighbors > 0) & (neighbors != label_a)].copy()  # keep other cells
        rng.shuffle(neighbors)  # randomize neighbors

        for label_b in neighbors:  # examine each neighbor
            cell_b = mask == label_b  # select second cell
            area_b = binary_dilation(cell_b, iterations=5)  # expand second cell
            
            # Enlarge both adipocytes to find their contact region
            
            # Find a very thin boundary between two adipocytes
            near_a = binary_dilation(cell_a, iterations=1)  # enlarge cell A by 1 pixel
            near_b = binary_dilation(cell_b, iterations=1)  # enlarge cell B by 1 pixel

            # Keep only the small contact area
            border = near_a & near_b  # where the two expanded cells meet

            # Do not modify other annotated adipocytes
            border = border & ((mask == 0) | cell_a | cell_b)

            if border.sum() < 3:
                continue  # no suitable boundary

            # Find pixels inside the two adipocytes, away from membranes
            inside_a = distance_transform_edt(cell_a) >= 5
            inside_b = distance_transform_edt(cell_b) >= 5

            inside = inside_a | inside_b  # combine both cell interiors

            if inside.sum() < 10:
                continue  # not enough interior pixels

            # Get the natural color of the adipocytes
            adipocyte_color = np.median(
                image[inside], axis=0
            ).astype(image.dtype)

            # Replace only the thin boundary with this natural color
            new_image = image.copy()
            new_image[border] = adipocyte_color

            # Keep the two adipocytes separate in the mask
            return new_image, mask.copy()

    return None  # no valid membrane found


def add_adipocyte_guided(host_image, host_mask, donor_image, donor_mask, nuclei_labels, rng, size_scale=1.0):
    """add a donor adipocyte near existing cells in a nucleus-rich region.

    size_scale: 1.0 for ndpi crops (adipocytes ~85 px), 0.25 for numbered/UUID crops
    (adipocytes ~25 px). All pixel sizes below were tuned on ndpi crops and are scaled by it.
    """

    if nuclei_labels.shape != host_mask.shape:  # check dimensions
        raise ValueError("nuclei mask and host mask have different sizes")  # stop if incorrect

    if not np.any(nuclei_labels > 0):  # check for detected nuclei
        return None  # skip if none detected

    nuclei_density = gaussian_filter(
        (nuclei_labels > 0).astype(np.float32),  # mark detected nuclei
        sigma=12  # smooth nuclear density
    )

    distances = distance_transform_edt(host_mask == 0)  # distance to adipocytes

    donor_ids = np.unique(donor_mask[donor_mask > 0]).copy()  # find donor cells
    rng.shuffle(donor_ids)  # choose random order

        
    for donor_id in donor_ids:  # check each donor adipocyte

        cell = donor_mask == donor_id  # select one adipocyte, masque binaire represeting only the selected adipocyte
        cell_area = int(cell.sum())  # calculate its area, nb of pixels occupied by this adipocytes

        # Reject very small or very large adipocytes
        if not 1000 * size_scale**2 <= cell_area <= 30000 * size_scale**2:
            continue  # try another adipocyte

        rows, cols = np.where(cell)  # find cell pixel positions

        cell_height = rows.max() - rows.min() + 1  # cell height
        cell_width = cols.max() - cols.min() + 1  # cell width

        # Measure how elongated the cell is
        shape_ratio = min(cell_height, cell_width) / max(cell_height, cell_width)

        # Measure how much of its bounding box the cell occupies
        fill_ratio = cell_area / (cell_height * cell_width)

        # Reject thin, elongated or fragmented cells
        if min(cell_height, cell_width) < 25 * size_scale:
            continue  # cell is too thin

        if shape_ratio < 0.55:
            continue  # cell is too elongated

        if fill_ratio < 0.45:
            continue  # cell shape is too irregular

        if cell[0].any() or cell[-1].any() or cell[:, 0].any() or cell[:, -1].any():  # check borders
            continue  # avoid cut cells

        rows, cols = np.where(cell)  # find cell coordinates

        y1 = max(0, rows.min() - 4)  # top boundary
        y2 = min(cell.shape[0], rows.max() + 5)  # bottom boundary
        x1 = max(0, cols.min() - 4)  # left boundary
        x2 = min(cell.shape[1], cols.max() + 5)  # right boundary

        cell_mask = cell[y1:y2, x1:x2]  # crop cell mask
        cell_image = donor_image[y1:y2, x1:x2]  # crop cell image
        donor_region = donor_mask[y1:y2, x1:x2]  # crop donor labels

        paste_area = binary_dilation(cell_mask, iterations=2)  # include membrane pixels
        paste_area &= (donor_region == 0) | cell_mask  # exclude other donor cells

        height, width = cell_mask.shape  # get cell patch size
        image_height, image_width = host_mask.shape  # get host size

        if height > image_height or width > image_width:  # check if patch fits
            continue  # try another donor cell

        best_position = None  # store best location
        best_score = -np.inf  # initialize best score

        for _ in range(1200):  # test random positions
            top = int(rng.integers(0, image_height - height + 1))  # random row
            left = int(rng.integers(0, image_width - width + 1))  # random column

            region = np.s_[top:top + height, left:left + width]  # select target area

            if np.any(host_mask[region][paste_area] != 0):  # check cell overlap
                continue  # reject overlapping position

            distance = distances[region][cell_mask].min()  # distance to nearby adipocytes

            if not max(1, 2 * size_scale) <= distance <= 20 * size_scale:  # require nearby adipocytes
                continue  # reject distant position
            
            #Get nuclei directly under the future adipocyte
            local_nuclei = nuclei_labels[region][cell_mask]  # nuclei inside cell area

            # Count how many different nuclei are detected
            number_of_nuclei = np.unique(local_nuclei[local_nuclei > 0]).size  # count nuclei

            # Calculate how much of the area contains nuclei
            nuclei_fraction = np.mean(local_nuclei > 0)  # nuclei pixel fraction

            # Require several nuclei inside the future adipocyte
            if number_of_nuclei < 6:  # require at least 3 nuclei
                continue  # reject position

            if nuclei_fraction < 0.05:  # require at least 5% nuclear pixels
                continue  # reject position

            # Prefer more nuclei and nearby adipocytes
            proximity_score = 1 / (1 + distance)  # reward nearby adipocytes
            score = nuclei_fraction + 0.2 * proximity_score  # rank positions

            if score > best_score:  # compare candidate scores
                best_score = score  # save best score
                best_position = (top, left)  # save best location

        if best_position is None:  # check if position was found
            continue  # try another donor cell

        new_label = int(host_mask.max()) + 1  # create new cell id

        if new_label > np.iinfo(host_mask.dtype).max:  # check label limit
            return None  # avoid label overflow

        new_image = host_image.copy()  # copy host image
        new_mask = host_mask.copy()  # copy host mask

        top, left = best_position  # get selected coordinates
        region = np.s_[top:top + height, left:left + width]  # select destination

        target_image = new_image[region]  # access image region
        target_mask = new_mask[region]  # access mask region

        target_image[paste_area] = cell_image[paste_area]  # paste adipocyte pixels
        target_mask[cell_mask] = new_label  # add cell annotation

        return new_image, new_mask  # return augmented pair

    return None  # no valid placement found

def add_adipocytes_until_full(host_image,host_mask,donor_image,donor_mask,nuclei_labels,rng,size_scale=1.0,max_added=None,verbose=True):
    """
    Add adipocytes one by one until no valid placement is found (or max_added are added).
    """

    new_image = host_image.copy()
    new_mask = host_mask.copy()

    n_added = 0

    while True:

        # Try adding one adipocyte
        if max_added is not None and n_added >= max_added:
            break
        result = add_adipocyte_guided(new_image,new_mask,donor_image,donor_mask,nuclei_labels,rng,size_scale)

        # Stop when no valid position is found
        if result is None:
            if verbose:
                print("No more valid positions available.")
            break

        # Update image and mask
        new_image, new_mask = result
        n_added += 1

        if verbose:
            print(f"Adipocyte {n_added} added.")
    if verbose:
        print(f"Total adipocytes added: {n_added}")

    if n_added == 0:
        return None

    return new_image, new_mask


# --------------------------------------------------------------------------- extra augmentations
# Simple transformations that can be chained with the two above (see augment_chain).
# Each takes (image, mask, rng) and returns a new (image, mask); images are RGB uint8.

def rotate_flip(image, mask, rng):
    """Random rotation by 0/90/180/270 degrees and random mirror (adipocytes have no orientation)."""
    k = int(rng.integers(4))
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def color_switch(image, mask, rng, strength=0.08):
    """Change the stain colours (H&E staining varies between slides): contrast, then a gain
    and an offset per colour channel. The mask does not change."""
    x = image.astype(np.float32)
    mean = x.mean(axis=(0, 1))
    x = (x - mean) * rng.uniform(0.9, 1.1) + mean                    # contrast
    x = x * rng.uniform(1 - strength, 1 + strength, size=3)          # gain per channel
    x = x + rng.uniform(-10, 10, size=3)                              # offset per channel
    return np.clip(x, 0, 255).round().astype(np.uint8), mask


def blur_crop(image, mask, rng, sigma_range=(0.5, 1.5)):
    """Gaussian blur of the whole crop (out-of-focus scan). The mask does not change."""
    sigma = rng.uniform(*sigma_range)
    x = gaussian_filter(image.astype(np.float32), sigma=(sigma, sigma, 0))
    return np.clip(x, 0, 255).round().astype(np.uint8), mask


def erase_membranes(image, mask, rng, n_max=3):
    """Erase between 1 and n_max membranes (erase_membrane applied several times)."""
    result = None
    for _ in range(int(rng.integers(1, n_max + 1))):
        out = erase_membrane(image, mask, rng)
        if out is None:
            break
        image, mask = out
        result = out
    return result


# fixed order: copy-paste needs the original orientation (nuclei were detected on it), and the
# colour/blur changes are applied last so that pasted cells get the same colours as the host
CHAIN_ORDER = ["add_adipocytes", "erase_membranes", "color_switch", "blur_crop", "rotate_flip"]


def augment_chain(image, mask, rng, donor=None, nuclei_labels=None, size_scale=1.0,
                  n_ops=(1, 3), max_added=10):
    """Apply 1 to 3 different transformations, chosen at random, to one crop.

    donor = (donor_image, donor_mask) from the SAME part (train or val) and the same image type,
    nuclei_labels = nuclei detected on the host image (needed for add_adipocytes).
    Returns (image, mask, list of applied operations). A transformation that is not possible
    (no free place, no touching cells...) is skipped; if none worked, rotate_flip is applied.
    """
    possible = ["color_switch", "blur_crop", "rotate_flip"]
    if count_adipocytes(mask) >= 2:
        possible.append("erase_membranes")
    if donor is not None and nuclei_labels is not None:
        possible.append("add_adipocytes")
    k = int(rng.integers(n_ops[0], n_ops[1] + 1))
    chosen = set(rng.choice(possible, size=min(k, len(possible)), replace=False))
    applied = []
    for op in CHAIN_ORDER:
        if op not in chosen:
            continue
        if op == "add_adipocytes":
            out = add_adipocytes_until_full(image, mask, donor[0], donor[1], nuclei_labels, rng,
                                            size_scale=size_scale, max_added=max_added, verbose=False)
            if out is not None:
                n = count_adipocytes(out[1]) - count_adipocytes(mask)
                image, mask = out
                applied.append(f"add_adipocytes({n})")
        elif op == "erase_membranes":
            out = erase_membranes(image, mask, rng)
            if out is not None:
                image, mask = out
                applied.append(op)
        else:
            image, mask = {"color_switch": color_switch, "blur_crop": blur_crop,
                           "rotate_flip": rotate_flip}[op](image, mask, rng)
            applied.append(op)
    if not applied:
        image, mask = rotate_flip(image, mask, rng)
        applied.append("rotate_flip")
    return image, mask, applied
