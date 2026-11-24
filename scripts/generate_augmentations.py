
from pathlib import Path  # manage file paths
import sys  # manage python imports
import csv  # save generation details

import numpy as np  # work with arrays
import tifffile  # read and save tif images
import shutil

ROOT = Path(__file__).resolve().parents[1]  # find project root
sys.path.insert(0, str(ROOT / "src"))  # find adipocytes package

from csbdeep.utils import normalize  # normalize images for stardist
from stardist.models import StarDist2D  # load pretrained nuclei model
from adipocytes.data import list_unique_crops, split_by_slide, load_split  # load training data
from adipocytes.augmentation import count_adipocytes, erase_membrane, add_adipocyte_guided, add_adipocytes_until_full  # augment images


SEED = 42  # make results reproducible
AUGMENTATION_PERCENT = 0.25  # generate 25 percent more images
MEMBRANE_RATIO = 0.25  # half membrane erasing, half copy-paste
MAX_NEW_IMAGES = None  # use "None" for all


def main():  # run the generation process
    rng = np.random.default_rng(SEED)  # create random generator

    crops = list_unique_crops()  # remove duplicate crops
    split = split_by_slide(crops, seed=SEED)  # split by slide

    _, _, training_crops = load_split(
        crops, split, "train",  # select training crops
        rescale=False,  # keep original pixel dimensions
        drop_missing_annotation=True  # exclude missing masks
    )

    if not training_crops:  # check training set
        raise ValueError("No training crops found")  # stop if empty

    number_original = len(training_crops)  # count training crops
    number_new = round(number_original * AUGMENTATION_PERCENT)  # calculate 25 percent

    if MAX_NEW_IMAGES is not None:  # check test limit
        number_new = min(number_new, MAX_NEW_IMAGES)  # limit generated images

    number_membrane = round(number_new * MEMBRANE_RATIO)  # count membrane examples
    number_copy = number_new - number_membrane  # count copy-paste examples

    data_dir = Path(training_crops[0].image_path).parents[2]  # find dataset folder
    output_dir = data_dir / "augmented_train"  # create output location
    shutil.rmtree(output_dir, ignore_errors=True)
    image_dir = output_dir / "images"  # augmented image folder
    mask_dir = output_dir / "masks"  # augmented mask folder

    image_dir.mkdir(parents=True, exist_ok=True)  # create image folder
    mask_dir.mkdir(parents=True, exist_ok=True)  # create mask folder
    
    #we prefere images where adipocytes are dispered instead of one corner
    image_info = []  # store crop information

    for crop in training_crops:
        mask = tifffile.imread(crop.mask_path)  # load mask

        cell_ids = np.unique(mask[mask > 0])  # find adipocytes
        cell_count = len(cell_ids)  # count adipocytes
        occupied_area = np.count_nonzero(mask > 0) / mask.size

        occupied_regions = set()  # track spatial distribution

        for cell_id in cell_ids:
            rows, cols = np.where(mask == cell_id)  # cell coordinates

            grid_y = int(rows.mean() * 4 / mask.shape[0])
            grid_x = int(cols.mean() * 4 / mask.shape[1])

            occupied_regions.add((grid_y, grid_x))

        spread = len(occupied_regions)  # number of occupied grid regions

        image_info.append((cell_count, occupied_area, spread, crop))

    # Select images with at most 30% adipocyte coverage
    simple_crops = [
        item[3] for item in image_info
        if item[0] >= 2 and item[1] <= 0.30
    ]

    # Select membrane candidates
    dense_crops = [item[3] for item in image_info if item[0] >= 2]

    if number_copy > 0 and not simple_crops:
        raise ValueError("No suitable copy-paste hosts")


    if number_membrane > 0 and not dense_crops:  # check membrane candidates
        raise ValueError("No suitable membrane candidates")  # stop if none

    augmentation_types = (
        ["membrane_erased"] * number_membrane  # membrane transformations
        + ["adipocyte_added"] * number_copy  # copy-paste transformations
    )

    rng.shuffle(augmentation_types)  # mix transformation order

    nuclei_model = None  # model not loaded yet

    if number_copy > 0:  # load only when needed
        nuclei_model = StarDist2D.from_pretrained("2D_versatile_he")  # pretrained nuclei model

    nuclei_cache = {}  # avoid repeating nuclei predictions
    records = []  # collect generation information

    for augmentation_type in augmentation_types:  # generate each image
        success = False  # track generation success

        for _ in range(100):  # try different images

            if augmentation_type == "membrane_erased":  # membrane case
                host = dense_crops[int(rng.integers(len(dense_crops)))]  # choose dense image
                donor = None  # no donor needed

            else:  # adipocyte addition case
                host = simple_crops[int(rng.integers(len(simple_crops)))]  # choose simple host

                donor_candidates = [
                    crop for crop in training_crops  # search training donors
                    if crop.image_path != host.image_path  # use a different crop
                    and crop.folder == host.folder  # use same source family
                    and np.isclose(crop.scale, host.scale, rtol=0.05)  # use similar scale
                ]

                if not donor_candidates:  # check donor availability
                    continue  # try another host

                donor = donor_candidates[int(rng.integers(len(donor_candidates)))]  # choose donor

            host_image = tifffile.imread(host.image_path)  # load original image
            host_mask = tifffile.imread(host.mask_path)  # load original mask

            if augmentation_type == "membrane_erased":  # weaken membrane
                result = erase_membrane(host_image, host_mask, rng)  # create augmentation

            else:  # add an adipocyte
                donor_image = tifffile.imread(donor.image_path)  # load donor image
                donor_mask = tifffile.imread(donor.mask_path)  # load donor mask

                if host.image_path not in nuclei_cache:  # check prediction cache
                    normalized = normalize(host_image, 1, 99.8, axis=(0, 1, 2))  # normalize image
                    nuclei_labels, _ = nuclei_model.predict_instances(
                        normalized,  # use normalized host image
                        show_tile_progress=False  # hide progress display
                    )
                    nuclei_cache[host.image_path] = nuclei_labels  # save nuclei prediction

                nuclei_labels = nuclei_cache[host.image_path]  # reuse detected nuclei

                result = add_adipocytes_until_full(
                    host_image, host_mask,  # image receiving the cell
                    donor_image, donor_mask,  # image providing the cell
                    nuclei_labels, rng  # nuclei and random generator
                )

            if result is None:  # check if augmentation failed
                continue  # try another image

            new_image, new_mask = result  # retrieve augmented pair

            assert new_image.shape == host_image.shape  # preserve image dimensions
            assert new_mask.shape == host_mask.shape  # preserve mask dimensions
            assert new_image.dtype == host_image.dtype  # preserve image data type
            assert new_mask.dtype == host_mask.dtype  # preserve mask data type

            if augmentation_type == "membrane_erased":  # check membrane mask
                assert np.array_equal(new_mask, host_mask)  # annotations unchanged
            else:  # check copy-paste mask
                assert count_adipocytes(new_mask) > count_adipocytes(host_mask)  # one new cell

            original_name = Path(host.image_path).stem  # get source filename
            new_name = f"{host.folder}_{original_name}_{augmentation_type}_multiple_{len(records)+1:03d}.tif"  # explicit name

            image_path = image_dir / new_name  # new image path
            mask_path = mask_dir / new_name  # new mask path

            if image_path.exists() or mask_path.exists():  # avoid overwriting
                raise FileExistsError(f"Already exists: {new_name}")  # protect old files

            tifffile.imwrite(image_path, new_image)  # save augmented image
            tifffile.imwrite(mask_path, new_mask)  # save augmented mask

            records.append({
                "generated_image": new_name,  # generated filename
                "augmentation": augmentation_type,  # transformation type
                "host_image": str(host.image_path),  # original image path
                "donor_image": str(donor.image_path) if donor else "",  # donor path
                "adipocytes_before": count_adipocytes(host_mask),  # original count
                "adipocytes_after": count_adipocytes(new_mask),  # final count
            })

            print(f"Saved: {new_name}")  # display saved filename
            success = True  # mark success
            break  # move to next augmentation

        if not success:  # check failed generation
            print(f"Could not generate: {augmentation_type}")  # report failure

    manifest_path = output_dir / "manifest.csv"  # results table path

    columns = [
        "generated_image",  # output filename
        "augmentation",  # transformation type
        "host_image",  # original image
        "donor_image",  # donor image
        "adipocytes_before",  # original cell count
        "adipocytes_after",  # augmented cell count
    ]

    with open(manifest_path, "w", newline="") as file:  # open csv file
        writer = csv.DictWriter(file, fieldnames=columns)  # create csv writer
        writer.writeheader()  # write column names
        writer.writerows(records)  # write generated image details

    print(f"Original TRAIN: {number_original}")  # show original count
    print(f"Generated: {len(records)} / {number_new}")  # show generated count
    print(f"Output: {output_dir}")  # show output folder


if __name__ == "__main__":  # run script directly
    main()  # start generation
