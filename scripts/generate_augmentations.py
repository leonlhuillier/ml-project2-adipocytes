"""Generate augmented training AND validation images (x5 per original crop by default).

Each new image = one original crop with 1 to 3 transformations chained at random
(see adipocytes.augmentation.augment_chain):
    add_adipocytes (copy-paste of adipocytes from another crop, until full, max 10),
    erase_membranes, color_switch, blur_crop, rotate_flip.

Rules:
* train images are made only from train crops (host AND donor), val images only from val
  crops: nothing from validation leaks into training, and the TEST set is never augmented;
* the donor comes from the same image type (ndpi or numbered/UUID), and the copy-paste
  sizes are scaled to that type (ndpi adipocytes are ~4x larger);
* crops with a missing annotation are never used.

Run (environment `stardist`, from the repository root):
    python scripts/generate_augmentations.py            # -> data/.../augmented/{train,val}/
    python scripts/generate_augmentations.py --per-crop 2
"""

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csbdeep.utils import normalize  # noqa: E402
from skimage.transform import rescale, resize  # noqa: E402
from stardist.models import StarDist2D  # noqa: E402

from adipocytes.augmentation import augment_chain, count_adipocytes  # noqa: E402
from adipocytes.data import list_unique_crops, load_split, split_by_slide  # noqa: E402

SEED = 42


def detect_nuclei(model, image, family):
    """Nuclei (instance labels) with the pre-trained StarDist H&E model. Numbered/UUID crops
    are 4x less magnified than ndpi crops: their nuclei are too small for the model, so the
    image is enlarged x4 for the detection and the labels are shrunk back."""
    up = 1.0 if family == "ndpi" else 4.0
    x = image if up == 1 else rescale(image, up, channel_axis=-1, preserve_range=True).astype(np.uint8)
    labels, _ = model.predict_instances(normalize(x, 1, 99.8, axis=(0, 1, 2)),
                                        n_tiles=model._guess_n_tiles(x),
                                        show_tile_progress=False, verbose=False)
    if up != 1:
        labels = resize(labels, image.shape[:2], order=0, preserve_range=True,
                        anti_aliasing=False).astype(np.int32)
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-crop", type=int, default=5, help="augmented images per original crop")
    ap.add_argument("--parts", nargs="+", default=["train", "val"])
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    crops = list_unique_crops()
    split = split_by_slide(crops, seed=SEED)
    data_dir = Path(crops[0].image_path).parents[2]
    nuclei_model = StarDist2D.from_pretrained("2D_versatile_he")

    for part in args.parts:
        # original resolution: the training script rescales the ndpi crops itself
        _, _, part_crops = load_split(crops, split, part, rescale=False, drop_missing_annotation=True)
        out_dir = data_dir / "augmented" / part
        shutil.rmtree(out_dir, ignore_errors=True)
        (out_dir / "images").mkdir(parents=True)
        (out_dir / "masks").mkdir(parents=True)
        records, t0 = [], time.time()
        print(f"{part}: {len(part_crops)} original crops -> {args.per_crop * len(part_crops)} new images")

        for n, host in enumerate(part_crops):
            image, mask = tifffile.imread(host.image_path), tifffile.imread(host.mask_path)
            size_scale = 1.0 if host.family == "ndpi" else 0.25
            donors = [c for c in part_crops if c.image_path != host.image_path
                      and (c.family == "ndpi") == (host.family == "ndpi")]
            nuclei = detect_nuclei(nuclei_model, image, host.family) if donors else None

            for j in range(args.per_crop):
                donor_crop = donors[int(rng.integers(len(donors)))] if donors else None
                donor = None
                if donor_crop is not None:
                    donor = (tifffile.imread(donor_crop.image_path), tifffile.imread(donor_crop.mask_path))
                new_image, new_mask, ops = augment_chain(image, mask, rng, donor, nuclei, size_scale)

                # a 90 degree rotation swaps height and width of non-square crops
                assert new_image.shape[:2] == new_mask.shape and new_image.dtype == image.dtype
                assert sorted(new_mask.shape) == sorted(mask.shape) and new_mask.dtype == mask.dtype
                name = f"{part}_{Path(host.name).stem}_aug{j + 1}.tif"
                tifffile.imwrite(out_dir / "images" / name, new_image)
                tifffile.imwrite(out_dir / "masks" / name, new_mask)
                used_donor = donor_crop is not None and any(o.startswith("add_adipocytes") for o in ops)
                records.append({
                    "generated_image": name, "part": part,
                    "host_folder": host.folder, "host_name": host.name,
                    "donor_name": donor_crop.name if used_donor else "",
                    "operations": "+".join(ops),
                    "adipocytes_before": count_adipocytes(mask),
                    "adipocytes_after": count_adipocytes(new_mask),
                })
            print(f"  {n + 1}/{len(part_crops)} {host.name[:40]:<40} "
                  f"{[r['operations'] for r in records[-args.per_crop:]]}  ({time.time() - t0:.0f} s)", flush=True)

        with open(out_dir / "manifest.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"{part}: {len(records)} images in {out_dir}")


if __name__ == "__main__":
    main()
