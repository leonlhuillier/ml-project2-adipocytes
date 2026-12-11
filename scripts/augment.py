"""Generate augmented images (environment `stardist`: nuclei are found with StarDist).

    python scripts/augment.py                # 5 new images per training and validation crop
    python scripts/augment.py --robustness   # perturbed copies of the test crops

Training and validation: each new image is an original crop with 1 to 3 transformations chained
at random (augment_chain). Training images use only training crops (host and donor), validation
images only validation crops; the test set is never augmented. Pasted adipocytes come from a
crop of the same image type, and their sizes are scaled to it.

Robustness test only (other seed): 5 copies per test crop with a random chain, 2 copies with
each transformation alone, and 2 copies with each perturbation never used in training (noise,
JPEG, strong blur, strong colour). Pasted adipocytes come from other test crops.

Output: data/ground_truth_round_2/augmented/{train, val, robustness/<variant>}/
        with images/, masks/ (original resolution) and manifest.csv.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes import augmentation as A  # noqa: E402
from adipocytes.data import data_dir, list_unique_crops, load, split_crops  # noqa: E402

PER_CROP = 5
SINGLE = ["add_adipocytes", "erase_membranes", "color_switch", "blur_crop", "rotate_flip"]
UNSEEN = ["gaussian_noise", "jpeg", "strong_blur", "strong_color"]


class Host:
    """An original crop with what is needed to augment it: donors of the same image type
    (other crops of the same part) and its nuclei."""

    def __init__(self, crop, part_crops, nuclei_model):
        self.crop = crop
        self.image, self.mask = load(crop, harmonise=False)
        self.size_scale = 1.0 if crop.family == "ndpi" else 0.25
        self.donors = [c for c in part_crops if c is not crop and (c.family == "ndpi") == (crop.family == "ndpi")]
        self.nuclei = A.detect_nuclei(nuclei_model, self.image, crop.family) if self.donors else None

    def draw_donor(self, rng):
        donor = self.donors[int(rng.integers(len(self.donors)))]
        return donor, load(donor, harmonise=False)


def save(folder, images):
    """images: list of (file name, image, mask, manifest row)."""
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir(parents=True)
    for name, image, mask, _ in images:
        tifffile.imwrite(folder / "images" / name, image)
        tifffile.imwrite(folder / "masks" / name, mask.astype(np.uint16))
    with open(folder / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(images[0][3]))
        writer.writeheader()
        writer.writerows(row for *_, row in images)
    print(f"{len(images)} images -> {folder}")


def training_images(parts, nuclei_model, out_root, rng):
    for part in ("train", "val"):
        images = []
        for host in (Host(c, parts[part], nuclei_model) for c in parts[part]):
            for j in range(PER_CROP):
                donor, donor_pair = host.draw_donor(rng) if host.donors else (None, None)
                image, mask, ops = A.augment_chain(host.image, host.mask, rng, donor_pair, host.nuclei,
                                                   host.size_scale)
                name = f"{part}_{Path(host.crop.name).stem}_aug{j + 1}.tif"
                pasted = any(op.startswith("add_adipocytes") for op in ops)
                images.append((name, image, mask, {
                    "generated_image": name, "host_folder": host.crop.folder, "host_name": host.crop.name,
                    "donor_name": donor.name if pasted else "", "operations": "+".join(ops),
                    "adipocytes_before": A.count_adipocytes(host.mask),
                    "adipocytes_after": A.count_adipocytes(mask)}))
            print(f"  {part} {len(images) // PER_CROP}/{len(parts[part])} {ops}", flush=True)
        save(out_root / part, images)


def robustness_images(parts, nuclei_model, out_root, rng):
    variants = {v: [] for v in ["chain"] + SINGLE + UNSEEN}
    for host in (Host(c, parts["test"], nuclei_model) for c in parts["test"]):
        for variant, images in variants.items():
            for j in range(PER_CROP if variant == "chain" else 2):
                if variant == "chain":
                    donor = host.draw_donor(rng)[1] if host.donors else None
                    *out, ops = A.augment_chain(host.image, host.mask, rng, donor, host.nuclei, host.size_scale)
                    ops = "+".join(ops)
                elif variant == "add_adipocytes":
                    out = A.add_adipocytes(host.image, host.mask, *host.draw_donor(rng)[1], host.nuclei, rng,
                                           host.size_scale) if host.donors else None
                    ops = variant
                elif variant == "erase_membranes" and A.count_adipocytes(host.mask) < 2:
                    out = None
                else:
                    out, ops = getattr(A, variant)(host.image, host.mask, rng), variant
                if out is not None:
                    name = f"test_{Path(host.crop.name).stem}_{variant}{j + 1}.tif"
                    images.append((name, *out, {"generated_image": name, "host_folder": "test",
                                                "host_name": host.crop.name, "operations": ops}))
        print(f"  {host.crop.name}", flush=True)
    for variant, images in variants.items():
        save(out_root / "robustness" / variant, images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robustness", action="store_true", help="perturbed test copies instead of training images")
    args = ap.parse_args()

    from stardist.models import StarDist2D
    nuclei_model = StarDist2D.from_pretrained("2D_versatile_he")
    parts = split_crops(list_unique_crops())
    if args.robustness:
        robustness_images(parts, nuclei_model, data_dir() / "augmented", np.random.default_rng(7))
    else:
        training_images(parts, nuclei_model, data_dir() / "augmented", np.random.default_rng(42))


if __name__ == "__main__":
    main()
