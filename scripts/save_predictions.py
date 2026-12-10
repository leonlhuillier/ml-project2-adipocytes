"""Save the predicted masks of the test crops, to look at them (scripts/visualize_predictions.py).

Each method writes one label image per test crop (0 = background, 1..n = adipocytes), at the
original resolution of the crop, in results/predictions/<method>/<crop name>.tif.
The scores are not recomputed here (see eval_per_source.py).

    # environment stardist (also runs the threshold baseline)
    python scripts/save_predictions.py --tool classical
    python scripts/save_predictions.py --tool stardist sd_he_noaug sd_he_aug sd_he_aug_last
    # environment cellpose2
    python scripts/save_predictions.py --tool cellpose cyto2 cp2_noaug cp2_aug
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adipocytes.data import (list_unique_crops, load_image, load_mask, load_split,  # noqa: E402
                             rescale_pair, resize_labels, split_by_slide)

OUT = ROOT / "results" / "predictions"


def save(method, crops, preds):
    d = OUT / method
    d.mkdir(parents=True, exist_ok=True)
    for c, p in zip(crops, preds):
        tifffile.imwrite(d / f"{c.name}", p.astype(np.uint16), compression="zlib")
    print(f"{method}: {len(preds)} masks -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=["classical", "stardist", "cellpose"], required=True)
    ap.add_argument("names", nargs="*", help="folders of models/ ('cyto2' = Cellpose without training)")
    args = ap.parse_args()

    crops = list_unique_crops(verbose=False)
    split = split_by_slide(crops)
    _, _, c_tst = load_split(crops, split, "test")

    if args.tool == "classical":
        from adipocytes.baselines import classical_segmentation
        preds = []
        for c in c_tst:
            img, gt = load_image(c.image_path), load_mask(c.mask_path)
            img_s, _ = rescale_pair(img, None, c.scale)
            preds.append(resize_labels(classical_segmentation(img_s), gt.shape))
        save("threshold_watershed", c_tst, preds)

    elif args.tool == "stardist":
        from stardist.models import StarDist2D
        from train_stardist import predict_at_original_scale
        for name in args.names:
            model = StarDist2D(None, name=name, basedir=str(ROOT / "models"))  # loads thresholds.json
            save(name, c_tst, predict_at_original_scale(model, c_tst)[1])

    else:
        from cellpose.utils import diameters
        from cellpose2 import load_model, predict_test
        Y_trn = load_split(crops, split, "train", drop_missing_annotation=True)[1]
        diam = float(np.median([diameters(y)[0] for y in Y_trn if y.max() > 0]))
        for name in args.names:
            if name == "cyto2":
                model, key = load_model("cyto2"), "cellpose2_cyto2_zeroshot"
            else:
                info = json.load(open(ROOT / "models" / name / "test_metrics.json"))
                model, key = load_model(str(ROOT / info["model_path"])), name
            save(key, c_tst, predict_test(model, c_tst, diam, invert=False)[1])


if __name__ == "__main__":
    main()
