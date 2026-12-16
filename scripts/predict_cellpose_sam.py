"""Predict test and available robustness"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.cellpose_sam import final_weights, load_model, segmenter
from adipocytes.data import PREDICTIONS, evaluation_sets, list_unique_crops
from adipocytes.models import predict, train_diameter


def run(name, sets, diameter):
    folder = PREDICTIONS / name
    segment = None
    for key, crops in sets.items():
        dest = folder / key
        timing = folder / "seconds_per_crop.txt"
        if dest.exists():
            if not all((dest / c.name).is_file() for c in crops) or (key == "test" and not timing.is_file()):
                raise FileExistsError(f"Incomplete predictions in {dest}. Move them before rerunning.")
            print(f"{name} {key}: keeping existing predictions")
            continue
        if segment is None:
            segment = segmenter(load_model(final_weights(name)), diameter)
        masks, seconds = predict(segment, crops)
        # Publish a complete set so interrupted writes cannot mix old and new masks.
        with TemporaryDirectory(dir=PREDICTIONS.parent) as tmp:
            stage = Path(tmp) / "masks"
            stage.mkdir()
            for crop, mask in zip(crops, masks):
                tifffile.imwrite(stage / crop.name, mask.astype(np.uint16), compression="zlib")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if key == "test":
                with timing.open("x") as out:
                    print(f"{seconds:.3f}", file=out)
            stage.rename(dest)
        print(f"{name} {key}: {len(crops)} masks, {seconds:.2f} s/crop", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", help="cpsam_v2 or a trained cpsam_ run name")
    args = parser.parse_args()
    sets = evaluation_sets(list_unique_crops())
    diameter = train_diameter()
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        if not method.startswith("cpsam_") or Path(method).name != method:
            parser.error("Expected a cpsam_ run name")
        run(method, sets, diameter)
