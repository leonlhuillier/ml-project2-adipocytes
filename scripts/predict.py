import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import PREDICTIONS, evaluation_sets, list_unique_crops  # noqa: E402
from adipocytes.models import predict, segmenter  # noqa: E402


def main():
    """Generate and save predictions for the requested models.

    Returns:
        None.
    """
    sets = evaluation_sets(list_unique_crops())

    for method in sys.argv[1:]:
        segment = segmenter(method)

        for set_name, crops in sets.items():
            masks, seconds = predict(segment, crops)
            folder = PREDICTIONS / method / set_name
            folder.mkdir(parents=True, exist_ok=True)

            for crop, labels in zip(crops, masks):
                tifffile.imwrite(folder / crop.name, labels.astype(np.uint16), compression="zlib")

            if set_name == "test":
                (PREDICTIONS / method / "seconds_per_crop.txt").write_text(f"{seconds:.3f}\n")
            print(f"{method:<16} {set_name:<28} {len(masks):>3} masks ({seconds:.2f} s per image)", flush=True)


if __name__ == "__main__":
    main()
