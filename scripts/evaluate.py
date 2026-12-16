"""Score every saved prediction against the ground truth (any environment).

    python scripts/evaluate.py         # results/predictions/ -> results/scores.json and results/measurements/

For each method and image set (test, robustness/<variant>), one record per image with what
all the metrics need (see adipocytes.evaluate.score_image); the metrics and their bootstrap
intervals are computed from these records by scripts/figures.py.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import PREDICTIONS, ROOT, evaluation_sets, list_unique_crops, load  # noqa: E402
from adipocytes.evaluate import bootstrap, metric, score_image  # noqa: E402


def print_comparison(scores, sets):
    """Print the same metrics for every method, with bootstrap intervals by original crop."""
    writer = csv.writer(sys.stdout)
    writer.writerow(["set", "method", "crops", "f1", "ci_low", "ci_high", "precision", "recall",
                     "pixel_iou", "count_mae", "fat_fraction_mae", "test_seconds_per_crop"])
    for key in sets:
        for method, result in scores.items():
            if key not in result:
                continue
            rows = result[key]
            f1, (lo, hi) = bootstrap(rows, "f1")
            precision = metric(rows, "precision") if any(r["n_pred"] for r in rows) else float("nan")
            values = [f1, lo, hi, precision] + [metric(rows, m) for m in
                                                ("recall", "pixel_iou", "count_error", "fat_error")]
            seconds = result["seconds_per_crop"] if key == "test" else ""
            writer.writerow([key, method, len(rows), *[f"{v:.5f}" for v in values], seconds])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="Print the comparison without writing scores.json")
    args = parser.parse_args()
    sets = evaluation_sets(list_unique_crops())
    truth = {name: [load(c, harmonise=False)[1] for c in crops] for name, crops in sets.items()}
    scores = {}
    for method_dir in sorted(p for p in PREDICTIONS.iterdir() if p.is_dir()):
        method = method_dir.name
        if args.csv and not (method_dir / "seconds_per_crop.txt").is_file():
            print(f"Skipping {method}: missing timing", file=sys.stderr)
            continue
        scores[method] = {"seconds_per_crop": float((method_dir / "seconds_per_crop.txt").read_text())}
        for name, crops in sets.items():
            if args.csv and not all((method_dir / name / c.name).is_file() for c in crops):
                print(f"Skipping incomplete {method}/{name}", file=sys.stderr)
                continue
            if (method_dir / name).is_dir():
                scores[method][name] = [score_image(gt, tifffile.imread(method_dir / name / c.name), c.host, c.family)
                                        for c, gt in zip(crops, truth[name])]
        if args.csv:
            continue
        print(f"{method:<16} test F1 = {metric(scores[method]['test'], 'f1'):.3f}")
    if args.csv:
        print_comparison(scores, sets)
        return
    with open(ROOT / "results" / "scores.json", "w") as f:
        json.dump(scores, f, indent=1)

    # Use the original test images for cell counts, size distributions and coverage.
    from adipocyte_measurements import export_measurements
    export_measurements(sets["test"], scores)


if __name__ == "__main__":
    main()
