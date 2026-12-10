"""Print one table with every trained model and baseline, for the report.

    python results.py            # test scores without the 2 unannotated crops
    python results.py --all      # test scores on all test crops
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_all(key="test_clean"):
    """{method name: scores} from models/*/test_metrics.json and results/*.json."""
    rows = {}
    for f in sorted((ROOT / "models").glob("*/test_metrics.json")):
        rows[f.parent.name] = json.load(open(f))[key]
    for f in sorted((ROOT / "results").glob("*.json")):     # baselines, Cellpose-SAM, ...
        for name, res in json.load(open(f)).items():
            rows[name] = res[key]
    return rows


def print_table(key="test_clean"):
    header = (f"{'method':<34}{'F1@0.5':>8}{'F1@0.7':>8}{'prec.':>8}{'recall':>8}"
              f"{'pix IoU':>9}{'count err':>11}{'fat err':>9}")
    print(header)
    print("-" * len(header))
    rows = load_all(key)
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["0.5"]["f1_pooled"]):
        print(f"{name:<34}{r['0.5']['f1_pooled']:>8.3f}{r['0.7']['f1_pooled']:>8.3f}"
              f"{r['0.5']['precision']:>8.3f}{r['0.5']['recall']:>8.3f}{r['pixel_iou_mean']:>9.3f}"
              f"{r['count_abs_error_mean']:>11.1f}{r['fat_fraction_abs_error_mean']:>9.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include the unannotated test crops")
    print_table("test" if ap.parse_args().all else "test_clean")
