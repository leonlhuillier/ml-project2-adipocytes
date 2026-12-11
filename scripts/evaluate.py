"""Score every saved prediction against the ground truth (any environment).

    python scripts/evaluate.py         # results/predictions/ -> results/scores.json

For each method and image set (test, robustness/<variant>), one record per image with what
all the metrics need (see adipocytes.evaluate.score_image); the metrics and their bootstrap
intervals are computed from these records by scripts/figures.py.
"""

import json
import sys
from pathlib import Path

import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import PREDICTIONS, ROOT, evaluation_sets, list_unique_crops, load  # noqa: E402
from adipocytes.evaluate import metric, score_image  # noqa: E402


def main():
    sets = evaluation_sets(list_unique_crops())
    truth = {name: [load(c, harmonise=False)[1] for c in crops] for name, crops in sets.items()}
    scores = {}
    for method_dir in sorted(p for p in PREDICTIONS.iterdir() if p.is_dir()):
        method = method_dir.name
        scores[method] = {"seconds_per_crop": float((method_dir / "seconds_per_crop.txt").read_text())}
        for name, crops in sets.items():
            if (method_dir / name).is_dir():
                scores[method][name] = [score_image(gt, tifffile.imread(method_dir / name / c.name), c.host, c.family)
                                        for c, gt in zip(crops, truth[name])]
        print(f"{method:<16} test F1 = {metric(scores[method]['test'], 'f1'):.3f}")
    with open(ROOT / "results" / "scores.json", "w") as f:
        json.dump(scores, f, indent=1)


if __name__ == "__main__":
    main()
