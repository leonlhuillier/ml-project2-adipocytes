"""Look at the predictions of every method on each test crop, against the ground truth.

    python scripts/show_predictions.py              # one figure per test crop
    python scripts/show_predictions.py 608 --show   # crops whose name contains '608', in a window

Needs the masks saved by scripts/predict.py. Each panel draws one method's prediction on the
image in grey: correct adipocytes (TP) in aqua, false detections (FP) in red, missed adipocytes
(FN) filled in amber, with the same matching as the F1 score.
Output: reports/figures/predictions/<crop>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import PREDICTIONS, ROOT, list_unique_crops, load, split_crops  # noqa: E402
from adipocytes.evaluate import object_ids  # noqa: E402
from adipocytes.viz import METHODS, TEXT, TEXT2, outcome_legend, show_ground_truth, show_outcomes  # noqa: E402


def crop_figure(crop):
    import matplotlib.pyplot as plt
    image, gt = load(crop, harmonise=False)
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 7.4))
    axes = axes.ravel()
    show_ground_truth(axes[0], image, gt, lw=0.9)
    axes[0].set_title(f"Image + ground truth ({len(object_ids(gt))} adipocytes)", fontsize=10, color=TEXT)
    for ax, (method, (label, _, _)) in zip(axes[1:], METHODS.items()):
        tp, fp, fn = show_outcomes(ax, image, gt, tifffile.imread(PREDICTIONS / method / "test" / crop.name), lw=1.0)
        f1 = f"F1 {2 * tp / (2 * tp + fp + fn):.2f}, " if tp + fp + fn else ""
        ax.set_title(label, fontsize=10, color=TEXT, pad=14)
        ax.text(0.5, 1.012, f"{f1}{tp} TP, {fp} FP, {fn} FN", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.5, color=TEXT2)
    axes[-1].axis("off")
    fig.suptitle(crop.name.replace(".tif", ""), fontsize=11, color=TEXT, y=0.99)
    outcome_legend(fig, y=0.005, fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.06, wspace=0.06, hspace=0.2)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crop", nargs="?", default="", help="only crops whose name contains this text")
    ap.add_argument("--show", action="store_true", help="open the figures in a window (zoom with the loupe)")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "reports" / "figures" / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for crop in split_crops(list_unique_crops())["test"]:
        if args.crop in crop.name:
            fig = crop_figure(crop)
            fig.savefig(out / (crop.name.replace(".tif", "").replace(" ", "_") + ".png"), dpi=130)
            print("->", out / (crop.name.replace(".tif", "").replace(" ", "_") + ".png"))
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
