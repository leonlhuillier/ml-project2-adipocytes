"""Look at the predictions of every method on the test crops, against the ground truth.

Needs the masks written by scripts/save_predictions.py (results/predictions/<method>/).
Runs in either environment (only numpy, scikit-image, matplotlib, tifffile).

    python scripts/visualize_predictions.py                 # one figure per test crop + report figure
    python scripts/visualize_predictions.py --crop 601      # only the crops whose name contains '601'
    python scripts/visualize_predictions.py --show          # open the figures in a window (zoom with the loupe)

Each panel draws one method's prediction on the image in grey, coloured by its outcome at IoU 0.5
(same matching as the F1 score): correct adipocytes (TP) in aqua, false detections (FP) in red,
missed adipocytes (FN) filled in amber. Counts and F1 in the panel titles are for the whole crop.

Outputs: reports/figures/predictions/<crop>.png (all methods, whole crop) and
reports/figures/report_qualitative.pdf/png (two crops, zoomed, for the report).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adipocytes.data import list_unique_crops, load_image, load_mask, load_split, split_by_slide  # noqa: E402
from adipocytes.viz import outcome_legend, show_ground_truth, show_outcomes  # noqa: E402

PRED = ROOT / "results" / "predictions"
FIG = ROOT / "reports" / "figures"
METHODS = {"threshold_watershed": "Threshold + watershed",
           "cellpose2_cyto2_zeroshot": "Cellpose 2, no training",
           "sd_he_noaug": "StarDist, without aug.",
           "sd_he_aug": "StarDist, with aug.",
           "sd_he_aug_last": "StarDist, with aug., last epoch",
           "cp2_noaug": "Cellpose 2, without aug.",
           "cp2_aug": "Cellpose 2, with aug."}
# report figure: one crop per image type, chosen as the crop of that type with the most
# adipocytes (most to look at), and a 200 x 200 window at its centre for the dense one
REPORT_METHODS = ["threshold_watershed", "cellpose2_cyto2_zeroshot", "sd_he_noaug", "sd_he_aug",
                  "cp2_noaug", "cp2_aug"]
TEXT, TEXT2 = "#0b0b0b", "#5c5c5c"


def load(crop, methods):
    img, gt = load_image(crop.image_path), load_mask(crop.mask_path)
    preds = {m: tifffile.imread(PRED / m / crop.name) for m in methods}
    return img, gt, preds


def title(ax, name, c, fontsize):
    ax.set_title(name, fontsize=fontsize, color=TEXT, pad=11 if fontsize < 8 else 14)
    sub = (f"F1 {c['f1']:.2f}  ·  " if c["tp"] + c["fp"] + c["fn"] else "") + \
        f"{c['tp']} TP, {c['fp']} FP, {c['fn']} FN"
    ax.text(0.5, 1.012, sub, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=fontsize - 1.5, color=TEXT2)


def crop_figure(crop, methods):
    """All methods on the whole crop, 2 rows."""
    import matplotlib.pyplot as plt
    img, gt, preds = load(crop, methods)
    n = len(methods) + 1
    ncol = (n + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(3.1 * ncol, 7.4))
    axes = axes.ravel()
    show_ground_truth(axes[0], img, gt, lw=0.9)
    axes[0].set_title("Image + ground truth", fontsize=10, color=TEXT, pad=14)
    axes[0].text(0.5, 1.012, f"{gt.max() and len(np.unique(gt)) - 1} adipocytes", transform=axes[0].transAxes,
                 ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    for ax, m in zip(axes[1:], methods):
        title(ax, METHODS.get(m, m), show_outcomes(ax, img, gt, preds[m], lw=1.0), 10)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(crop.name.replace(".tif", ""), fontsize=11, color=TEXT, y=0.99)
    outcome_legend(fig, y=0.005, fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.06, wspace=0.06, hspace=0.2)
    return fig


def report_figure(crops):
    """Two crops (numbered slide zoomed, ndpi slide whole) x (ground truth + 6 methods)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(crops), len(REPORT_METHODS) + 1, figsize=(7.16, 1.32 * len(crops) + 0.42))
    for row, (crop, window, label) in enumerate(crops):
        img, gt, preds = load(crop, REPORT_METHODS)
        show_ground_truth(axes[row, 0], img, gt, window=window, lw=0.5)
        axes[row, 0].set_title("Image + ground truth" if row == 0 else "", fontsize=6.5, color=TEXT, pad=11)
        axes[row, 0].set_ylabel(label, fontsize=6.5, color=TEXT)
        for ax, m in zip(axes[row, 1:], REPORT_METHODS):
            c = show_outcomes(ax, img, gt, preds[m], window=window, lw=0.55)
            ax.set_title(METHODS[m].replace(", ", ",\n", 1) if row == 0 else "", fontsize=6, color=TEXT,
                         pad=11, linespacing=1.0)
            sub = f"F1 {c['f1']:.2f} · {c['fp']} FP · {c['fn']} FN"
            ax.text(0.5, -0.03, sub, transform=ax.transAxes, ha="center", va="top", fontsize=5.3,
                    color=TEXT2)
    outcome_legend(fig, y=-0.01, fontsize=6)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.86, bottom=0.12, wspace=0.04, hspace=0.32)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", default="", help="only crops whose name contains this text")
    ap.add_argument("--show", action="store_true", help="open the figures instead of only saving them")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [m for m in METHODS if (PRED / m).is_dir()]
    if not methods:
        sys.exit("No predictions found: run scripts/save_predictions.py first.")
    crops = list_unique_crops(verbose=False)
    _, _, c_tst = load_split(crops, split_by_slide(crops), "test")
    c_tst = [c for c in c_tst if not c.missing_annotation and args.crop in c.name]

    out = FIG / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for c in c_tst:
        fig = crop_figure(c, methods)
        f = out / (c.name.replace(".tif", "").replace(" ", "_") + ".png")
        fig.savefig(f, dpi=130)
        print("->", f)
        if not args.show:
            plt.close(fig)

    if not args.crop and all(m in methods for m in REPORT_METHODS):
        dense = lambda cs: max(cs, key=lambda c: len(np.unique(load_mask(c.mask_path))))  # noqa: E731
        num = dense([c for c in c_tst if c.family != "ndpi"])
        ndpi = dense([c for c in c_tst if c.family == "ndpi"])
        h, w = load_mask(num.mask_path).shape
        win = (h // 2 - 100, h // 2 + 100, w // 2 - 100, w // 2 + 100)
        fig = report_figure([(num, win, "numbered slide\n(200×200 zoom)"),
                             (ndpi, None, "ndpi slide\n(whole crop)")])
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"report_qualitative.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
        print("->", FIG / "report_qualitative.pdf", "|", num.name, "+", ndpi.name)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
