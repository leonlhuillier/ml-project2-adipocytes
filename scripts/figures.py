import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import PREDICTIONS, ROOT, data_dir, list_unique_crops, load, split_crops  # noqa: E402
from adipocytes.evaluate import bootstrap, metric  # noqa: E402
from adipocytes.models import MODELS  # noqa: E402
from adipocytes.viz import (BLUE, METHODS, ORANGE, TEXT, TEXT2, outcome_legend, show_ground_truth,  # noqa: E402
                            show_outcomes, style)

FIGURES = ROOT / "reports" / "figures"
CODES = {"TW": "threshold", "CZ": "cyto2", "SN": "sd_he_noaug", "SA": "sd_he_aug", "SL": "sd_he_aug_last",
         "CN": "cp2_noaug", "CA": "cp2_aug"}
VARIANTS = {"test": ("Orig", "original test crops"),
            "robustness/chain": ("Chain", "1-3 transforms (as in training)"),
            "robustness/add_adipocytes": ("Add", "added adipocytes"),
            "robustness/erase_membranes": ("Erase", "erased membranes"),
            "robustness/color_switch": ("Color", "colour change"),
            "robustness/blur_crop": ("Blur", "blur"),
            "robustness/rotate_flip": ("Rot", "rotation / flip"),
            "robustness/gaussian_noise": ("Noise", "Gaussian noise*"),
            "robustness/jpeg": ("Jpeg", "JPEG compression*"),
            "robustness/strong_blur": ("SBlur", "strong blur*"),
            "robustness/strong_color": ("SColor", "strong colour shift*")}
PAIRS = {"SD": ("sd_he_aug", "sd_he_noaug"), "SDL": ("sd_he_aug_last", "sd_he_noaug"), "CP": ("cp2_aug", "cp2_noaug"),
         "CNvsSN": ("cp2_noaug", "sd_he_noaug"), "CAvsSA": ("cp2_aug", "sd_he_aug"),
         "SNvsCZ": ("sd_he_noaug", "cyto2"), "CNvsCZ": ("cp2_noaug", "cyto2")}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6})


def save(fig, name):
    """Save a figure as PDF and PNG.

    Returns:
        None.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)

    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight",
                    pad_inches=0.02)

    print("->", FIGURES / f"{name}.pdf")


def read_csv(path):
    """Read numeric values from a CSV file.

    Returns:
        A list of dictionaries containing numeric values.
    """
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]


def run_info(name):
    """Read metadata for a training run.

    Returns:
        A dictionary of run metadata.
    """
    return json.load(open(MODELS / name / "run.json"))


# --------------------------------------------------------------------------- figures
def fig_augmentation():
    """One training crop and some of its augmented versions (240 x 240 window).

    Returns:
        None; saves the figure.
    """
    root = data_dir()
    image = lambda folder, name: tifffile.imread(root / folder / "images" / name)  # noqa: E731
    win = np.s_[180:420, 180:420]
    pasted = tifffile.imread(root / "augmented/train/masks/train_232.tif_r2_aug2.tif") > \
        tifffile.imread(root / "train/masks/232.tif_r2.tif").max()
    before, after = image("train", "252.tif_r2.tif"), image("augmented/train", "train_252.tif_r2_aug5.tif")
    rows, cols = np.where(np.any(before != after, axis=-1))            # where the membrane was erased
    r0, c0 = max(int(rows.mean()) - 40, 0), max(int(cols.mean()) - 40, 0)
    panels = [("original crop", image("train", "232.tif_r2.tif")[win]),
              ("+ 10 adipocytes (red)", image("augmented/train", "train_232.tif_r2_aug2.tif")[win].copy()),
              ("colour change", image("augmented/train", "train_232.tif_r2_aug5.tif")[win]),
              ("blur", image("augmented/train", "train_232.tif_r2_aug3.tif")[win]),
              ("erased membrane (zoom)", after[r0:r0 + 80, c0:c0 + 80]),
              ("erase + blur + rotate", image("augmented/train", "train_232.tif_r2_aug1.tif")[win])]
    panels[1][1][find_boundaries(pasted[win], mode="outer")] = (255, 0, 0)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.1, 1.35))

    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, color=TEXT)
        ax.axis("off")

    fig.tight_layout(pad=0.2)
    save(fig, "report_augmentation")


def fig_convergence():
    """F1 on the original validation crops during training, against training time.

    Returns:
        None; saves the figure.
    """
    fig, ax = plt.subplots(figsize=(3.45, 1.8))

    for name in ("sd_he_noaug", "sd_he_aug", "cp2_noaug", "cp2_aug"):
        label, colour, filled = METHODS[name]
        info, history = run_info(name), read_csv(MODELS / name / "val_f1_history.csv")
        minutes = [h["epoch"] / info["epochs"] * info["train_minutes"] for h in history]
        ax.plot(minutes, [h["f1"] for h in history], color=colour, lw=1.4, ls="-" if filled else "--", marker="o",
                ms=2.5, markerfacecolor=colour if filled else "white", label=label)

    # StarDist with augmentation keeps the weights of the epoch with the lowest validation loss
    losses = [h["val_loss"] for h in read_csv(MODELS / "sd_he_aug" / "history.csv")]
    info = run_info("sd_he_aug")
    t_best = (np.argmin(losses) + 1) / info["epochs"] * info["train_minutes"]
    ax.axvline(t_best, color=BLUE, lw=0.8, ls=":")
    ax.text(t_best + 0.8, 0.8575, "StarDist with aug.:\nweights kept\n(lowest val. loss)", color=TEXT2, fontsize=5.5)
    ax.set_xlabel("training time (minutes, 2 CPU cores)", color=TEXT2)
    ax.set_ylabel("F1, original validation crops", color=TEXT2)
    ax.set_ylim(0.855, 0.94)
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    save(fig, "report_convergence")


def fig_robustness(scores):
    """(a) F1 of every method on each perturbed copy of the test set; (b) gain due to augmentation.

    Returns:
        None; saves the figure.
    """
    y = np.arange(len(VARIANTS))[::-1].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})

    for k, (method, (label, colour, filled)) in enumerate(METHODS.items()):
        ax[0].scatter([metric(scores[method][v], "f1") for v in VARIANTS], y + (k - 2.5) * 0.12, s=12, label=label,
                      facecolor=colour if filled else "white", edgecolor=colour, linewidth=1.0, zorder=3)

    ax[0].set_yticks(y, [name for _, name in VARIANTS.values()])
    ax[0].set_xlabel("test F1 at IoU 0.5", color=TEXT2)
    ax[0].set_xlim(0.2, 1)
    ax[0].set_title("(a) F1 on perturbed copies of the 14 test crops", color=TEXT, loc="left")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=1.2)

    for offset, (a, b, colour, label) in ((0.13, ("sd_he_aug", "sd_he_noaug", BLUE, "StarDist")),
                                           (-0.13, ("cp2_aug", "cp2_noaug", ORANGE, "Cellpose 2"))):

        for i, v in enumerate(VARIANTS):
            d, interval = bootstrap(scores[a][v], "f1", minus=scores[b][v])
            ax[1].plot(interval, [y[i] + offset] * 2, color=colour, lw=1.1)
            ax[1].scatter([d], [y[i] + offset], color=colour, s=12, zorder=3, label=label if i == 0 else None)

    ax[1].axvline(0, color="#999999", lw=0.8)
    ax[1].set_yticks(y, [""] * len(y))
    ax[1].set_xlabel("F1 with aug. - F1 without aug. (95% interval)", color=TEXT2)
    ax[1].set_title("(b) Effect of training augmentation", color=TEXT, loc="left")
    ax[1].legend(frameon=False, loc="upper right")

    for a_ in ax:
        style(a_)
        a_.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        a_.grid(axis="y", visible=False)

        for separator in (y[1] - 0.5, y[6] - 0.5):        # training transformations | never seen
            a_.axhline(separator, color="#cccccc", lw=0.6, ls=":")

    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    save(fig, "report_robustness")


def fig_tau(scores):
    """Test F1 as the IoU required for a match increases.

    Returns:
        None; saves the figure.
    """
    taus = [0.5, 0.6, 0.7, 0.8, 0.9]
    fig, ax = plt.subplots(figsize=(3.45, 1.75))

    for method, (label, colour, filled) in METHODS.items():
        ax.plot(taus, [metric(scores[method]["test"], "f1", t) for t in taus], color=colour, lw=1.2,
                ls="-" if filled else "--", marker="o", ms=2.5, markerfacecolor=colour if filled else "white",
                label=label)

    ax.set_xlabel(r"IoU matching threshold $\tau$", color=TEXT2)
    ax.set_ylabel("test F1", color=TEXT2)
    ax.set_ylim(0, 1)
    style(ax)
    ax.legend(frameon=False, loc="lower left", fontsize=5.5)
    fig.tight_layout(pad=0.2)
    save(fig, "report_f1_vs_tau")


def fig_predictions():
    """Every method on two test crops: the numbered and the ndpi crop with the most adipocytes.

    Returns:
        None; saves the figure.
    """
    test = split_crops(list_unique_crops())["test"]
    most = lambda family: max((c for c in test if c.family == family),  # noqa: E731
                              key=lambda c: len(np.unique(load(c, harmonise=False)[1])))
    rows = [(most("numbered"), "numbered slide\n(200×200 zoom)"), (most("ndpi"), "ndpi slide\n(whole crop)")]
    fig, axes = plt.subplots(2, len(METHODS) + 1, figsize=(7.16, 3.06))

    for row, (crop, label) in enumerate(rows):
        image, gt = load(crop, harmonise=False)
        h, w = gt.shape
        window = (h // 2 - 100, h // 2 + 100, w // 2 - 100, w // 2 + 100) if crop.family == "numbered" else None
        show_ground_truth(axes[row, 0], image, gt, window, lw=0.5)
        axes[row, 0].set_ylabel(label, fontsize=6.5, color=TEXT)
        if row == 0:
            axes[row, 0].set_title("Image + ground truth", fontsize=6.5, color=TEXT, pad=11)

        for ax, (method, (name, _, _)) in zip(axes[row, 1:], METHODS.items()):
            tp, fp, fn = show_outcomes(ax, image, gt, tifffile.imread(PREDICTIONS / method / "test" / crop.name),
                                       window, lw=0.55)
            if row == 0:
                ax.set_title(name.replace(", ", ",\n", 1), fontsize=6, color=TEXT, pad=11, linespacing=1.0)
            ax.text(0.5, -0.03, f"F1 {2 * tp / (2 * tp + fp + fn):.2f} · {fp} FP · {fn} FN", transform=ax.transAxes,
                    ha="center", va="top", fontsize=5.3, color=TEXT2)

        print(f"   row {row + 1}: {crop.name}")

    outcome_legend(fig, y=-0.01, fontsize=6)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.86, bottom=0.12, wspace=0.04, hspace=0.32)
    save(fig, "report_qualitative")


# --------------------------------------------------------------------------- numbers
def signed(x):
    """Format a signed value for LaTeX.

    Returns:
        A formatted string.
    """
    return f"{x:+.3f}".replace("-", "$-$").replace("+", "$+$")


def numbers(scores):
    """Calculate and write report numbers and the results table.

    Returns:
        None.
    """
    macros, table = {}, {}

    for code, method in CODES.items():
        test = scores[method]["test"]
        m = {"F": metric(test, "f1"), "Fnine": metric(test, "f1", 0.9), "P": metric(test, "precision"),
             "R": metric(test, "recall"), "Px": metric(test, "pixel_iou"), "Mi": metric(test, "matched_iou"),
             "Cnt": metric(test, "count_error"), "Fat": metric(test, "fat_error"),
             "Fndpi": metric([r for r in test if r["family"] == "ndpi"], "f1"),
             "Fnum": metric([r for r in test if r["family"] == "numbered"], "f1"),
             "Sec": scores[method]["seconds_per_crop"],
             "Tmin": run_info(method)["train_minutes"] if (MODELS / method / "run.json").exists() else 0.0}
        m["Flo"], m["Fhi"] = bootstrap(test, "f1")[1]

        for key, value in m.items():
            macros[code + key] = (f"{value:.1f}" if key in ("Cnt", "Tmin") else
                                  f"{value:.2f}" if key == "Sec" and value < 1 else
                                  f"{value:.1f}" if key == "Sec" else f"{value:.3f}")

        if (MODELS / method / "thresholds.json").exists():               # StarDist: probability / NMS
            t = json.load(open(MODELS / method / "thresholds.json"))
            macros[code + "thr"] = f"{t['prob']:.2f}\\,/\\,{t['nms']:.1f}"

        for v, (short, _) in VARIANTS.items():
            if v in scores[method]:
                macros[f"r{code}{short}"] = f"{metric(scores[method][v], 'f1'):.3f}"

        table[code] = m

    for pair, (a, b) in PAIRS.items():

        for v, (short, _) in VARIANTS.items():
            d, (lo, hi) = bootstrap(scores[a][v], "f1", minus=scores[b][v])
            macros[f"d{pair}{short}"], macros[f"ci{pair}{short}"] = signed(d), f"[{signed(lo)}, {signed(hi)}]"

        for short, name, tau in (("Px", "pixel_iou", 0.5), ("Nine", "f1", 0.9), ("Mi", "matched_iou", 0.5)):
            d, (lo, hi) = bootstrap(scores[a]["test"], name, tau, minus=scores[b]["test"])
            macros[f"d{short}{pair}"], macros[f"ci{short}{pair}"] = signed(d), f"[{signed(lo)}, {signed(hi)}]"

    # results table: one row per method, best value of each column in bold
    names = {"TW": "Threshold + watershed & --", "CZ": "Cellpose 2 cyto2, no training & --",
             "SN": "StarDist, fine-tuned & no", "SA": "StarDist, fine-tuned & yes",
             "SL": r"\quad same, last epoch$^\dagger$ & yes", "CN": "Cellpose 2, fine-tuned & no",
             "CA": "Cellpose 2, fine-tuned & yes"}
    columns = [("F", 3, max), ("Fnine", 3, max), ("P", 3, max), ("R", 3, max), ("Px", 3, max), ("Mi", 3, max),
               ("Cnt", 1, min), ("Fat", 3, min), ("Fndpi", 2, max), ("Fnum", 2, max)]
    best = {c: pick(round(m[c], d) for code, m in table.items() if code != "SL") for c, d, pick in columns}
    rows = []

    for code, m in table.items():
        cells = [names[code], f"{m['Tmin']:.0f}", f"{m['Sec']:.2f}" if m["Sec"] < 1 else f"{m['Sec']:.1f}"]

        for c, d, _ in columns:
            s = f"{m[c]:.{d}f}".removeprefix("0")
            if code != "SL" and round(m[c], d) == best[c]:
                s = rf"\textbf{{{s}}}"
            if c == "F":
                s += rf" {{\scriptsize [{m['Flo']:.3f}, {m['Fhi']:.3f}]}}".replace("0.", ".")
            cells.append(s)

        rows.append(" & ".join(cells) + r" \\" + ("\n\\midrule" if code == "CZ" else ""))

    out = ROOT / "reports" / "report_numbers.tex"
    out.write_text("% generated by scripts/figures.py -- do not edit\n"
                   + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()))
                   + "\n\\newcommand{\\ResultsRows}{%\n" + "\n".join(rows) + "\n}\n")
    print("->", out, f"({len(macros)} numbers)")
    print("\n".join(rows))


if __name__ == "__main__":
    scores = json.load(open(ROOT / "results" / "scores.json"))
    fig_augmentation()
    fig_convergence()
    fig_robustness(scores)
    fig_tau(scores)
    fig_predictions()
    numbers(scores)
