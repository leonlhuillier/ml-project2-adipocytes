"""Figures du rapport (taille colonne / pleine largeur du gabarit IEEE), à partir des résultats
déjà calculés : models/*/, results/*.json et data/.../augmented/.

    python scripts/report_figures.py        # -> reports/figures/report_*.pdf (+ .png)

Couleur = méthode (bleu StarDist, orange Cellpose 2, gris références) ; plein = avec
augmentation, creux / pointillé = sans.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_comparison import BLUE, DARK_GRAY, GRAY, ORANGE, TEXT, TEXT2, style  # noqa: E402
from robustness_test import VARIANTS, cluster_bootstrap  # noqa: E402

OUT = ROOT / "reports" / "figures"
DATA = ROOT / "data" / "ground_truth_round_2"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6})

MODELS = [("threshold_watershed", "Threshold + watershed", DARK_GRAY, True),
          ("cellpose2_cyto2_zeroshot", "Cellpose 2 cyto2, no training", GRAY, True),
          ("sd_he_noaug", "StarDist, without aug.", BLUE, False),
          ("sd_he_aug", "StarDist, with aug.", BLUE, True),
          ("cp2_noaug", "Cellpose 2, without aug.", ORANGE, False),
          ("cp2_aug", "Cellpose 2, with aug.", ORANGE, True)]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("->", OUT / f"{name}.pdf")


# --------------------------------------------------------------------------- augmentation
def fig_augmentation():
    aug = DATA / "augmented" / "train"
    rows = {r["generated_image"]: r for r in csv.DictReader(open(aug / "manifest.csv"))}

    def load(name, folder="train"):
        if name in rows:
            return tifffile.imread(aug / "images" / name), tifffile.imread(aug / "masks" / name)
        return tifffile.imread(DATA / folder / "images" / name), tifffile.imread(DATA / folder / "masks" / name)

    win = np.s_[180:420, 180:420]
    img0, m0 = load("232.tif_r2.tif")
    panels = [("original crop", img0[win], None)]
    img, m = load("train_232.tif_r2_aug2.tif")                    # add_adipocytes(10)
    new = m > m0.max()
    panels.append(("+ 10 adipocytes (red)", img[win], new[win]))
    panels.append(("colour change", load("train_232.tif_r2_aug5.tif")[0][win], None))
    panels.append(("blur", load("train_232.tif_r2_aug3.tif")[0][win], None))
    a, _ = load("252.tif_r2.tif")                                 # erase_membranes, zoom on the change
    b, _ = load("train_252.tif_r2_aug5.tif")
    rr, cc = np.where(np.any(a != b, axis=-1))
    r0, c0 = max(rr.mean().astype(int) - 40, 0), max(cc.mean().astype(int) - 40, 0)
    panels.append(("erased membrane (zoom)", b[r0:r0 + 80, c0:c0 + 80], None))
    panels.append(("erase + blur + rotate", load("train_232.tif_r2_aug1.tif")[0][win], None))
    fig, ax = plt.subplots(1, len(panels), figsize=(7.1, 1.35))
    for a_, (title, im, hl) in zip(ax, panels):
        im = im.copy()
        if hl is not None:
            im[find_boundaries(hl, mode="outer")] = (255, 0, 0)
        a_.imshow(im)
        a_.set_title(title, color=TEXT)
        a_.axis("off")
    fig.tight_layout(pad=0.2)
    save(fig, "report_augmentation")


# --------------------------------------------------------------------------- convergence
def fig_convergence():
    fig, ax = plt.subplots(figsize=(3.45, 1.8))
    for name, lab, col, filled in MODELS[2:]:
        d = ROOT / "models" / name
        if not (d / "test_metrics.json").exists():
            continue
        info = json.load(open(d / "test_metrics.json"))
        h = pd.read_csv(d / "val_f1_history.csv")
        t = h["epoch"] / info["epochs"] * info["train_minutes"]
        ax.plot(t, h["f1"], color=col, lw=1.4, ls="-" if filled else "--", marker="o", ms=2.5,
                markerfacecolor=col if filled else "white", label=lab)
    # StarDist with augmentation: weights kept = lowest validation loss (augmented + original val)
    h = pd.read_csv(ROOT / "models" / "sd_he_aug" / "history.csv")
    info = json.load(open(ROOT / "models" / "sd_he_aug" / "test_metrics.json"))
    t_best = (h["val_loss"].idxmin() + 1) / info["epochs"] * info["train_minutes"]
    ax.axvline(t_best, color=BLUE, lw=0.8, ls=":")
    ax.text(t_best + 0.8, 0.8575, "StarDist with aug.:\nweights kept\n(lowest val. loss)", color=TEXT2, fontsize=5.5)
    ax.set_xlabel("training time (minutes, 2 CPU cores)", color=TEXT2)
    ax.set_ylabel("F1, original validation crops", color=TEXT2)
    ax.set_ylim(0.855, 0.94)
    style(ax)
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    save(fig, "report_convergence")


# --------------------------------------------------------------------------- robustness
def fig_robustness():
    res = json.load(open(ROOT / "results" / "robustness.json"))
    labels = {"original": "original test crops", "chain": "1-3 transforms (as in training)",
              "add_adipocytes": "added adipocytes", "erase_membranes": "erased membranes",
              "color_switch": "colour change", "blur_crop": "blur", "rotate_flip": "rotation / flip",
              "gaussian_noise": "Gaussian noise*", "jpeg": "JPEG compression*",
              "strong_blur": "strong blur*", "strong_color": "strong colour shift*"}
    y = np.arange(len(VARIANTS))[::-1].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
    for k, (key, lab, col, filled) in enumerate(MODELS):
        off = (k - (len(MODELS) - 1) / 2) * 0.12
        ax[0].scatter([res[key][v]["f1"] for v in VARIANTS], y + off, s=12, label=lab,
                      facecolor=col if filled else "white", edgecolor=col, linewidth=1.0, zorder=3)
    ax[0].set_yticks(y, [labels[v] for v in VARIANTS])
    ax[0].set_xlabel("test F1 at IoU 0.5", color=TEXT2)
    ax[0].set_xlim(0.2, 1)
    ax[0].set_title("(a) F1 on perturbed copies of the 14 test crops", color=TEXT, loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=len(MODELS), bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.2, columnspacing=1.2)
    for j, (a, b, col, lab) in enumerate([("sd_he_aug", "sd_he_noaug", BLUE, "StarDist"),
                                           ("cp2_aug", "cp2_noaug", ORANGE, "Cellpose 2")]):
        for i, v in enumerate(VARIANTS):
            d, ci = cluster_bootstrap(res[a][v]["per_image"], res[b][v]["per_image"])
            yy = y[i] + (0.13 if j == 0 else -0.13)
            ax[1].plot(ci, [yy, yy], color=col, lw=1.1)
            ax[1].scatter([d], [yy], color=col, s=12, zorder=3, label=lab if i == 0 else None)
    ax[1].axvline(0, color="#999999", lw=0.8)
    ax[1].set_yticks(y, [""] * len(y))
    ax[1].set_xlabel("F1 with aug. - F1 without aug. (95% interval)", color=TEXT2)
    ax[1].set_title("(b) Effect of training augmentation", color=TEXT, loc="left")
    ax[1].legend(frameon=False, loc="upper right")
    for a_ in ax:
        style(a_)
        a_.tick_params(labelsize=6.5)
        a_.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        a_.grid(axis="y", visible=False)
        for sep in (y[1] - 0.5, y[6] - 0.5):
            a_.axhline(sep, color="#cccccc", lw=0.6, ls=":")
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    save(fig, "report_robustness")


# --------------------------------------------------------------------------- F1 vs tau (annexe)
def fig_tau():
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    taus = ["0.5", "0.6", "0.7", "0.8", "0.9"]
    files = {"threshold_watershed": ROOT / "results" / "baseline_classical.json",
             "cellpose2_cyto2_zeroshot": ROOT / "results" / "cellpose2_zeroshot.json"}
    for key, lab, col, filled in MODELS:
        f = files.get(key, ROOT / "models" / key / "test_metrics.json")
        if not f.exists():
            continue
        r = json.load(open(f))["test_clean"]
        ax.plot([float(t) for t in taus], [r[t]["f1_pooled"] for t in taus], color=col, lw=1.2,
                ls="-" if filled else "--", marker="o", ms=2.5, markerfacecolor=col if filled else "white", label=lab)
    ax.set_xlabel(r"IoU matching threshold $\tau$", color=TEXT2)
    ax.set_ylabel("test F1", color=TEXT2)
    ax.set_ylim(0, 1)
    style(ax)
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, loc="lower left", fontsize=5.5)
    fig.tight_layout(pad=0.2)
    save(fig, "report_f1_vs_tau")


if __name__ == "__main__":
    fig_augmentation()
    fig_convergence()
    fig_robustness()
    fig_tau()
