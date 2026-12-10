"""Figures de comparaison : convergence et performances de StarDist et Cellpose 2, sans / avec
images augmentées (plus cyto2 zero-shot et la baseline classique comme références).

    python scripts/plot_comparison.py        # -> reports/figures/comparison_*.png et .pdf

Lit models/<nom>/{history.csv, train_log.csv, val_f1_history.csv, test_metrics.json},
results/cellpose2_zeroshot.json et results/baseline_classical.json.
Couleur = méthode (bleu StarDist, orange Cellpose 2, gris références) ;
trait plein / barre pleine = avec augmentation, pointillé / hachuré = sans.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"

BLUE, ORANGE, GRAY, DARK_GRAY = "#257de0", "#f47230", "#9c9c9c", "#666666"
TEXT, TEXT2 = "#191919", "#666666"
STEPS, BATCH = 100, 8          # StarDist : 100 itérations de 8 patches par epoch

RUNS = {  # nom du dossier models/ -> (étiquette, couleur, avec augmentation ?)
    "sd_he_noaug": ("StarDist fine-tuned", BLUE, False),
    "sd_he_aug": ("StarDist fine-tuned", BLUE, True),
    "cp2_noaug": ("Cellpose 2 fine-tuned", ORANGE, False),
    "cp2_aug": ("Cellpose 2 fine-tuned", ORANGE, True),
}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def label(name):
    lab, _, aug = RUNS[name]
    return f"{lab}, {'with' if aug else 'without'} augmentation"


def load_runs():
    runs = {}
    for name in RUNS:
        d = ROOT / "models" / name
        if not (d / "test_metrics.json").exists():
            print(f"(pas encore de résultats pour {name})")
            continue
        r = {"test": json.load(open(d / "test_metrics.json"))["test_clean"]}
        if (d / "val_f1_history.csv").exists():
            r["f1"] = pd.read_csv(d / "val_f1_history.csv")
            if "images_seen" not in r["f1"]:                       # StarDist
                r["f1"]["images_seen"] = r["f1"]["epoch"] * STEPS * BATCH
        if (d / "history.csv").exists():                           # StarDist
            h = pd.read_csv(d / "history.csv")
            h["images_seen"] = (h["epoch"] + 1) * STEPS * BATCH
            r["loss"] = h.rename(columns={"loss": "loss", "val_loss": "val_loss"})
        elif (d / "train_log.csv").exists():                       # Cellpose 2
            r["loss"] = pd.read_csv(d / "train_log.csv")
        runs[name] = r
    refs = {}
    for f, lab, col in [("cellpose2_zeroshot.json", "Cellpose 2 cyto2, no training", GRAY),
                        ("baseline_classical.json", "Threshold + watershed", DARK_GRAY)]:
        if (ROOT / "results" / f).exists():
            refs[lab] = (json.load(open(ROOT / "results" / f))["test_clean"], col)
    return runs, refs


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    print("->", OUT / f"{name}.png")


# --------------------------------------------------------------------------- convergence
def start_points():
    """F1 sur la validation d'origine AVANT entraînement (x = 0) : StarDist H&E (noyaux) et cyto2."""
    pts = {}
    ps = ROOT / "results" / "per_source.json"
    if ps.exists() and "stardist_start_val_f1" in json.load(open(ps)):
        pts["sd_"] = json.load(open(ps))["stardist_start_val_f1"]
    zs = ROOT / "results" / "cellpose2_zeroshot.json"
    if zs.exists():
        z = json.load(open(zs))
        pts["cp2_"] = z["val_f1"][str(z["invert"])]
    return pts


def minutes(name, r, epochs_done):
    """Temps d'entraînement (min) après `epochs_done` epochs, proportionnel au temps total."""
    info = json.load(open(ROOT / "models" / name / "test_metrics.json"))
    return np.asarray(epochs_done, dtype=float) / info["epochs"] * info["train_minutes"]


def plot_convergence(runs, refs):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    ax = axes.ravel()
    start = start_points()
    xlab = "training time (minutes, 2 CPU cores)"
    # (a) et (b) : F1 sur la validation d'origine en fonction du temps d'entraînement
    for k in (0, 1):
        for name, r in runs.items():
            if "f1" not in r:
                continue
            _, col, aug = RUNS[name]
            x = list(minutes(name, r, r["f1"]["epoch"]))
            y = list(r["f1"]["f1"])
            prefix = "sd_" if name.startswith("sd_") else "cp2_"
            if k == 0 and prefix in start:              # point avant entraînement (x = 0)
                x, y = [0] + x, [start[prefix]] + y
            ax[k].plot(x, y, color=col, lw=2, ls="-" if aug else "--", marker="o", ms=4, label=label(name))
        ax[k].set_xlabel(xlab, fontsize=9, color=TEXT2)
        ax[k].set_ylabel("F1 at IoU 0.5 (original validation crops)", fontsize=9, color=TEXT2)
    ax[0].set_ylim(0, 1)
    ax[0].set_title("(a) Validation F1 during training (x = 0: model before training)", fontsize=10, color=TEXT, loc="left")
    ax[1].set_ylim(0.88, 0.935)
    ax[1].set_title("(b) Same, zoomed (checkpoints only)", fontsize=10, color=TEXT, loc="left")
    # (c) StarDist : pertes, (d) Cellpose 2 : pertes (fonctions de perte différentes -> deux panneaux)
    for k, prefix, title in [(2, "sd_", "(c) StarDist loss (every epoch)"),
                             (3, "cp2_", "(d) Cellpose 2 loss (logged at epochs 0, 5, 10, 20...)")]:
        for name, r in runs.items():
            if not name.startswith(prefix) or "loss" not in r:
                continue
            _, col, aug = RUNS[name]
            h = r["loss"]
            ep = h["epoch"] + 1                       # epochs terminées
            x = minutes(name, r, ep)
            ax[k].plot(x, h["loss"], color=col, lw=1, alpha=0.45, ls="-" if aug else "--",
                       label=f"train, {'with' if aug else 'without'} aug.")
            v = h.dropna(subset=["val_loss"])
            ax[k].plot(minutes(name, r, v["epoch"] + 1), v["val_loss"], color=col, lw=2,
                       ls="-" if aug else "--", marker="o" if prefix == "cp2_" else None, ms=4,
                       label="validation, original + augmented" if aug else "validation, original")
        ax[k].set_title(title, fontsize=10, color=TEXT, loc="left")
        ax[k].set_xlabel(xlab, fontsize=9, color=TEXT2)
        ax[k].set_ylabel("loss", fontsize=9, color=TEXT2)
    for a_ in ax:
        style(a_)
        a_.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "comparison_convergence")


# --------------------------------------------------------------------------- performances
def methods(runs, refs):
    """Liste (étiquette, couleur, hachuré ?, résultats test) dans un ordre fixe."""
    keys = {"Cellpose 2 cyto2, no training": "cellpose2_cyto2_zeroshot", "Threshold + watershed": "threshold_watershed"}
    out = [(lab, col, False, res, keys[lab]) for lab, (res, col) in refs.items()]
    for name in RUNS:
        if name in runs:
            lab, col, aug = RUNS[name]
            out.append((f"{lab}\n{'with' if aug else 'without'} aug.", col, not aug, runs[name]["test"], name))
    return out


def bootstrap_ci(key, metric, n_boot=2000, seed=0):
    """Intervalle de confiance à 95 % par bootstrap sur les crops de test (results/per_source.json)."""
    ps = ROOT / "results" / "per_source.json"
    if not ps.exists() or key not in json.load(open(ps)):
        return None
    pc = json.load(open(ps))[key]["per_crop"]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(pc), len(pc))
        if metric == "f1":
            tp, fp, fn = (sum(pc[i][k] for i in idx) for k in ("tp", "fp", "fn"))
            vals.append(2 * tp / (2 * tp + fp + fn))
        elif metric == "pixel_iou":
            vals.append(np.nanmean([pc[i]["pixel_iou"] for i in idx]))
        else:
            m = [v for i in idx for v in pc[i]["matched_ious"]]
            vals.append(np.mean(m) if m else np.nan)
    return np.nanpercentile(vals, [2.5, 97.5])


def plot_scores(runs, refs):
    ms = methods(runs, refs)
    metrics = [("F1 at IoU 0.5", "f1", lambda r: r["0.5"]["f1_pooled"]),
               ("pixel IoU", "pixel_iou", lambda r: r["pixel_iou_mean"]),
               ("IoU of matched cells", "matched", lambda r: r["0.5"].get("mean_matched_iou", np.nan))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (title, metric, get) in zip(axes, metrics):
        vals = [get(r) for _, _, _, r, _ in ms]
        x = np.arange(len(ms))
        for i, (lab, col, hatch, _, key) in enumerate(ms):
            ax.bar(x[i], vals[i], width=0.72, color="white" if hatch else col, edgecolor=col,
                   linewidth=1.5, hatch="////" if hatch else None)
            ci = bootstrap_ci(key, metric)
            top = vals[i]
            if ci is not None:
                ax.plot([x[i], x[i]], ci, color=TEXT, lw=1)
                ax.plot([x[i] - 0.08, x[i] + 0.08], [ci[0]] * 2, color=TEXT, lw=1)
                ax.plot([x[i] - 0.08, x[i] + 0.08], [ci[1]] * 2, color=TEXT, lw=1)
                top = max(top, ci[1])
            if np.isfinite(vals[i]):
                ax.text(x[i], top + 0.015, f"{vals[i]:.3f}", ha="center", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, [m[0] for m in ms], fontsize=7, rotation=35, ha="right")
        ax.set_title(title + " (test, bars = 95% bootstrap interval)", fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, 1.08)
        style(ax)
    fig.tight_layout()
    save(fig, "comparison_scores")


def plot_tau(runs, refs):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    taus = ["0.5", "0.6", "0.7", "0.8", "0.9"]
    for lab, col, hatch, r, _ in methods(runs, refs):
        ax.plot([float(t) for t in taus], [r[t]["f1_pooled"] for t in taus], color=col, lw=2,
                ls="--" if hatch else ("-" if col in (BLUE, ORANGE) else ":"),
                marker="o", ms=4, label=lab.replace("\n", ", "))
    ax.set_xlabel("IoU matching threshold τ", fontsize=9, color=TEXT2)
    ax.set_ylabel("F1 (test)", fontsize=9, color=TEXT2)
    ax.set_title("F1 as the matching becomes stricter", fontsize=10, color=TEXT, loc="left")
    ax.set_ylim(0, 1)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "comparison_f1_vs_tau")


def plot_per_source():
    ps = ROOT / "results" / "per_source.json"
    if not ps.exists():
        return
    d = json.load(open(ps))
    order = [("threshold_watershed", "Threshold + watershed", DARK_GRAY, False),
             ("cellpose2_cyto2_zeroshot", "Cellpose 2 cyto2, no training", GRAY, False),
             ("cp2_noaug", "Cellpose 2 FT, without aug.", ORANGE, True),
             ("cp2_aug", "Cellpose 2 FT, with aug.", ORANGE, False),
             ("sd_he_noaug", "StarDist FT, without aug.", BLUE, True),
             ("sd_he_aug", "StarDist FT, with aug.", BLUE, False)]
    order = [o for o in order if o[0] in d]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    w = 0.8 / len(order)
    for g, src in enumerate(["ndpi", "numbered"]):
        for i, (key, lab, col, hatch) in enumerate(order):
            v = d[key][src]["f1"]
            xpos = g + (i - (len(order) - 1) / 2) * w
            ax[0].bar(xpos, v, width=w * 0.9, color="white" if hatch else col, edgecolor=col,
                      linewidth=1.5, hatch="////" if hatch else None, label=lab if g == 0 else None)
            ax[0].text(xpos, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=TEXT)
    n = {src: d[order[0][0]][src]["n_crops"] for src in ["ndpi", "numbered"]}
    ax[0].set_xticks([0, 1], [f"ndpi slides ({n['ndpi']} test crops, cells ~85 px)",
                              f"numbered slides ({n['numbered']} test crops, cells ~25 px)"], fontsize=8)
    ax[0].set_ylim(0, 1.08)
    ax[0].set_title("(a) Test F1 at IoU 0.5 per image type", fontsize=10, color=TEXT, loc="left")
    ax[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for i, (key, lab, col, hatch) in enumerate(order):
        v = d[key]["seconds_per_crop"]
        ax[1].barh(i, v, color="white" if hatch else col, edgecolor=col, linewidth=1.5,
                   hatch="////" if hatch else None, height=0.7)
        ax[1].text(v, i, f" {v:.1f} s", va="center", fontsize=7.5, color=TEXT)
    ax[1].set_yticks(range(len(order)), [o[1] for o in order], fontsize=7.5)
    ax[1].invert_yaxis()
    ax[1].set_title("(b) Prediction time per test crop (2 CPU cores)", fontsize=10, color=TEXT, loc="left")
    ax[1].set_xlabel("seconds", fontsize=9, color=TEXT2)
    for a_ in ax:
        style(a_)
    ax[1].grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "comparison_per_source")


def print_table(runs, refs):
    print(f"\n{'method':<44}{'F1@0.5':>8}{'F1@0.9':>8}{'P':>7}{'R':>7}{'pixIoU':>8}{'matchIoU':>9}{'count':>7}")
    for lab, _, _, r, _ in methods(runs, refs):
        print(f"{lab.replace(chr(10), ', '):<44}{r['0.5']['f1_pooled']:>8.3f}{r['0.9']['f1_pooled']:>8.3f}"
              f"{r['0.5']['precision']:>7.3f}{r['0.5']['recall']:>7.3f}{r['pixel_iou_mean']:>8.3f}"
              f"{r['0.5'].get('mean_matched_iou', float('nan')):>9.3f}{r['count_abs_error_mean']:>7.1f}")


if __name__ == "__main__":
    runs, refs = load_runs()
    plot_convergence(runs, refs)
    plot_scores(runs, refs)
    plot_tau(runs, refs)
    plot_per_source()
    print_table(runs, refs)
