import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from augment import A, Host, SINGLE
from adipocytes.data import data_dir, list_unique_crops, split_crops, load, ROOT
from adipocytes.evaluate import bootstrap, metric, score_image
from adipocytes.models import MODELS, predict, segmenter

RESULTS = ROOT / "results" / "training_effects"

LABELS = dict(zip(["control", "chain"] + SINGLE, [
    "No added transformation", "Random mix (1–3)", "Add adipocytes",
    "Erase membranes", "Colour change", "Blur", "Rotate / flip"]))


def make_copy(kind):
    """Use training donors only. Keep a crop unchanged if the operation is impossible.

    Returns:
        The path to the generated training-copy folder.
    """
    folder = data_dir() / "training_effects" / kind
    if (folder / "manifest.csv").exists():
        return folder

    for sub in ("images", "masks"):
        (folder / sub).mkdir(parents=True, exist_ok=True)

    crops = split_crops(list_unique_crops())["train"]
    nuclei = None
    if kind in ("chain", "add_adipocytes"):
        from stardist.models import StarDist2D
        nuclei = StarDist2D.from_pretrained("2D_versatile_he")
    rows = []

    for i, crop in enumerate(crops):
        rng = np.random.default_rng([42, i])
        image, mask = load(crop, harmonise=False)
        out, donor_name = None, ""
        ops = kind
        if nuclei is not None:
            host = Host(crop, crops, nuclei)
            donor, pair = host.draw_donor(rng) if host.donors else (None, None)
            if kind == "chain":
                x, y, applied = A.augment_chain(image, mask, rng, pair, host.nuclei, host.size_scale)
                out, ops = (x, y), "+".join(applied)
            elif pair and mask.any():
                out = A.add_adipocytes(image, mask, *pair, host.nuclei, rng, host.size_scale)
            if out and "add_adipocytes" in ops:
                donor_name = donor.name
        elif kind != "control":
            out = getattr(A, kind)(image, mask, rng)
        if out is None or (not mask.any() and out[1].any()):
            out, ops, donor_name = (image, mask), "unchanged", ""
        name = f"{i:03}.tif"
        tifffile.imwrite(folder / "images" / name, out[0], compression="zlib")
        tifffile.imwrite(folder / "masks" / name, out[1].astype(np.uint16), compression="zlib")
        rows.append(dict(generated_image=name, host_name=crop.name, host_folder=crop.folder,
                         operations=ops, donor_name=donor_name))

    with (folder / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return folder


def score(name):
    # Only load the original test split, even if robustness copies exist.
    """Score a trained model on the original test crops.

    Returns:
        None; saves predictions and scores.
    """
    crops = split_crops(list_unique_crops())["test"]
    predictions, _ = predict(segmenter(name), crops)
    rows = [score_image(load(c, harmonise=False)[1], pred, c.host, c.family)
            for c, pred in zip(crops, predictions)]
    assert len(rows) == 14 and sum(r["n_true"] for r in rows) == 592
    RESULTS.mkdir(exist_ok=True, parents=True)
    # Keep the instance masks for cell counts, area distributions and image coverage.
    mask_dir = RESULTS / name
    mask_dir.mkdir(exist_ok=True)

    for crop, pred in zip(crops, predictions):
        tifffile.imwrite(mask_dir / crop.name, pred.astype(np.uint16), compression="zlib")

    path = RESULTS / f"{name}.json"
    if path.exists():
        assert np.isclose(metric(json.loads(path.read_text()), "f1"), metric(rows, "f1"))
    path.write_text(json.dumps(rows))
    print(name, metric(rows, "f1"), flush=True)


def run(kind):
    """Train each variant in a separate process so memory is released between runs.

    Returns:
        None; trains and scores the requested variant if needed.
    """
    name = f"sd_effect_{kind}"
    if (RESULTS / f"{name}.json").exists():
        return
    if not (MODELS / name / "run.json").exists():
        folder = make_copy(kind)
        subprocess.run([sys.executable, ROOT / "scripts" / "train_stardist.py",
                        "--name", name, "--train-copy", folder], check=True)
    subprocess.run([sys.executable, __file__, "--score", name], check=True)


def best_epoch(kind):
    """Find the epoch with the lowest validation loss.

    Returns:
        The one-based epoch number.
    """
    path = MODELS / f"sd_effect_{kind}" / "history.csv"
    with path.open() as file:
        losses = [float(row["val_loss"]) for row in csv.DictReader(file)]
    assert len(losses) == 60
    return int(np.argmin(losses)) + 1


def score_final_epoch(kind):
    """Use the saved last weights and tune thresholds on original validation images.

    Returns:
        None; saves or reuses final-epoch scores.
    """
    import shutil
    source = f"sd_effect_{kind}"
    target = f"sd_effect_60_{kind}"
    if (RESULTS / f"{target}.json").exists():
        return
    if best_epoch(kind) == 60:
        # Identical checkpoint and thresholds. Reuse the score without duplicating masks.
        shutil.copyfile(RESULTS / f"{source}.json", RESULTS / f"{target}.json")
        return
    if not (MODELS / target / "thresholds.json").exists():
        subprocess.run([sys.executable, ROOT / "scripts" / "train_stardist.py",
                        "--name", target, "--last-epoch-of", source], check=True)
    subprocess.run([sys.executable, __file__, "--score", target], check=True)


def plot_training_effects():
    """Compare training with and without augmentation at the same epoch.

    Returns:
        None; writes the summary table and plots.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Keep both checkpoint analyses in the CSV for reproducibility.
    summary = []

    for final, rule in [(True, "Epoch 60"), (False, "Lowest validation loss")]:
        prefix = "sd_effect_60_" if final else "sd_effect_"
        control = json.loads((RESULTS / f"{prefix}control.json").read_text())
        reference = [(r["host"], r["n_true"]) for r in control]
        assert len(reference) == 14 and len(set(reference)) == 14

        for kind in LABELS:
            rows = json.loads((RESULTS / f"{prefix}{kind}.json").read_text())
            assert [(r["host"], r["n_true"]) for r in rows] == reference
            gain, (lo, hi) = bootstrap(rows, "f1", minus=control)
            summary.append(dict(training=kind, selection=rule, epoch=60 if final else best_epoch(kind),
                                f1=metric(rows, "f1"), difference_pp=100*gain, low_pp=100*lo, high_pp=100*hi))

    with (RESULTS / "stardist_training_effects.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

    # Repeat the same control for every row so the direction of change is visible.
    runs = [r for r in summary if r["selection"] == "Epoch 60"]
    baseline = runs[0]["f1"] * 100
    variants = runs[1:]
    y = np.arange(len(variants))
    values = np.array([r["f1"] * 100 for r in variants])
    ink, blue, grey = "#18344C", "#1263B2", "#566B7F"
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=.21, right=.81, top=.74, bottom=.15)
    fig.text(.04, .91, "StarDist  /  Does training augmentation improve test F1?",
             color=ink, weight="bold", size=17)
    fig.text(.04, .85, "Same 14 unchanged test images  •  592 annotated cells  •  60 epochs for every run",
             color=grey, size=11)
    ax.set_yticks(y, [LABELS[r["training"]] for r in variants], color=ink, fontsize=11)
    ax.set_ylim(len(y)-.5, -.5)
    ax.set_xlim(min(values.min(), baseline)-.14, max(values.max(), baseline)+.14)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E6EDF4")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.axvline(baseline, ls="--", lw=1, color=grey, alpha=.6)
    ax.hlines(y, baseline, values, color="#A9BED2", lw=2.5)
    ax.scatter(np.full(len(y), baseline), y, color="white", edgecolors=grey, linewidths=2,
               s=80, zorder=3, label=f"Without augmentation ({baseline:.2f}%)")
    ax.scatter(values, y, color=blue, s=80, zorder=4, label="With the training augmentation shown")

    for i, row in enumerate(variants):
        sign = 1 if values[i] >= baseline else -1
        ax.annotate(f"{values[i]:.2f}%", (values[i], i), xytext=(sign*10, 0), textcoords="offset points",
                    ha="left" if sign > 0 else "right", va="center", color=blue, weight="bold")
        ax.text(1.13, i, f"{row['difference_pp']:+.2f}", transform=ax.get_yaxis_transform(),
                ha="center", va="center", color=ink, weight="bold")

    ax.text(1.13, 1.03, "Change (points)", transform=ax.transAxes, ha="center", color=ink, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=2, frameon=False, handletextpad=.3)
    ax.set_xlabel("Test F1 (%)", color=ink, labelpad=10)

    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"stardist_training_effects.{ext}", dpi=180)

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="Redraw from saved scores")
    parser.add_argument("--score", choices=[f"sd_effect_{tag}{k}" for k in LABELS for tag in ("", "60_")])
    args = parser.parse_args()
    if args.score:
        score(args.score)
    else:
        if not args.plot:

            for kind in LABELS:
                run(kind)
                score_final_epoch(kind)

            subprocess.run([sys.executable, ROOT / "scripts" / "adipocyte_measurements.py"], check=True)
        plot_training_effects()
