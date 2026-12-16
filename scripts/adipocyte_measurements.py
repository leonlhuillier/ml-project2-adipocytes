import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import ROOT, PREDICTIONS, list_unique_crops, split_crops

OUT = ROOT / "results" / "measurements"
EFFECTS = ROOT / "results" / "training_effects"
MODELS = {"StarDist": "sd_he_aug_last", "Cellpose 2": "cp2_aug60", "Cellpose-SAM": "cpsam_aug"}
COLORS = ["#2067B5", "#C45512", "#008276"]
INK = "#1F354C"
FAMILIES = {"numbered": "Numbered images", "ndpi": "NDPI images"}


def areas(mask):
    # Count pixels for each positive instance ID, including labels at the image edges.
    """Count the pixels in each labelled cell.

    Returns:
        An array of cell areas in pixels.
    """
    return np.unique(mask[mask > 0], return_counts=True)[1]


def pixel_size_um(path):
    """Return pixel width and height in micrometres from ImageJ TIFF metadata.

    Returns:
        A pair containing pixel width and height in micrometres.
    """
    with tifffile.TiffFile(path) as tif:
        unit = (tif.imagej_metadata or {}).get("unit", "")
        if unit not in ("µm", "um", "\\u00B5m"):
            raise ValueError(f"Missing micrometre calibration in {path}")
        page = tif.pages[0]
        sizes = []

        for tag in ("XResolution", "YResolution"):
            numerator, denominator = page.tags[tag].value
            sizes.append(denominator / numerator)

        return tuple(sizes)


def write_table(filename, rows):
    """Write measurement rows to a CSV file.

    Returns:
        None.
    """
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pooled_areas(crops, values, family):
    """Combine cell areas for one image source.

    Returns:
        An array of cell areas in pixels.
    """
    return np.concatenate([v for crop, v in zip(crops, values) if crop.family == family])


def pooled_diameters_um(crops, values, pixel_sizes, family):
    """Calculate each equivalent diameter before pooling cells from a source.

    Returns:
        An array of equivalent cell diameters in micrometres.
    """
    return np.concatenate([2 * np.sqrt(v * sx * sy / np.pi)
                           for crop, v, (sx, sy) in zip(crops, values, pixel_sizes)
                           if crop.family == family])


def measure(crops, runs):
    """Keep native pixels and compare every prediction with its own reference.

    Returns:
        A tuple of per-model counts, coverage and cell areas.
    """
    sizes = {"Ground truth": []}
    counts, coverage, details, summary = {}, {}, [], []
    shapes = []
    pixel_sizes = [pixel_size_um(c.image_path) for c in crops]

    for crop in crops:
        truth = tifffile.imread(crop.mask_path)
        shapes.append(truth.shape)
        sizes["Ground truth"].append(areas(truth))

    for name, (folder, rows) in runs.items():
        assert [r["host"] for r in rows] == [c.host for c in crops]
        sizes[name] = []

        for i, (crop, row) in enumerate(zip(crops, rows)):
            mask = tifffile.imread(folder / crop.name)
            assert mask.shape == shapes[i]
            pred = areas(mask)
            sizes[name].append(pred)
            ref = sizes["Ground truth"][i]
            assert (len(ref), len(pred)) == (row["n_true"], row["n_pred"])
            true_pct, pred_pct = 100 * ref.sum()/mask.size, 100 * pred.sum()/mask.size
            assert np.allclose([true_pct, pred_pct], [100*row["fat_true"], 100*row["fat_pred"]])
            hits = len(row["matched_ious"])
            details.append(dict(model=name, image=crop.name, family=crop.family, annotated=len(ref),
                                predicted=len(pred), matched=hits, missed=len(ref)-hits, extra=len(pred)-hits,
                                annotated_percent=true_pct, predicted_percent=pred_pct))

    mean_rows, diameter_rows = [], []

    for name, values in sizes.items():
        counts[name] = np.array([len(v) for v in values])
        coverage[name] = np.array([100*v.sum()/np.prod(shape) for v, shape in zip(values, shapes)])
        medians = {}

        for family in FAMILIES:
            cells = pooled_areas(crops, values, family)
            # Pool individual cells within a single resolution, including unmatched detections.
            truth = pooled_areas(crops, sizes["Ground truth"], family)
            if name != "Ground truth":
                mean = cells.mean() if cells.size else np.nan
                mean_rows.append(dict(model=name, source=family, annotated_mean_px2=truth.mean(),
                                      predicted_mean_px2=mean, relative_error_percent=100*abs(mean-truth.mean())/truth.mean()))
                true_diameter = np.mean(2 * np.sqrt(truth / np.pi))
                pred_diameter = np.mean(2 * np.sqrt(cells / np.pi)) if cells.size else np.nan
                diameter_rows.append(dict(model=name, source=family, annotated_mean_px=true_diameter,
                                          predicted_mean_px=pred_diameter,
                                          relative_error_percent=100*abs(pred_diameter-true_diameter)/true_diameter))
                true_um = pooled_diameters_um(crops, sizes["Ground truth"], pixel_sizes, family).mean()
                pred_values_um = pooled_diameters_um(crops, values, pixel_sizes, family)
                pred_um = pred_values_um.mean() if pred_values_um.size else np.nan
                scales = [p for c, p in zip(crops, pixel_sizes) if c.family == family]
                diameter_rows[-1].update(pixel_width_um_min=min(p[0] for p in scales),
                                         pixel_width_um_max=max(p[0] for p in scales),
                                         pixel_height_um_min=min(p[1] for p in scales),
                                         pixel_height_um_max=max(p[1] for p in scales),
                                         annotated_mean_um=true_um, predicted_mean_um=pred_um,
                                         relative_error_um_percent=100*abs(pred_um-true_um)/true_um)
            medians[family + "_median_px2"] = np.median(cells) if cells.size else np.nan

        hits = sum(len(r["matched_ious"]) for r in runs[name][1]) if name in runs else counts[name].sum()
        summary.append(dict(model=name, total=counts[name].sum(), matched=hits,
                            missed=counts["Ground truth"].sum()-hits, extra=counts[name].sum()-hits,
                            mean_absolute_count_error=np.mean(abs(counts[name]-counts["Ground truth"])),
                            mean_percent=coverage[name].mean(),
                            mean_absolute_error_pp=np.mean(abs(coverage[name]-coverage["Ground truth"])),
                            **medians))

    write_table("by_image.csv", details)
    write_table("summary.csv", summary)
    write_table("mean_areas.csv", mean_rows)
    write_table("mean_diameters.csv", diameter_rows)
    return counts, coverage, sizes


def save(fig, name):
    """Save and close a measurement figure.

    Returns:
        None.
    """
    fig.savefig(OUT / (name + ".png"), dpi=165, bbox_inches="tight")
    plt.close(fig)


def plot_images(crops, values, percent=False):
    # Values are printed so differences on small crops are easy to see.
    """Plot counts or coverage for each crop and model.

    Returns:
        None.
    """
    names = ["Ground truth", *MODELS]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set(xlim=(-.65, 3.5), ylim=(15.2, -1.7))
    ax.axis("off")
    title = "Image area covered by adipocytes (%)" if percent else "Number of adipocytes"
    ax.set_title(title, loc="left", color=INK, fontsize=16, weight="bold", pad=10)

    for i, crop in enumerate(crops):
        label = crop.name.split(".")[0].split("-")[0] + " " + crop.name.split("_")[-1].split(".")[0]
        ax.text(-.64, i, f"{i+1:02}   {label}", va="center", size=10, color=INK)
        if i % 2 == 0:
            ax.axhspan(i-.5, i+.5, color="#F2F6FA", zorder=0)

    ax.axhline(7.5, color="#AABBCB", lw=.9)
    ax.axhline(13.55, color=INK, lw=1)
    ax.text(-.64, 14.4, "Mean per image" if percent else "Total", color=INK, weight="bold", va="center")

    for j, (name, color) in enumerate(zip(names, [INK]+COLORS)):
        x = .52 + .86*j
        ax.text(x, -1.05, name, color=color, weight="bold", ha="center")
        data = values[name]

        for i, v in enumerate(data):
            ax.text(x, i, f"{v:.1f}" if percent else str(v), color=INK, ha="center", va="center")

        total = f"{np.mean(data):.2f}%" if percent else str(sum(data))
        ax.text(x, 14.4, total, color=color, ha="center", va="center", weight="bold")

    save(fig, "coverage" if percent else "counts")


def plot_area_distribution(crops, sizes):
    """Use the same bins for every model within each resolution.

    Returns:
        None; saves the distribution figure.
    """
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharey="row", sharex="row")

    for row, (family, label) in enumerate(FAMILIES.items()):
        def pool(name):
            """Combine areas from the current image source for one model.

            Returns:
                An array of cell areas.
            """
            return np.concatenate([a for c, a in zip(crops, sizes[name]) if c.family == family])
        truth = pool("Ground truth")
        largest = max(pool(name).max(initial=0) for name in ["Ground truth", *MODELS])
        width = 100 if row == 0 else 1500
        bins = np.arange(0, largest + width + 1, width)

        for ax, name, color in zip(axes[row], MODELS, COLORS):
            pred = pool(name)
            ax.hist(truth, bins=bins, color="#D3DFEA", label=f"Labels ({len(truth)})")
            ax.hist(pred, bins=bins, histtype="step", color=color, lw=2, label=f"Model ({len(pred)})")
            ax.set_xlim(0, bins[-1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.tick_params(labelsize=9)
            ax.legend(frameon=False, fontsize=9, loc="upper right")
            ax.set_xlabel("Cell area (pixels²)")
            if row == 0:
                ax.set_title(name, color=color, weight="bold")

        axes[row, 0].set_ylabel(label + "\nNumber of adipocytes")

    fig.tight_layout(h_pad=2)
    save(fig, "area_distribution")


def export_measurements(crops, scores):
    """Write measurements for available runs and compare the three augmented models.

    Returns:
        None; writes measurement tables and available figures.
    """
    OUT.mkdir(exist_ok=True, parents=True)
    names = {key: name for name, key in MODELS.items()}
    runs = {names.get(key, key): (PREDICTIONS / key / "test", result["test"])
            for key, result in scores.items() if "test" in result}

    for path in sorted(EFFECTS.glob("sd_effect_*.json")):
        folder = path.with_suffix("")
        if path.stem.startswith("sd_effect_60_") and not folder.exists():
            folder = EFFECTS / path.stem.replace("sd_effect_60_", "sd_effect_")
        if all((folder / c.name).is_file() for c in crops):
            runs[path.stem] = (folder, json.loads(path.read_text()))

    if not runs:
        return
    counts, coverage, sizes = measure(crops, runs)
    if not all(name in runs for name in MODELS):
        return
    plot_images(crops, counts)
    plot_area_distribution(crops, sizes)
    plot_images(crops, coverage, percent=True)


if __name__ == "__main__":
    path = ROOT / "results" / "scores.json"
    export_measurements(split_crops(list_unique_crops())["test"],
                        json.loads(path.read_text()) if path.exists() else {})
