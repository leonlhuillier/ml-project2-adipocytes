"""Test de robustesse : les modèles généralisent-ils à des images perturbées ?

Le test officiel reste les 14 crops annotés d'origine. Ce script crée, UNIQUEMENT pour ce test,
des variantes perturbées de ces crops (jamais utilisées pour entraîner ni pour choisir quoi
que ce soit) et mesure la baisse de score de chaque modèle :

* chain           : 1 à 3 transformations tirées au hasard, comme les images augmentées
                    d'entraînement (x5 par crop) -> « dans la distribution » des modèles augmentés ;
* une transformation seule (x2 par crop) : add_adipocytes, erase_membranes, color_switch,
                    blur_crop, rotate_flip -> laquelle gêne quel modèle ;
* perturbations JAMAIS vues à l'entraînement (x2 par crop) : bruit gaussien, compression JPEG,
                    flou fort, changement de couleur fort -> vraie généralisation.

Le copier-coller n'utilise que des adipocytes d'AUTRES crops de test (même type d'image).

    conda activate stardist
    python scripts/robustness_test.py generate
    python scripts/robustness_test.py evaluate --tool baseline
    python scripts/robustness_test.py evaluate --tool stardist sd_he_noaug sd_he_aug
    conda activate cellpose2
    python scripts/robustness_test.py evaluate --tool cellpose cyto2 cp2_noaug cp2_aug
    conda activate stardist
    python scripts/robustness_test.py plot

Sorties : data/.../augmented/robustness/<variante>/, results/robustness.json,
          reports/figures/robustness.png
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adipocytes.data import (Crop, list_unique_crops, load_image, load_mask,  # noqa: E402
                             load_split, rescale_pair, resize_labels, split_by_slide)
from adipocytes.evaluate import evaluate_dataset, match, pixel_iou  # noqa: E402

SEED = 7                                    # différente de celle des images d'entraînement (42)
SINGLE = ["add_adipocytes", "erase_membranes", "color_switch", "blur_crop", "rotate_flip"]
UNSEEN = ["gaussian_noise", "jpeg", "strong_blur", "strong_color"]
VARIANTS = ["original", "chain"] + SINGLE + UNSEEN


# --------------------------------------------------------------------------- perturbations inédites
def gaussian_noise(image, rng):
    """Bruit de capteur : bruit gaussien d'écart-type 8 à 15 niveaux de gris par pixel."""
    noise = rng.normal(0, rng.uniform(8, 15), size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).round().astype(np.uint8)


def jpeg(image, rng):
    """Compression JPEG forte (qualité 15 à 35) : artefacts en blocs 8x8."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=int(rng.integers(15, 36)))
    return np.array(Image.open(buf))


def strong_blur(image, rng):
    """Flou fort (sigma 2 à 3), au-delà de celui vu à l'entraînement (0.5 à 1.5)."""
    from scipy.ndimage import gaussian_filter
    s = rng.uniform(2.0, 3.0)
    return np.clip(gaussian_filter(image.astype(np.float32), sigma=(s, s, 0)), 0, 255).round().astype(np.uint8)


def strong_color(image, rng):
    """Coloration très différente : contraste 0.7-1.3, gain par canal +-25 %, décalage +-30."""
    x = image.astype(np.float32)
    mean = x.mean(axis=(0, 1))
    x = (x - mean) * rng.uniform(0.7, 1.3) + mean
    x = x * rng.uniform(0.75, 1.25, size=3) + rng.uniform(-30, 30, size=3)
    return np.clip(x, 0, 255).round().astype(np.uint8)


# --------------------------------------------------------------------------- génération
def generate(args):
    import tifffile
    from stardist.models import StarDist2D
    from adipocytes import augmentation as A
    from generate_augmentations import detect_nuclei

    rng = np.random.default_rng(SEED)
    crops = list_unique_crops()
    split = split_by_slide(crops)
    _, _, tst = load_split(crops, split, "test", rescale=False, drop_missing_annotation=True)
    nuclei_model = StarDist2D.from_pretrained("2D_versatile_he")
    out_root = Path(tst[0].image_path).parents[2] / "augmented" / "robustness"
    shutil.rmtree(out_root, ignore_errors=True)
    rows = {v: [] for v in VARIANTS if v != "original"}

    for n, host in enumerate(tst):
        image, mask = tifffile.imread(host.image_path), tifffile.imread(host.mask_path)
        ndpi = host.family == "ndpi"
        donors = [c for c in tst if c.image_path != host.image_path and (c.family == "ndpi") == ndpi]
        nuclei = detect_nuclei(nuclei_model, image, host.family) if donors else None
        size_scale = 1.0 if ndpi else 0.25

        def donor():
            d = donors[int(rng.integers(len(donors)))]
            return tifffile.imread(d.image_path), tifffile.imread(d.mask_path)

        for variant in rows:
            for j in range(5 if variant == "chain" else 2):
                new = None
                if variant == "chain":
                    img, msk, ops = A.augment_chain(image, mask, rng, donor() if donors else None, nuclei, size_scale)
                    new = (img, msk, "+".join(ops))
                elif variant == "add_adipocytes":
                    if donors:
                        out = A.add_adipocytes_until_full(image, mask, *donor(), nuclei, rng,
                                                          size_scale=size_scale, max_added=10, verbose=False)
                        if out is not None:
                            new = (*out, variant)
                elif variant == "erase_membranes":
                    out = A.erase_membranes(image, mask, rng) if A.count_adipocytes(mask) >= 2 else None
                    if out is not None:
                        new = (*out, variant)
                elif variant in ("color_switch", "blur_crop", "rotate_flip"):
                    new = (*getattr(A, variant)(image, mask, rng), variant)
                else:                                   # perturbations inédites : le masque ne change pas
                    new = (globals()[variant](image, rng), mask, variant)
                if new is None:
                    continue                            # transformation impossible sur ce crop
                d = out_root / variant
                (d / "images").mkdir(parents=True, exist_ok=True)
                (d / "masks").mkdir(parents=True, exist_ok=True)
                name = f"test_{Path(host.name).stem}_{variant}{j + 1}.tif"
                tifffile.imwrite(d / "images" / name, new[0])
                tifffile.imwrite(d / "masks" / name, new[1])
                rows[variant].append({"generated_image": name, "host_folder": host.folder,
                                      "host_name": host.name, "operations": new[2]})
        print(f"  {n + 1}/{len(tst)} {host.name[:45]}", flush=True)

    for variant, rs in rows.items():
        with open(out_root / variant / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print(f"{variant:<16} {len(rs)} images")


# --------------------------------------------------------------------------- évaluation
def variant_crops(crops, variant):
    """Crops (objets Crop) d'une variante, avec le nom du crop d'origine (pour le bootstrap)."""
    split = split_by_slide(crops)
    if variant == "original":
        _, _, tst = load_split(crops, split, "test", rescale=False, drop_missing_annotation=True)
        return [(c, c.name) for c in tst]
    hosts = {(c.folder, c.name): c for c in crops}
    d = Path(crops[0].image_path).parents[2] / "augmented" / "robustness" / variant
    out = []
    with open(d / "manifest.csv", newline="") as f:
        for row in csv.DictReader(f):
            h = hosts[(row["host_folder"], row["host_name"])]
            name = row["generated_image"]
            out.append((Crop(name=name, folder=f"robustness/{variant}", image_path=d / "images" / name,
                             mask_path=d / "masks" / name, slide=h.slide, family=h.family), h.name))
    return out


def evaluate(args):
    crops = list_unique_crops(verbose=False)
    split = split_by_slide(crops)
    path = ROOT / "results" / "robustness.json"
    allres = json.load(open(path)) if path.exists() else {}

    if args.tool == "baseline":
        from adipocytes.baselines import classical_segmentation
        models = {"threshold_watershed": lambda img: classical_segmentation(img)}
    elif args.tool == "stardist":
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D

        def sd(model):
            return lambda img: model.predict_instances(normalize(img, 1, 99.8, axis=(0, 1, 2)),
                                                       show_tile_progress=False, verbose=False)[0]
        models = {n: sd(StarDist2D(None, name=n, basedir=str(ROOT / "models"))) for n in args.names}
    else:
        from cellpose.utils import diameters
        from cellpose2 import load_model, segment
        Y_trn = load_split(crops, split, "train", drop_missing_annotation=True)[1]
        diam = float(np.median([diameters(y)[0] for y in Y_trn if y.max() > 0]))

        def cp(model):
            return lambda img: segment(model, [img], diam)[0]
        models = {}
        for n in args.names:
            if n == "cyto2":
                models["cellpose2_cyto2_zeroshot"] = cp(load_model("cyto2"))
            else:
                info = json.load(open(ROOT / "models" / n / "test_metrics.json"))
                models[n] = cp(load_model(str(ROOT / info["model_path"])))

    for variant in VARIANTS:
        items = variant_crops(crops, variant)
        for name, predict in models.items():
            if variant in allres.get(name, {}) and not args.redo:
                continue                                # déjà évalué (reprise après interruption)
            t0 = time.time()
            gts, preds = [], []
            for c, _ in items:
                img, gt = load_image(c.image_path), load_mask(c.mask_path)
                img_s, _ = rescale_pair(img, None, c.scale)          # échelle harmonisée
                preds.append(resize_labels(predict(img_s), gt.shape))
                gts.append(gt)
            r = evaluate_dataset(gts, preds, threshs=(0.5,))
            per = []
            for (c, host), g, p in zip(items, gts, preds):
                m = match(g, p, 0.5)
                per.append({"host": host, "family": c.family, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                            "pixel_iou": pixel_iou(g, p), "matched_ious": m["matched_ious"]})
            allres.setdefault(name, {})[variant] = {
                "n_images": len(items), "f1": r[0.5]["f1_pooled"], "pixel_iou": r["pixel_iou_mean"],
                "mean_matched_iou": r[0.5]["mean_matched_iou"], "count_error": r["count_abs_error_mean"],
                "per_image": per}
            print(f"{name:<28} {variant:<16} n={len(items):>3}  F1={r[0.5]['f1_pooled']:.3f}  "
                  f"IoU px={r['pixel_iou_mean']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        (ROOT / "results").mkdir(exist_ok=True)
        json.dump(allres, open(path, "w"), indent=1)     # sauvegarde après chaque variante


# --------------------------------------------------------------------------- figure
def cluster_bootstrap(per_a, per_b=None, metric="f1", n_boot=2000, seed=0):
    """IC 95 % par bootstrap EN RÉÉCHANTILLONNANT LES CROPS D'ORIGINE (les variantes d'un même
    crop ne sont pas indépendantes). Avec per_b : IC de la différence a - b (appariée)."""
    hosts = sorted({p["host"] for p in per_a})
    rng = np.random.default_rng(seed)

    def value(per, chosen):
        sel = [p for h in chosen for p in per if p["host"] == h]
        if metric == "f1":
            tp, fp, fn = (sum(p[k] for p in sel) for k in ("tp", "fp", "fn"))
            return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        return np.nanmean([p["pixel_iou"] for p in sel])

    vals = []
    for _ in range(n_boot):
        chosen = [hosts[i] for i in rng.integers(0, len(hosts), len(hosts))]
        v = value(per_a, chosen)
        vals.append(v - value(per_b, chosen) if per_b is not None else v)
    full = value(per_a, hosts) - (value(per_b, hosts) if per_b is not None else 0)
    return full, np.nanpercentile(vals, [2.5, 97.5])


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_comparison import BLUE, DARK_GRAY, GRAY, ORANGE, TEXT, TEXT2, style

    res = json.load(open(ROOT / "results" / "robustness.json"))
    labels = {"original": "original test crops", "chain": "1-3 random transforms (as in training)",
              "add_adipocytes": "added adipocytes", "erase_membranes": "erased membranes",
              "color_switch": "colour change", "blur_crop": "blur", "rotate_flip": "rotation / flip",
              "gaussian_noise": "Gaussian noise (unseen)", "jpeg": "JPEG compression (unseen)",
              "strong_blur": "strong blur (unseen)", "strong_color": "strong colour shift (unseen)"}
    models = [("threshold_watershed", "Threshold + watershed", DARK_GRAY, True),
              ("cellpose2_cyto2_zeroshot", "Cellpose 2 cyto2, no training", GRAY, True),
              ("sd_he_noaug", "StarDist FT, without aug.", BLUE, False),
              ("sd_he_aug", "StarDist FT, with aug.", BLUE, True),
              ("cp2_noaug", "Cellpose 2 FT, without aug.", ORANGE, False),
              ("cp2_aug", "Cellpose 2 FT, with aug.", ORANGE, True)]
    models = [m for m in models if m[0] in res]
    variants = [v for v in VARIANTS if all(v in res[m[0]] for m in models)]
    y = np.arange(len(variants))[::-1].astype(float)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    # (a) F1 de chaque modèle sur chaque variante
    for k, (key, lab, col, filled) in enumerate(models):
        off = (k - (len(models) - 1) / 2) * 0.11
        ax[0].scatter([res[key][v]["f1"] for v in variants], y + off, s=34, label=lab,
                      facecolor=col if filled else "white", edgecolor=col, linewidth=1.5, zorder=3)
    ax[0].set_yticks(y, [labels[v] for v in variants], fontsize=8)
    ax[0].set_xlabel("F1 at IoU 0.5", fontsize=9, color=TEXT2)
    ax[0].set_title("(a) F1 on each perturbed copy of the test set", fontsize=10, color=TEXT, loc="left")
    ax[0].set_xlim(0, 1)
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    # (b) et (c) : effet de l'augmentation (avec - sans), IC 95 % par bootstrap sur les crops
    for k, metric, title in [(1, "f1", "(b) Effect of training augmentation on F1"),
                             (2, "pixel_iou", "(c) ... on pixel IoU")]:
        for j, (a, b, col, lab) in enumerate([("sd_he_aug", "sd_he_noaug", BLUE, "StarDist"),
                                               ("cp2_aug", "cp2_noaug", ORANGE, "Cellpose 2")]):
            if a not in res or b not in res:
                continue
            for i, v in enumerate(variants):
                d, ci = cluster_bootstrap(res[a][v]["per_image"], res[b][v]["per_image"], metric)
                yy = y[i] + (0.12 if j == 0 else -0.12)
                ax[k].plot(ci, [yy, yy], color=col, lw=1.5)
                ax[k].scatter([d], [yy], color=col, s=28, zorder=3, label=lab if i == 0 else None)
        ax[k].axvline(0, color="#999999", lw=1)
        ax[k].set_yticks(y, [""] * len(variants))
        ax[k].set_xlabel("with aug. - without aug. (95% interval)", fontsize=9, color=TEXT2)
        ax[k].set_title(title, fontsize=10, color=TEXT, loc="left")
        ax[k].legend(fontsize=7, frameon=False, loc="lower right")
    for a_ in ax:
        style(a_)
        a_.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        a_.grid(axis="y", visible=False)
        for b_ in (y[1] + 0.5, y[1 + len(SINGLE)] + 0.5):   # séparateurs entre groupes de variantes
            a_.axhline(b_ - 1, color="#cccccc", lw=0.8, ls=":")
    fig.tight_layout()
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "robustness.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "robustness.pdf", bbox_inches="tight")
    print("->", out / "robustness.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "evaluate", "plot"])
    ap.add_argument("--tool", choices=["baseline", "stardist", "cellpose"])
    ap.add_argument("--redo", action="store_true", help="réévalue aussi les variantes déjà dans results/robustness.json")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    {"generate": generate, "evaluate": evaluate, "plot": plot}[a.step](a)
