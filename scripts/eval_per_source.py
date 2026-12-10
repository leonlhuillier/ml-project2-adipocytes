"""Scores sur le test par type d'image (ndpi / lames numérotées) et temps de prédiction par crop,
pour les modèles finaux. Calcule aussi le point de départ des courbes de convergence
(modèle avant entraînement, sur la validation d'origine).

    # environnement stardist
    python scripts/eval_per_source.py --tool stardist sd_he_noaug sd_he_aug
    # environnement cellpose2
    python scripts/eval_per_source.py --tool cellpose cyto2 cp2_noaug cp2_aug

Sorties : results/per_source.json (complété à chaque appel).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adipocytes.data import list_unique_crops, load_split, split_by_slide  # noqa: E402
from adipocytes.evaluate import evaluate_dataset  # noqa: E402


def per_source(gts, preds, crops, seconds):
    keep = [i for i, c in enumerate(crops) if not c.missing_annotation]
    out = {"seconds_per_crop": seconds / len(crops)}
    # comptes par crop (TP, FP, FN à IoU 0.5, IoU pixel, IoU des paires) : pour les intervalles
    # de confiance par bootstrap sur les crops de test (plot_comparison.py)
    from adipocytes.evaluate import match, pixel_iou
    out["per_crop"] = []
    for i in keep:
        m = match(gts[i], preds[i], 0.5)
        out["per_crop"].append({"name": crops[i].name, "family": crops[i].family, "tp": m["tp"], "fp": m["fp"],
                                "fn": m["fn"], "pixel_iou": pixel_iou(gts[i], preds[i]),
                                "matched_ious": m["matched_ious"]})
    for fam, label in [(("ndpi",), "ndpi"), (("numbered", "uuid"), "numbered")]:
        idx = [i for i in keep if crops[i].family in fam]
        r = evaluate_dataset([gts[i] for i in idx], [preds[i] for i in idx], threshs=(0.5,))
        out[label] = {"n_crops": len(idx), "f1": r[0.5]["f1_pooled"], "pixel_iou": r["pixel_iou_mean"],
                      "mean_matched_iou": r[0.5]["mean_matched_iou"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=["stardist", "cellpose"], required=True)
    ap.add_argument("names", nargs="+", help="dossiers de models/ (ou 'cyto2' pour Cellpose sans entraînement)")
    args = ap.parse_args()

    crops = list_unique_crops(verbose=False)
    split = split_by_slide(crops)
    _, _, c_tst = load_split(crops, split, "test")
    X_val, Y_val, _ = load_split(crops, split, "val", drop_missing_annotation=True)
    path = ROOT / "results" / "per_source.json"
    allres = json.load(open(path)) if path.exists() else {}

    if args.tool == "stardist":
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D
        from train_stardist import predict_at_original_scale
        # point de départ : modèle H&E pré-entraîné (noyaux), mêmes seuils fixes que les courbes
        pre = StarDist2D.from_pretrained("2D_versatile_he")
        preds = [pre.predict_instances(normalize(x, 1, 99.8, axis=(0, 1, 2)), prob_thresh=0.5, nms_thresh=0.4,
                                       show_tile_progress=False, verbose=False)[0] for x in X_val]
        allres["stardist_start_val_f1"] = evaluate_dataset(Y_val, preds, threshs=(0.5,))[0.5]["f1_pooled"]
        for name in args.names:
            model = StarDist2D(None, name=name, basedir=str(ROOT / "models"))
            t0 = time.time()
            gts, preds = predict_at_original_scale(model, c_tst)
            allres[name] = per_source(gts, preds, c_tst, time.time() - t0)
            print(name, allres[name])
    else:
        import numpy as np
        from cellpose2 import load_model, predict_test
        from cellpose.utils import diameters
        Y_trn = load_split(crops, split, "train", drop_missing_annotation=True)[1]
        diam = float(np.median([diameters(y)[0] for y in Y_trn if y.max() > 0]))
        for name in args.names:
            if name == "cyto2":
                model, key = load_model("cyto2"), "cellpose2_cyto2_zeroshot"
            else:
                info = json.load(open(ROOT / "models" / name / "test_metrics.json"))
                model, key = load_model(str(ROOT / info["model_path"])), name
            t0 = time.time()
            gts, preds = predict_test(model, c_tst, diam, invert=False)
            allres[key] = per_source(gts, preds, c_tst, time.time() - t0)
            print(key, allres[key])
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(allres, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
