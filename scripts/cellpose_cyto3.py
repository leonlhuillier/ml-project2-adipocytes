"""Cellpose 3 (modèle cyto3) sur les adipocytes : évaluation brute puis fine-tuning.

À lancer dans l'environnement `cellpose3` (PAS `stardist`), depuis la racine du dépôt :

    conda activate cellpose3
    python scripts/cellpose_cyto3.py --mode eval                 # cyto3 tel quel
    python scripts/cellpose_cyto3.py --mode finetune --epochs 100 # fine-tuning puis évaluation

Les poids de cyto3 sont téléchargés depuis cellpose.org au premier lancement (dans
C:\\Users\\<vous>\\.cellpose\\models). Même split par lame et mêmes métriques que StarDist.
Résultats : results/cellpose_<mode>.json ; modèle fine-tuné : models/cellpose/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from adipocytes.data import (list_unique_crops, load_image, load_mask, load_split,  # noqa: E402
                             rescale_pair, resize_labels, split_by_slide)
from adipocytes.evaluate import evaluate_dataset, summary_line  # noqa: E402


def gray(img: np.ndarray) -> np.ndarray:
    """Cellpose travaille ici en niveaux de gris : moyenne des 3 canaux."""
    return img.astype(np.float32).mean(axis=-1)


def predict(model, crops, diameter, invert):
    gts, preds = [], []
    for c in crops:
        img, gt = load_image(c.image_path), load_mask(c.mask_path)
        img_s, _ = rescale_pair(img, None, c.scale)
        masks = model.eval(gray(img_s), diameter=diameter, channels=[0, 0], invert=invert)[0]
        preds.append(resize_labels(masks.astype(np.int32), gt.shape))
        gts.append(gt)
    return gts, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "finetune"], default="eval")
    ap.add_argument("--weights", default="cyto3",
                    help="'cyto3', 'scratch' (poids aléatoires) ou chemin vers un fichier de poids")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--diameter", type=float, default=24.0,
                    help="diamètre moyen des adipocytes à l'échelle harmonisée (px)")
    ap.add_argument("--max-crops", type=int, default=None, help="pour un test rapide")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from cellpose import models, train

    gpu = torch.cuda.is_available()
    if args.weights == "cyto3":
        model = models.CellposeModel(gpu=gpu, model_type="cyto3")
    elif args.weights == "scratch":
        model = models.CellposeModel(gpu=gpu, pretrained_model=False, model_type=None)
    else:
        model = models.CellposeModel(gpu=gpu, pretrained_model=args.weights)

    crops = list_unique_crops()
    split = split_by_slide(crops, seed=args.seed)
    val = [c for c in crops if split[c.slide] == "val"][: args.max_crops]
    test = [c for c in crops if split[c.slide] == "test"][: args.max_crops]

    diameter = args.diameter
    if args.mode == "finetune":
        X, Y, _ = load_split(crops, split, "train")
        Xv, Yv, _ = load_split(crops, split, "val")
        if args.max_crops:
            X, Y, Xv, Yv = X[: args.max_crops], Y[: args.max_crops], Xv[: args.max_crops], Yv[: args.max_crops]
        save_dir = ROOT / "models" / "cellpose"
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path, train_losses, test_losses = train.train_seg(
            model.net, train_data=[gray(x) for x in X], train_labels=Y,
            test_data=[gray(x) for x in Xv], test_labels=Yv, channels=[0, 0],
            n_epochs=args.epochs, save_path=str(save_dir), min_train_masks=1,
            model_name=f"cellpose_{args.weights if args.weights in ('cyto3', 'scratch') else 'custom'}_adipo")
        model = models.CellposeModel(gpu=gpu, pretrained_model=str(model_path))
        diameter = float(model.diam_labels) or args.diameter
        print(f"Modèle fine-tuné : {model_path} | diamètre appris {diameter:.1f} px")
        np.save(save_dir / "losses.npy", np.array([train_losses, test_losses]))

    # inversion des niveaux de gris : choisie sur la VALIDATION
    scores = {}
    for inv in (False, True):
        g, p = predict(model, val, diameter, inv)
        scores[inv] = evaluate_dataset(g, p, threshs=(0.5,))[0.5]["f1_pooled"]
        print(f"validation, invert={inv}: F1@0.5 = {scores[inv]:.3f}")
    invert = max(scores, key=scores.get)

    gts, preds = predict(model, test, diameter, invert)
    res = evaluate_dataset(gts, preds)
    name = f"cellpose_{args.weights if args.weights in ('cyto3', 'scratch') else 'custom'}_{args.mode}"
    print(summary_line(name, res))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"name": name, "invert": invert, "diameter": diameter, "n_test_crops": len(test),
               "test": {str(k): v for k, v in res.items()}},
              open(ROOT / "results" / f"{name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
