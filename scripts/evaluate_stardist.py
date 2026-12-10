"""Évalue un modèle StarDist déjà entraîné (dossier models/<nom>/) sur le split par lame.

    python scripts/evaluate_stardist.py stardist_he_e150
    python scripts/evaluate_stardist.py stardist_he_e150 --reoptimize   # recalcule les seuils

1. charge les poids weights_best.h5 ;
2. si les seuils n'ont pas été optimisés (ou avec --reoptimize), les choisit sur la VALIDATION ;
3. prédit sur le TEST à l'échelle harmonisée, remet à la taille d'origine, calcule les scores ;
4. écrit models/<nom>/test_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stardist.models import StarDist2D  # noqa: E402

from adipocytes.data import list_unique_crops, load_augmented, load_split, split_by_slide  # noqa: E402
from adipocytes.evaluate import evaluate_dataset, summary_line  # noqa: E402
from train_stardist import predict_at_original_scale, prepare, uses_rescale  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--basedir", default=str(ROOT / "models"))
    ap.add_argument("--reoptimize", action="store_true")
    ap.add_argument("--augmented", action="store_true",
                    help="seuils choisis sur la validation + ses images augmentées (comme à l'entraînement)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    model = StarDist2D(None, name=args.name, basedir=args.basedir)
    crops = list_unique_crops()
    split = split_by_slide(crops, seed=args.seed)
    if args.reoptimize or not (Path(model.logdir) / "thresholds.json").exists():
        X_val, Y_val, _ = load_split(crops, split, "val", rescale=uses_rescale(model),
                                     drop_missing_annotation=True)
        if args.augmented:
            Xv, Yv, _ = load_augmented(crops, "val", rescale=uses_rescale(model))
            X_val, Y_val = X_val + Xv, Y_val + Yv
        X_val, Y_val = prepare(X_val, Y_val)
        model.optimize_thresholds(X_val, Y_val)
    _, _, c_tst = load_split(crops, split, "test")
    gts, preds = predict_at_original_scale(model, c_tst)
    res = evaluate_dataset(gts, preds)
    print(summary_line(args.name, res))
    keep = [i for i, c in enumerate(c_tst) if not c.missing_annotation]
    res_clean = evaluate_dataset([gts[i] for i in keep], [preds[i] for i in keep])
    print(summary_line(args.name + " (sans crops non annotés)", res_clean))
    out_path = Path(model.logdir) / "test_metrics.json"
    old = json.load(open(out_path)) if out_path.exists() else {}
    old.update({"name": args.name, "thresholds": model.thresholds._asdict(),
                "n_test_crops": len(c_tst), "test": {str(k): v for k, v in res.items()},
                "n_test_crops_clean": len(keep),
                "test_clean": {str(k): v for k, v in res_clean.items()}})
    json.dump(old, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
