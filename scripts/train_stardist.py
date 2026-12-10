"""Entraîne StarDist sur les adipocytes, avec un split par lame.

Exemples (depuis la racine du dépôt, environnement `stardist` activé) :

    # fine-tuning : on part des poids du modèle H&E pré-entraîné (transfer learning)
    python scripts/train_stardist.py --init he --epochs 60 --steps 100

    # même architecture, mais poids aléatoires (pour mesurer l'apport du pré-entraînement)
    python scripts/train_stardist.py --init scratch --epochs 60 --steps 100

    # comparaison avec / sans images augmentées (scripts/generate_augmentations.py) :
    python scripts/train_stardist.py --init he --epochs 60 --onthefly none --name sd_he_noaug
    python scripts/train_stardist.py --init he --epochs 60 --onthefly none --augmented --name sd_he_aug
    (--augmented ajoute les images augmentées au train ET à la validation ; le test reste
    les 15 crops d'origine. --onthefly none coupe les rotations/symétries faites à la volée.)

Sorties dans models/<nom>/ : poids (weights_best.h5), seuils optimisés sur la validation
(thresholds.json), historique (history.csv) et scores sur le test (test_metrics.json).
Sur Google Colab, choisir un runtime GPU : l'entraînement est ~10-30x plus rapide.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from csbdeep.utils import normalize  # noqa: E402
from stardist import fill_label_holes  # noqa: E402
from stardist.models import StarDist2D  # noqa: E402

from adipocytes.data import (list_unique_crops, load_augmented, load_image,  # noqa: E402
                             load_mask, load_split, rescale_pair, resize_labels, split_by_slide)
from adipocytes.evaluate import evaluate_dataset, summary_line  # noqa: E402

AXIS_NORM = (0, 1, 2)   # normalisation conjointe des 3 canaux (recommandé pour H&E)


def prepare(X, Y):
    X = [normalize(x, 1, 99.8, axis=AXIS_NORM) for x in X]
    Y = [fill_label_holes(y) for y in Y]
    return X, Y


def augmenter(x, y):
    """Augmentation de données : rotations de 90°, symétries, variation d'intensité.
    Ce sont des transformations qui ne changent pas la "réponse" (les adipocytes restent
    des adipocytes) : on agrandit artificiellement le jeu d'entraînement."""
    k = np.random.randint(4)
    x, y = np.rot90(x, k, axes=(0, 1)), np.rot90(y, k, axes=(0, 1))
    if np.random.rand() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.1, 0.1)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def uses_rescale(model) -> bool:
    """Le modèle a-t-il été entraîné sur des images à l'échelle harmonisée ?
    (enregistré dans adipo_config.json ; vrai par défaut)"""
    cfg = Path(model.logdir) / "adipo_config.json"
    return json.load(open(cfg)).get("rescale", True) if cfg.exists() else True


def predict_at_original_scale(model, crops, rescale=None):
    """Prédit à l'échelle harmonisée puis remet les labels à la taille d'origine,
    pour comparer à la vérité terrain d'origine (comme le labo)."""
    rescale = uses_rescale(model) if rescale is None else rescale
    gts, preds = [], []
    for c in crops:
        img, gt = load_image(c.image_path), load_mask(c.mask_path)
        img_s, _ = rescale_pair(img, None, c.scale if rescale else 1.0)
        lab, _ = model.predict_instances(normalize(img_s, 1, 99.8, axis=AXIS_NORM),
                                         show_tile_progress=False, verbose=False)
        preds.append(resize_labels(lab, gt.shape))
        gts.append(gt)
    return gts, preds


def val_f1_callback(model, X_val, Y_val, every, path):
    """Toutes les `every` epochs : F1@0.5, IoU pixel et IoU des paires appariées sur les crops
    de validation D'ORIGINE (les mêmes pour tous les modèles), seuils fixes (0.5 / 0.4).
    Sert aux courbes de convergence ; la sélection du modèle reste la perte de validation."""
    from tensorflow.keras.callbacks import Callback

    class ValF1(Callback):
        def on_epoch_end(self, epoch, logs=None):
            if (epoch + 1) % every and epoch + 1 != model.config.train_epochs:
                return
            preds = [model.predict_instances(x, prob_thresh=0.5, nms_thresh=0.4,
                                             show_tile_progress=False, verbose=False)[0] for x in X_val]
            r = evaluate_dataset(Y_val, preds, threshs=(0.5,))
            new = not Path(path).exists()
            with open(path, "a") as f:
                if new:
                    f.write("epoch,f1,pixel_iou,mean_matched_iou\n")
                f.write(f"{epoch + 1},{r[0.5]['f1_pooled']:.4f},{r['pixel_iou_mean']:.4f},"
                        f"{r[0.5]['mean_matched_iou']:.4f}\n")
            print(f"  [val d'origine] epoch {epoch + 1}: F1@0.5 = {r[0.5]['f1_pooled']:.3f}", flush=True)

    return ValF1()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["he", "scratch"], default="he")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=100, help="itérations par epoch")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None,
                    help="learning rate (défaut : 1e-4 en fine-tuning, 3e-4 from scratch)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    ap.add_argument("--basedir", default=str(ROOT / "models"))
    ap.add_argument("--augmented", action="store_true",
                    help="ajoute data/.../augmented/{train,val} au train et à la validation")
    ap.add_argument("--onthefly", choices=["basic", "none"], default="basic",
                    help="augmentation à la volée : rotations/symétries/intensité, ou rien")
    ap.add_argument("--f1-every", type=int, default=10, help="F1 sur la validation d'origine toutes les N epochs (0 = jamais)")
    ap.add_argument("--no-rescale", action="store_true",
                    help="ne pas réduire les lames ndpi (pour mesurer l'effet de l'échelle)")
    args = ap.parse_args()

    np.random.seed(args.seed)
    rescale = not args.no_rescale
    name = args.name or f"stardist_{args.init}_e{args.epochs}" + ("" if rescale else "_noscale")
    crops = list_unique_crops()
    split = split_by_slide(crops, seed=args.seed)
    # les crops non annotés (masque vide alors qu'il y a des adipocytes) sont exclus
    X_trn, Y_trn, c_trn = load_split(crops, split, "train", rescale=rescale,
                                     drop_missing_annotation=True)
    X_val, Y_val, c_val = load_split(crops, split, "val", rescale=rescale,
                                     drop_missing_annotation=True)
    _, _, c_tst = load_split(crops, split, "test")
    X_val_orig, Y_val_orig = prepare(list(X_val), list(Y_val))   # pour les courbes de F1
    if args.augmented:
        Xa, Ya, _ = load_augmented(crops, "train", rescale=rescale)
        Xv, Yv, _ = load_augmented(crops, "val", rescale=rescale)
        print(f"+ images augmentées : {len(Xa)} train, {len(Xv)} val")
        X_trn, Y_trn, X_val, Y_val = X_trn + Xa, Y_trn + Ya, X_val + Xv, Y_val + Yv
    print(f"train {len(X_trn)} images | val {len(X_val)} | test {len(c_tst)} crops d'origine")
    X_trn, Y_trn = prepare(X_trn, Y_trn)
    X_val, Y_val = prepare(X_val, Y_val)

    # même architecture dans les deux cas : celle du modèle H&E pré-entraîné
    pre = StarDist2D.from_pretrained("2D_versatile_he")
    cfg = pre.config
    cfg.train_patch_size = (args.patch, args.patch)
    cfg.train_batch_size = args.batch
    cfg.train_epochs = args.epochs
    cfg.train_steps_per_epoch = args.steps
    cfg.train_learning_rate = args.lr or (1e-4 if args.init == "he" else 3e-4)
    cfg.train_reduce_lr = {"factor": 0.5, "patience": 10, "min_delta": 0}
    cfg.train_tensorboard = False   # évite d'avoir à installer TensorBoard
    model = StarDist2D(cfg, name=name, basedir=args.basedir)
    if args.init == "he":
        model.keras_model.set_weights(pre.keras_model.get_weights())
        print("Poids initiaux : modèle H&E pré-entraîné (noyaux)")
    else:
        print("Poids initiaux : aléatoires")

    with open(Path(model.logdir) / "adipo_config.json", "w") as f:
        json.dump({"rescale": rescale, "init": args.init, "seed": args.seed,
                   "augmented": args.augmented, "onthefly": args.onthefly}, f)

    from tensorflow.keras.callbacks import CSVLogger
    model.prepare_for_training()
    model.callbacks.append(CSVLogger(str(Path(model.logdir) / "history.csv")))
    if args.f1_every:
        model.callbacks.append(val_f1_callback(model, X_val_orig, Y_val_orig, args.f1_every,
                                               Path(model.logdir) / "val_f1_history.csv"))

    t0 = time.time()
    model.train(X_trn, Y_trn, validation_data=(X_val, Y_val),
                augmenter=augmenter if args.onthefly == "basic" else None,
                epochs=args.epochs, steps_per_epoch=args.steps)
    train_min = (time.time() - t0) / 60
    print(f"Entraînement : {train_min:.1f} min")

    # seuils (prob_thresh, nms_thresh) choisis sur la VALIDATION, jamais sur le test
    del X_trn, Y_trn                     # libère la mémoire (images augmentées) avant la recherche
    import gc
    gc.collect()
    model.optimize_thresholds(X_val, Y_val)

    gts, preds = predict_at_original_scale(model, c_tst)
    res = evaluate_dataset(gts, preds)
    print(summary_line(name, res))
    keep = [i for i, c in enumerate(c_tst) if not c.missing_annotation]
    res_clean = evaluate_dataset([gts[i] for i in keep], [preds[i] for i in keep])
    print(summary_line(name + " (sans crops non annotés)", res_clean))
    out = {"name": name, "init": args.init, "rescale": rescale, "epochs": args.epochs, "steps": args.steps,
           "augmented": args.augmented, "onthefly": args.onthefly, "n_train_images": len(X_trn),
           "train_minutes": round(train_min, 1), "thresholds": model.thresholds._asdict(),
           "n_test_crops": len(c_tst),
           "test": {str(k): v for k, v in res.items()},
           "n_test_crops_clean": len(keep),
           "test_clean": {str(k): v for k, v in res_clean.items()}}
    with open(Path(model.logdir) / "test_metrics.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
