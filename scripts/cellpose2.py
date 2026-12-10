"""Cellpose 2 (modèle cyto2) sur les adipocytes : zero-shot, puis fine-tuning sans / avec images
augmentées. Même split, même harmonisation d'échelle, mêmes métriques que StarDist.

À lancer dans l'environnement `cellpose2` (envs/environment-cellpose2.yml), depuis la racine :

    python scripts/cellpose2.py --mode zeroshot                          # cyto2 tel quel
    python scripts/cellpose2.py --mode finetune --name cp2_noaug          # 98 crops d'origine
    python scripts/cellpose2.py --mode finetune --augmented --name cp2_aug   # + 490 / 155 augmentées

Échelle : les crops ndpi sont réduits x0.25, donc tous les adipocytes font ~25 px. On donne
ce diamètre à Cellpose (mesuré sur les masques d'entraînement) : il redimensionne l'image pour
que les cellules fassent 30 px, et trouve des cellules jusqu'à ~3x plus petites ou plus grandes.

Même budget d'entraînement dans les deux cas : Cellpose 2 passe au moins une fois sur toutes
les images à chaque epoch, donc la version augmentée (588 images) fait 6x moins d'epochs
(10 contre 60) pour voir le même nombre d'images (5880).

Sorties : models/<name>/ (checkpoints, train_log.csv, val_f1_history.csv, test_metrics.json)
          results/cellpose2_zeroshot.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import scipy.stats  # noqa: E402
import cellpose.core  # noqa: E402
import cellpose.models  # noqa: E402

# Correctifs de compatibilité de Cellpose 2.3.2 avec les versions récentes :
# (1) MKL-DNN de PyTorch >= 2.x plante dans le réseau de Cellpose 2 sur CPU : on le désactive ;
# (2) scipy >= 1.11 a changé le format de scipy.stats.mode, utilisé quand on donne un
#     learning rate par epoch.
cellpose.core.check_mkl = lambda use_torch=True: False
cellpose.models.check_mkl = cellpose.core.check_mkl
cellpose.core.mode = lambda a: (np.atleast_1d(scipy.stats.mode(a, keepdims=False)[0]),)

from cellpose import models  # noqa: E402
from cellpose import dynamics, transforms  # noqa: E402


def use_low_memory():
    """Stocke en float16 (au lieu de float32) les images normalisées et les champs de flux que
    Cellpose 2 garde en mémoire pour toutes les images d'entraînement (~8 Mo -> ~3 Mo par image),
    et les reconvertit en float32 lot par lot avant le réseau. Valeurs entre -1 et 1 : erreur
    d'arrondi ~1e-3 ; numéros de cellules < 2048 : exacts en float16. Nécessaire pour ~600 images
    avec 7 Go de RAM."""
    orig_flows = dynamics.labels_to_flows
    orig_reshape = transforms.reshape_train_test
    orig_rrr = transforms.random_rotate_and_resize

    def labels_to_flows(labels, files=None, **kw):
        return [orig_flows([lab], **kw)[0].astype(np.float16) for lab in labels]

    def reshape_train_test(train_data, train_labels, test_data, test_labels, channels, normalize):
        def chunked(data, labels):
            out_d, out_l = [], []
            for i in range(0, len(data), 50):
                d, l, _, _, _ = orig_reshape(data[i:i + 50], labels[i:i + 50], None, None, channels, normalize)
                out_d += [x.astype(np.float16) for x in d]
                out_l += l
            return out_d, out_l
        train_data, train_labels = chunked(train_data, train_labels)
        run_test = test_data is not None and test_labels is not None
        if run_test:
            test_data, test_labels = chunked(test_data, test_labels)
        return train_data, train_labels, test_data, test_labels, run_test

    def random_rotate_and_resize(X, Y=None, **kw):
        X = [x.astype(np.float32) for x in X]
        Y = None if Y is None else [y.astype(np.float32) for y in Y]
        return orig_rrr(X, Y=Y, **kw)

    dynamics.labels_to_flows = labels_to_flows
    transforms.reshape_train_test = reshape_train_test
    transforms.random_rotate_and_resize = random_rotate_and_resize
from cellpose.utils import diameters  # noqa: E402

from adipocytes.data import (list_unique_crops, load_augmented, load_image,  # noqa: E402
                             load_mask, load_split, rescale_pair, resize_labels, split_by_slide)
from adipocytes.evaluate import evaluate_dataset, summary_line  # noqa: E402


def gray(img: np.ndarray) -> np.ndarray:
    """Cellpose travaille ici en niveaux de gris (channels=[0, 0]) : moyenne des 3 canaux."""
    return img.astype(np.float32).mean(axis=-1)


def segment(model, imgs, diameter, invert=False):
    """Images RGB à l'échelle harmonisée -> images d'instances."""
    out = model.eval([gray(x) for x in imgs], channels=[0, 0], diameter=diameter, invert=invert,
                     batch_size=8)[0]
    return [m.astype(np.int32) for m in out]


def predict_test(model, crops, diameter, invert=False):
    """Prédit à l'échelle harmonisée puis remet à la taille d'origine (comme pour StarDist)."""
    gts, preds = [], []
    for c in crops:
        img, gt = load_image(c.image_path), load_mask(c.mask_path)
        img_s, _ = rescale_pair(img, None, c.scale)
        preds.append(resize_labels(segment(model, [img_s], diameter, invert)[0], gt.shape))
        gts.append(gt)
    return gts, preds


def score_test(model, c_tst, diameter, invert):
    gts, preds = predict_test(model, c_tst, diameter, invert)
    keep = [i for i, c in enumerate(c_tst) if not c.missing_annotation]
    res = evaluate_dataset(gts, preds)
    res_clean = evaluate_dataset([gts[i] for i in keep], [preds[i] for i in keep])
    return res, res_clean, len(keep)


def load_model(pretrained):
    if pretrained in ("cyto", "cyto2", "nuclei"):
        return models.CellposeModel(gpu=False, model_type=pretrained)
    return models.CellposeModel(gpu=False, pretrained_model=pretrained)


class EpochLog(logging.Handler):
    """Récupère les lignes 'Epoch i, Time t, Loss l, Loss Test lt, LR lr' de Cellpose."""
    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        msg = record.getMessage()
        m = re.match(r"Epoch (\d+), Time\s+([\d.]+)s, Loss ([\d.]+)(?:, Loss Test ([\d.]+))?, LR ([\d.]+)", msg)
        if m:
            self.rows.append(m.groups())
            print("  " + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "finetune"], default="zeroshot")
    ap.add_argument("--augmented", action="store_true",
                    help="ajoute data/.../augmented/{train,val} au train et à la validation")
    ap.add_argument("--images-seen", type=int, default=5880,
                    help="nombre d'images vues pendant l'entraînement (60 epochs x 98 crops)")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--val-loss-on", choices=["all", "original"], default="all",
                    help="images de validation pour la perte suivie par Cellpose ('original' = les 31 "
                         "crops d'origine : économise ~1 Go ; Cellpose ne s'en sert pas pour choisir)")
    ap.add_argument("--checkpoints", type=int, default=6, help="nombre de checkpoints évalués")
    ap.add_argument("--lowmem", action="store_true", help="float16 en mémoire (voir use_low_memory)")
    ap.add_argument("--eval-only", action="store_true",
                    help="n'entraîne pas : évalue les checkpoints déjà enregistrés dans models/<name>/")
    ap.add_argument("--name", default=None)
    ap.add_argument("--pretrained", default="cyto2", help="'cyto2' ou chemin vers des poids Cellpose 2")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    crops = list_unique_crops()
    split = split_by_slide(crops, seed=args.seed)
    X_trn, Y_trn, _ = load_split(crops, split, "train", drop_missing_annotation=True)
    X_val, Y_val, c_val = load_split(crops, split, "val", drop_missing_annotation=True)
    _, _, c_tst = load_split(crops, split, "test")

    # diamètre des adipocytes à l'échelle harmonisée, mesuré sur les masques d'entraînement
    diam = float(np.median([diameters(y)[0] for y in Y_trn if y.max() > 0]))
    print(f"diamètre médian (échelle harmonisée) : {diam:.1f} px")

    if args.mode == "zeroshot":
        model = load_model(args.pretrained)
        # inversion des niveaux de gris : choisie sur la VALIDATION
        scores = {}
        for inv in (False, True):
            scores[inv] = evaluate_dataset(Y_val, segment(model, X_val, diam, inv),
                                           threshs=(0.5,))[0.5]["f1_pooled"]
            print(f"validation, invert={inv}: F1@0.5 = {scores[inv]:.3f}")
        invert = max(scores, key=scores.get)
        res, res_clean, n_clean = score_test(model, c_tst, diam, invert)
        print(summary_line("cellpose2_cyto2_zeroshot", res))
        print(summary_line("cellpose2_cyto2_zeroshot (sans non annotés)", res_clean))
        (ROOT / "results").mkdir(exist_ok=True)
        json.dump({"name": "cellpose2_cyto2_zeroshot", "invert": invert, "diameter": diam,
                   "val_f1": {str(k): v for k, v in scores.items()},
                   "n_test_crops": len(c_tst), "test": {str(k): v for k, v in res.items()},
                   "n_test_crops_clean": n_clean, "test_clean": {str(k): v for k, v in res_clean.items()}},
                  open(ROOT / "results" / "cellpose2_zeroshot.json", "w"), indent=2)
        return

    # ------------------------------------------------------------------ fine-tuning
    name = args.name or ("cp2_aug" if args.augmented else "cp2_noaug")
    out_dir = ROOT / "models" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        info = json.load(open(out_dir / "run_info.json"))
        ckpts = sorted((out_dir / "models").glob(f"{name}_epoch_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
        evaluate_checkpoints(name, out_dir, info["n_tr"], info["n_epochs"], X_val, Y_val, c_tst, diam, args,
                             info.get("train_min", float("nan")), str(ckpts[-1]), info.get("n_val"))
        return
    X_tr, Y_tr, X_va, Y_va = list(X_trn), list(Y_trn), list(X_val), list(Y_val)
    if args.augmented:
        Xa, Ya, _ = load_augmented(crops, "train")
        Xv, Yv, _ = load_augmented(crops, "val")
        X_tr, Y_tr = X_tr + Xa, Y_tr + Ya
        if args.val_loss_on == "all":
            X_va, Y_va = X_va + Xv, Y_va + Yv
    n_epochs = max(1, round(args.images_seen / len(X_tr)))
    warmup = max(1, n_epochs // 6)            # montée linéaire du learning rate (comme Cellpose)
    lr = np.concatenate([np.linspace(args.lr / warmup, args.lr, warmup), np.full(n_epochs - warmup, args.lr)])
    save_every = max(2, n_epochs // args.checkpoints)
    print(f"train {len(X_tr)} images | val {len(X_va)} | {n_epochs} epochs "
          f"= {n_epochs * len(X_tr)} images vues | test {len(c_tst)} crops d'origine")

    # niveaux de gris en uint8 et masques en uint16, puis on libère les images couleur : avec
    # ~600 images augmentées, la mémoire dépasse sinon 6 Go (Cellpose normalise lui-même en float)
    G_tr = [gray(x).round().astype(np.uint8) for x in X_tr]
    G_va = [gray(x).round().astype(np.uint8) for x in X_va]
    import gc
    Y_tr, Y_va = [y.astype(np.uint16) for y in Y_tr], [y.astype(np.uint16) for y in Y_va]
    del X_tr, X_va, X_trn, Y_trn         # X_val / Y_val (crops d'origine) restent pour les checkpoints
    if args.augmented:
        del Xa, Xv, Ya, Yv
    gc.collect()

    if args.lowmem:
        use_low_memory()
    model = load_model(args.pretrained)                       # on part des poids cyto2
    log = EpochLog()
    logging.getLogger("cellpose.core").addHandler(log)
    logging.getLogger("cellpose.core").setLevel(logging.INFO)
    t0 = time.time()
    n_tr = sum(int(y.max() > 0) for y in Y_tr)   # Cellpose retire les images sans cellule
    final_path = model.train(G_tr, Y_tr, test_data=G_va, test_labels=Y_va,
                             channels=[0, 0], save_path=str(out_dir), save_every=save_every,
                             save_each=True, learning_rate=lr, n_epochs=n_epochs,
                             weight_decay=1e-4, momentum=0.9, SGD=True, batch_size=8,
                             min_train_masks=1, model_name=name)
    train_min = (time.time() - t0) / 60
    json.dump({"n_tr": n_tr, "n_epochs": n_epochs, "train_min": round(train_min, 1), "n_val": len(G_va)},
              open(out_dir / "run_info.json", "w"))
    print(f"Entraînement : {train_min:.1f} min -> {final_path}")
    with open(out_dir / "train_log.csv", "w") as f:
        f.write("epoch,images_seen,time_s,loss,val_loss,lr\n")
        for ep, t, loss, val_loss, lr_ in log.rows:
            f.write(f"{ep},{(int(ep) + 1) * n_tr},{t},{loss},{val_loss or ''},{lr_}\n")

    n_val = len(G_va)
    del G_tr, G_va, Y_tr, Y_va, model      # libère la mémoire avant d'évaluer les checkpoints
    gc.collect()
    evaluate_checkpoints(name, out_dir, n_tr, n_epochs, X_val, Y_val, c_tst, diam, args, train_min, final_path,
                         n_val)


def evaluate_checkpoints(name, out_dir, n_tr, n_epochs, X_val, Y_val, c_tst, diam, args, train_min, final_path,
                         n_val=None):
    """F1 de chaque checkpoint sur la validation d'origine, puis scores du modèle final sur le test."""
    # courbe de convergence : F1 des checkpoints sur la validation D'ORIGINE (la même pour tous)
    ckpts = sorted((out_dir / "models").glob(f"*{name}*epoch_*"),
                   key=lambda p: int(p.name.rsplit("_", 1)[1]))
    with open(out_dir / "val_f1_history.csv", "w") as f:
        f.write("epoch,images_seen,f1,pixel_iou,mean_matched_iou\n")
        for ck in ckpts:                                     # the last one is the final model
            ep = int(ck.name.rsplit("_", 1)[1])
            m = models.CellposeModel(gpu=False, pretrained_model=str(ck))
            r = evaluate_dataset(Y_val, segment(m, X_val, diam), threshs=(0.5,))
            f.write(f"{ep + 1},{(ep + 1) * n_tr},{r[0.5]['f1_pooled']:.4f},"
                    f"{r['pixel_iou_mean']:.4f},{r[0.5]['mean_matched_iou']:.4f}\n")
            print(f"  [val d'origine] epoch {ep + 1}: F1@0.5 = {r[0.5]['f1_pooled']:.3f}", flush=True)

    # modèle final = dernier epoch (pratique standard de Cellpose, pas d'arrêt anticipé)
    model = models.CellposeModel(gpu=False, pretrained_model=str(final_path))
    res, res_clean, n_clean = score_test(model, c_tst, diam, invert=False)
    print(summary_line(name, res))
    print(summary_line(name + " (sans non annotés)", res_clean))
    json.dump({"name": name, "model": "cellpose2_cyto2_finetuned", "augmented": args.augmented,
               "val_loss_on": args.val_loss_on, "n_val_images": n_val, "lowmem": args.lowmem,
               "n_train_images": n_tr, "epochs": n_epochs, "images_seen": n_epochs * n_tr,
               "learning_rate": args.lr, "diameter": diam, "train_minutes": round(train_min, 1),
               "model_path": str(Path(final_path).resolve().relative_to(ROOT.resolve())),   # relatif au dépôt
               "n_test_crops": len(c_tst), "test": {str(k): v for k, v in res.items()},
               "n_test_crops_clean": n_clean, "test_clean": {str(k): v for k, v in res_clean.items()}},
              open(out_dir / "test_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
