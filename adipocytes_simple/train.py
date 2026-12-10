"""Train StarDist (a U-Net CNN) on the adipocytes, choose its thresholds on validation,
score it on the test set. Can also re-score an already trained model.

    python train.py --init he --epochs 150          # fine-tune the pre-trained H&E model
    python train.py --init scratch --epochs 150     # same network, random weights
    python train.py --init he --aug basic           # only flips/rotations + colour
    python train.py --evaluate stardist_he_e150     # re-score a model in models/

Outputs in models/<name>/: weights_best.h5, thresholds.json, history.csv, test_metrics.json
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from csbdeep.utils import normalize
from stardist import fill_label_holes
from stardist.models import StarDist2D

from augment import cut_donors, make_augmenter
from data import list_crops, load_image, load_mask, load_split, rescale_pair, resize_labels, split_crops
from metrics import evaluate, summary_line

ROOT = Path(__file__).resolve().parent


def norm(img):
    return normalize(img, 1, 99.8, axis=(0, 1, 2))       # percentile normalisation, 3 channels


def predict_test(model, crops, use_scale=True):
    """Predict at the harmonised scale, then resize to the original size to compare with
    the original masks (like the lab does)."""
    gts, preds = [], []
    for c in crops:
        img, gt = load_image(c["image"]), load_mask(c["mask"])
        small, _ = rescale_pair(img, None, c["scale"] if use_scale else 1.0)
        labels, _ = model.predict_instances(norm(small), show_tile_progress=False, verbose=False)
        preds.append(resize_labels(labels, gt.shape))
        gts.append(gt)
    return gts, preds


def score_and_save(model, name, c_tst, use_scale, extra):
    gts, preds = predict_test(model, c_tst, use_scale)
    keep = [i for i, c in enumerate(c_tst) if not c["missing"]]
    res = evaluate(gts, preds)
    res_clean = evaluate([gts[i] for i in keep], [preds[i] for i in keep])
    print(summary_line(name, res))
    print(summary_line(name + " (no unannotated)", res_clean))
    path = Path(model.logdir) / "test_metrics.json"
    out = json.load(open(path)) if path.exists() else {}      # keep training info if re-scoring
    out.update({"name": name, **extra, "thresholds": model.thresholds._asdict(),
                "n_test_crops": len(c_tst), "test": {str(k): v for k, v in res.items()},
                "n_test_crops_clean": len(keep),
                "test_clean": {str(k): v for k, v in res_clean.items()}})
    json.dump(out, open(path, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["he", "scratch"], default="he")
    ap.add_argument("--aug", choices=["basic", "full"], default="full",
                    help="basic = flips/rotations + colour; full = + copy-paste and membranes")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=100, help="iterations per epoch")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (he) or 3e-4 (scratch)")
    ap.add_argument("--no-rescale", action="store_true", help="do not shrink the ndpi slides")
    ap.add_argument("--name", default=None)
    ap.add_argument("--evaluate", metavar="NAME", default=None, help="only re-score models/NAME")
    args = ap.parse_args()

    crops = list_crops()
    split = split_crops(crops)
    _, _, c_tst = load_split(crops, split, "test")

    # ------------------------------------------------------------------ only evaluate
    if args.evaluate:
        model = StarDist2D(None, name=args.evaluate, basedir=str(ROOT / "models"))
        cfg_file = Path(model.logdir) / "adipo_config.json"
        use_scale = json.load(open(cfg_file)).get("rescale", True) if cfg_file.exists() else True
        if not (Path(model.logdir) / "thresholds.json").exists():
            X_val, Y_val, _ = load_split(crops, split, "val", use_scale, drop_missing=True)
            model.optimize_thresholds([norm(x) for x in X_val], [fill_label_holes(y) for y in Y_val])
        score_and_save(model, args.evaluate, c_tst, use_scale, {})
        return

    # ------------------------------------------------------------------ train
    np.random.seed(42)
    use_scale = not args.no_rescale
    name = args.name or f"stardist_{args.init}_{args.aug}_e{args.epochs}" + ("" if use_scale else "_noscale")
    X_trn, Y_trn, _ = load_split(crops, split, "train", use_scale, drop_missing=True)
    X_val, Y_val, _ = load_split(crops, split, "val", use_scale, drop_missing=True)
    print(f"train {len(X_trn)} crops | val {len(X_val)} | test {len(c_tst)}")
    X_trn, Y_trn = [norm(x) for x in X_trn], [fill_label_holes(y) for y in Y_trn]
    X_val, Y_val = [norm(x) for x in X_val], [fill_label_holes(y) for y in Y_val]

    # same architecture in both cases: the one of the pre-trained H&E model
    pretrained = StarDist2D.from_pretrained("2D_versatile_he")
    cfg = pretrained.config
    cfg.train_patch_size = (args.patch, args.patch)
    cfg.train_batch_size = args.batch
    cfg.train_epochs = args.epochs
    cfg.train_steps_per_epoch = args.steps
    cfg.train_learning_rate = args.lr or (1e-4 if args.init == "he" else 3e-4)   # Adam
    cfg.train_reduce_lr = {"factor": 0.5, "patience": 10, "min_delta": 0}
    cfg.train_tensorboard = False
    model = StarDist2D(cfg, name=name, basedir=str(ROOT / "models"))
    if args.init == "he":
        model.keras_model.set_weights(pretrained.keras_model.get_weights())   # transfer learning
    json.dump({"rescale": use_scale, "init": args.init, "aug": args.aug},
              open(Path(model.logdir) / "adipo_config.json", "w"))

    donors = cut_donors(X_trn, Y_trn) if args.aug == "full" else None
    from tensorflow.keras.callbacks import CSVLogger
    model.prepare_for_training()
    model.callbacks.append(CSVLogger(str(Path(model.logdir) / "history.csv")))
    t0 = time.time()
    # StarDist keeps the weights of the best validation epoch (= early stopping)
    model.train(X_trn, Y_trn, validation_data=(X_val, Y_val), augmenter=make_augmenter(donors),
                epochs=args.epochs, steps_per_epoch=args.steps)
    minutes = (time.time() - t0) / 60
    print(f"training: {minutes:.1f} min")

    # probability and overlap thresholds chosen on the VALIDATION set, never on the test
    model.optimize_thresholds(X_val, Y_val)
    score_and_save(model, name, c_tst, use_scale,
                   {"init": args.init, "aug": args.aug, "rescale": use_scale,
                    "epochs": args.epochs, "train_minutes": round(minutes, 1)})


if __name__ == "__main__":
    main()
