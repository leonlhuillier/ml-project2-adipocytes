"""Fine-tune StarDist on the adipocytes (environment `stardist`).

    python scripts/train_stardist.py --name sd_he_noaug
    python scripts/train_stardist.py --name sd_he_aug --augmented
    python scripts/train_stardist.py --name sd_he_aug_last --last-epoch-of sd_he_aug

Starts from the public '2D_versatile_he' model (H&E nuclei) and trains for 60 epochs of 100
steps on batches of 8 random 128x128 patches (Adam, learning rate 1e-4, halved after 10 epochs
without improvement of the validation loss). --augmented adds the augmented images
(scripts/augment.py) to the training AND validation sets. The weights with the lowest validation
loss are kept, then the probability and NMS thresholds that maximise the validation F1.
Every 10 epochs, the F1 on the 31 original validation crops is written to val_f1_history.csv.

--last-epoch-of RUN does not train: it keeps the last-epoch weights of RUN and chooses the
thresholds on the original validation crops only (model selection without augmented images).

Output: models/<name>/ (weights, thresholds.json, history.csv, val_f1_history.csv, run.json).
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import data_dir, list_unique_crops, load, load_generated, split_crops  # noqa: E402
from adipocytes.evaluate import metric, score_image  # noqa: E402
from adipocytes.models import MODELS  # noqa: E402

EPOCHS, STEPS = 60, 100


def prepare(crops):
    """Normalised images and masks with filled holes, at the harmonised scale."""
    from csbdeep.utils import normalize
    from stardist import fill_label_holes
    pairs = [load(c) for c in crops]
    return ([normalize(image, 1, 99.8, axis=(0, 1, 2)) for image, _ in pairs],
            [fill_label_holes(mask) for _, mask in pairs])


def validation_f1(model, X, Y, path, every=10):
    """Keras callback: F1 at IoU 0.5 on the original validation crops every `every` epochs,
    with fixed thresholds (0.5 / 0.4), for the convergence curves."""
    from tensorflow.keras.callbacks import Callback

    class ValidationF1(Callback):
        def on_epoch_end(self, epoch, logs=None):
            if (epoch + 1) % every:
                return
            preds = [model.predict_instances(x, prob_thresh=0.5, nms_thresh=0.4, show_tile_progress=False,
                                             verbose=False)[0] for x in X]
            f1 = metric([score_image(y, p, "", "") for y, p in zip(Y, preds)], "f1")
            with open(path, "a") as f:
                f.write(f"{epoch + 1},{f1:.4f}\n")
            print(f"  epoch {epoch + 1}: F1 on the original validation crops = {f1:.3f}", flush=True)

    return ValidationF1()


def train(name, augmented, train_copy=None):
    from stardist.models import StarDist2D
    from tensorflow.keras.callbacks import CSVLogger

    np.random.seed(42)                   # StarDist draws its training patches with np.random
    crops = list_unique_crops()
    parts = split_crops(crops)
    X_val_original, Y_val_original = prepare(parts["val"])
    train_crops, val_crops = parts["train"], parts["val"]
    if augmented:
        train_crops = train_crops + load_generated(data_dir() / "augmented" / "train", crops)
        val_crops = val_crops + load_generated(data_dir() / "augmented" / "val", crops)
    if train_copy:
        train_crops = train_crops + load_generated(train_copy, train_crops)
    X_trn, Y_trn = prepare(train_crops)
    X_val, Y_val = prepare(val_crops)
    print(f"{len(X_trn)} training and {len(X_val)} validation images")

    pretrained = StarDist2D.from_pretrained("2D_versatile_he")
    config = pretrained.config
    config.train_patch_size, config.train_batch_size = (128, 128), 8
    config.train_epochs, config.train_steps_per_epoch = EPOCHS, STEPS
    config.train_learning_rate = 1e-4
    config.train_reduce_lr = {"factor": 0.5, "patience": 10, "min_delta": 0}
    config.train_tensorboard = False
    model = StarDist2D(config, name=name, basedir=str(MODELS))
    model.keras_model.set_weights(pretrained.keras_model.get_weights())
    model.prepare_for_training()
    (MODELS / name / "val_f1_history.csv").write_text("epoch,f1\n")
    model.callbacks += [CSVLogger(str(MODELS / name / "history.csv")),
                        validation_f1(model, X_val_original, Y_val_original, MODELS / name / "val_f1_history.csv")]

    start = time.time()
    model.train(X_trn, Y_trn, validation_data=(X_val, Y_val), epochs=EPOCHS, steps_per_epoch=STEPS)
    minutes = (time.time() - start) / 60
    del X_trn, Y_trn                     # frees memory (augmented images) before the threshold search
    model.optimize_thresholds(X_val, Y_val)
    variant = train_copy.name if train_copy else None
    json.dump({"method": "stardist", "augmented": augmented or variant not in (None, "control"),
               "training_copy": variant, "epochs": EPOCHS, "train_minutes": round(minutes, 1)},
              open(MODELS / name / "run.json", "w"))


def keep_last_epoch(name, run):
    from stardist.models import StarDist2D
    (MODELS / name).mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "run.json", "history.csv", "val_f1_history.csv"):
        shutil.copy(MODELS / run / f, MODELS / name / f)
    shutil.copy(MODELS / run / "weights_last.h5", MODELS / name / "weights_best.h5")
    model = StarDist2D(None, name=name, basedir=str(MODELS))
    model.optimize_thresholds(*prepare(split_crops(list_unique_crops())["val"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--augmented", action="store_true")
    group.add_argument("--train-copy", type=Path, help="One extra copy per training crop, original validation only")
    ap.add_argument("--last-epoch-of", metavar="RUN")
    args = ap.parse_args()
    if args.last_epoch_of:
        keep_last_epoch(args.name, args.last_epoch_of)
    else:
        train(args.name, args.augmented, args.train_copy)
