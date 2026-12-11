"""Fine-tune Cellpose 2 (cyto2 weights) on the adipocytes (environment `cellpose2`).

    python scripts/train_cellpose.py --name cp2_noaug
    python scripts/train_cellpose.py --name cp2_aug --augmented --lowmem

Cellpose visits every training image once per epoch. To see the same number of images (5880)
with and without augmentation, it trains 60 epochs on the 98 original crops and 10 epochs on
the 588 original + augmented images. SGD (momentum 0.9, learning rate 0.1 reached by a linear
warm-up over the first sixth of the epochs, weight decay 1e-4) on batches of 8 random 224x224
patches, with Cellpose's own random rotations and rescaling. Images are given in grey levels,
with the median adipocyte diameter. The last epoch is kept (Cellpose's default); the F1 of each
checkpoint on the 31 original validation crops is written to val_f1_history.csv.

--lowmem keeps the training images and flows in 16-bit floats (3x less memory; needed for the
augmented run with 7 GB of RAM; rounding error ~1e-3).

Output: models/<name>/ (models/<name>_epoch_<k> checkpoints, val_f1_history.csv, run.json).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import data_dir, list_unique_crops, load, load_generated, split_crops  # noqa: E402
from adipocytes.evaluate import metric, score_image  # noqa: E402
from adipocytes.models import (MODELS, cellpose_segmenter, checkpoints, import_cellpose, to_grey,  # noqa: E402
                               train_diameter)

IMAGES_SEEN = 5880                       # 60 epochs x 98 original crops


def use_low_memory():
    """Make Cellpose keep its normalised images and flow fields in float16 (converted back to
    float32 batch by batch before the network)."""
    from cellpose import dynamics, transforms
    labels_to_flows, reshape, rotate_and_resize = (dynamics.labels_to_flows, transforms.reshape_train_test,
                                                   transforms.random_rotate_and_resize)

    def flows16(labels, files=None, **kw):
        return [labels_to_flows([lab], **kw)[0].astype(np.float16) for lab in labels]

    def reshape16(train_data, train_labels, test_data, test_labels, channels, normalize):
        def chunks(data, labels):                # 50 images at a time, to avoid a float32 copy of all
            out_data, out_labels = [], []
            for i in range(0, len(data), 50):
                d, lab, *_ = reshape(data[i:i + 50], labels[i:i + 50], None, None, channels, normalize)
                out_data += [x.astype(np.float16) for x in d]
                out_labels += lab
            return out_data, out_labels
        train_data, train_labels = chunks(train_data, train_labels)
        test_data, test_labels = chunks(test_data, test_labels)
        return train_data, train_labels, test_data, test_labels, True

    def rotate_and_resize32(X, Y=None, **kw):
        return rotate_and_resize([x.astype(np.float32) for x in X],
                                 Y=None if Y is None else [y.astype(np.float32) for y in Y], **kw)

    dynamics.labels_to_flows, transforms.reshape_train_test = flows16, reshape16
    transforms.random_rotate_and_resize = rotate_and_resize32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--augmented", action="store_true")
    ap.add_argument("--lowmem", action="store_true")
    args = ap.parse_args()

    import torch
    torch.manual_seed(42)
    np.random.seed(42)
    logging.basicConfig(level=logging.INFO)      # Cellpose prints the loss of some epochs
    cellpose = import_cellpose()
    if args.lowmem:
        use_low_memory()

    crops = list_unique_crops()
    parts = split_crops(crops)
    train_crops, val_crops = parts["train"], parts["val"]
    if args.augmented:
        train_crops = train_crops + load_generated(data_dir() / "augmented" / "train", crops)
        val_crops = val_crops + load_generated(data_dir() / "augmented" / "val", crops)
    # grey uint8 images and uint16 masks: the colour images of ~800 crops would not fit in 7 GB
    X_trn, Y_trn, X_val, Y_val = [], [], [], []
    for crop_list, X, Y in ((train_crops, X_trn, Y_trn), (val_crops, X_val, Y_val)):
        for crop in crop_list:
            image, mask = load(crop)
            X.append(to_grey(image).round().astype(np.uint8))
            Y.append(mask.astype(np.uint16))

    n_epochs = round(IMAGES_SEEN / len(X_trn))
    warmup = max(1, n_epochs // 6)
    learning_rate = np.concatenate([np.linspace(0.1 / warmup, 0.1, warmup), np.full(n_epochs - warmup, 0.1)])
    print(f"{len(X_trn)} training and {len(X_val)} validation images, {n_epochs} epochs")

    model = cellpose.CellposeModel(gpu=False, model_type="cyto2")
    start = time.time()
    model.train(X_trn, Y_trn, test_data=X_val, test_labels=Y_val, channels=[0, 0], save_path=str(MODELS / args.name),
                save_every=max(2, n_epochs // 6), save_each=True, learning_rate=learning_rate, n_epochs=n_epochs,
                weight_decay=1e-4, momentum=0.9, SGD=True, batch_size=8, min_train_masks=1, model_name=args.name)
    minutes = (time.time() - start) / 60
    json.dump({"method": "cellpose", "augmented": args.augmented, "epochs": n_epochs,
               "train_minutes": round(minutes, 1)}, open(MODELS / args.name / "run.json", "w"))
    del X_trn, Y_trn, X_val, Y_val, model

    # convergence curve: F1 of every checkpoint on the original validation crops
    val = [load(c) for c in parts["val"]]
    diameter = train_diameter()
    with open(MODELS / args.name / "val_f1_history.csv", "w") as f:
        f.write("epoch,f1\n")
        for checkpoint in checkpoints(args.name):
            segment = cellpose_segmenter(cellpose.CellposeModel(gpu=False, pretrained_model=str(checkpoint)), diameter)
            f1 = metric([score_image(mask, segment(image), "", "") for image, mask in val], "f1")
            epoch = int(checkpoint.stem.rsplit("_", 1)[1]) + 1
            f.write(f"{epoch},{f1:.4f}\n")
            print(f"  epoch {epoch}: F1 on the original validation crops = {f1:.3f}", flush=True)


if __name__ == "__main__":
    main()
