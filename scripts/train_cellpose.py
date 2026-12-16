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
    float32 batch by batch before the network).

    Returns:
        None; replaces selected Cellpose functions in memory.
    """
    from cellpose import dynamics, transforms
    labels_to_flows, reshape, rotate_and_resize = (dynamics.labels_to_flows, transforms.reshape_train_test,
                                                   transforms.random_rotate_and_resize)

    def flows16(labels, files=None, **kw):
        """Calculate flow fields and convert them to float16.

        Returns:
            A list of float16 flow arrays.
        """
        return [labels_to_flows([lab], **kw)[0].astype(np.float16) for lab in labels]

    def reshape16(train_data, train_labels, test_data, test_labels, channels, normalize):
        """Prepare training and validation data in float16 chunks.

        Returns:
            Prepared data and labels, followed by a success flag.
        """
        def chunks(data, labels):                # 50 images at a time, to avoid a float32 copy of all
            """Prepare data and labels in smaller batches.

            Returns:
                A pair of prepared data and label lists.
            """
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
        """Convert inputs to float32 before augmentation.

        Returns:
            The output of Cellpose rotation and resizing.
        """
        return rotate_and_resize([x.astype(np.float32) for x in X],
                                 Y=None if Y is None else [y.astype(np.float32) for y in Y], **kw)

    dynamics.labels_to_flows, transforms.reshape_train_test = flows16, reshape16
    transforms.random_rotate_and_resize = rotate_and_resize32


def record_losses(model, folder, train_size, val_size):
    """Cellpose 2 returns the sum of the losses for each batch.

    Returns:
        None; wraps the model training and validation steps.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rows = []

    def track(step, size, validation):
        """Wrap a training or validation step to record losses.

        Returns:
            The wrapped step function.
        """
        count, total = 0, 0.0

        def measured(images, labels):
            """Run a step and record its accumulated loss.

            Returns:
                The loss returned by the original step.
            """
            nonlocal count, total
            loss = step(images, labels)
            count += len(images)
            total += loss
            if count == size:
                if validation:
                    rows[-1][2] = total / count
                else:
                    rows.append([len(rows) + 1, total / count, ""])
                with (folder / "history.csv").open("w") as out:
                    print("epoch,loss,val_loss", file=out)

                    for row in rows:
                        print(*row, sep=",", file=out)

                count, total = 0, 0.0
            return loss

        return measured

    model._train_step = track(model._train_step, train_size, False)
    model._test_eval = track(model._test_eval, val_size, True)


def main():
    """Train and validate a Cellpose 2 model.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--augmented", action="store_true")
    ap.add_argument("--lowmem", action="store_true")
    ap.add_argument("--epochs", type=int, help="Fix the epoch count and log losses on original validation crops")
    args = ap.parse_args()
    if args.epochs is not None and args.epochs < 2:
        ap.error("Use at least two epochs")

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
        if args.epochs is None:
            val_crops = val_crops + load_generated(data_dir() / "augmented" / "val", crops)
    # grey uint8 images and uint16 masks: the colour images of ~800 crops would not fit in 7 GB
    X_trn, Y_trn, X_val, Y_val = [], [], [], []

    for crop_list, X, Y in ((train_crops, X_trn, Y_trn), (val_crops, X_val, Y_val)):

        for crop in crop_list:
            image, mask = load(crop)
            X.append(to_grey(image).round().astype(np.uint8))
            Y.append(mask.astype(np.uint16))

    n_epochs = args.epochs or round(IMAGES_SEEN / len(X_trn))
    warmup = max(1, n_epochs // 6)
    learning_rate = np.concatenate([np.linspace(0.1 / warmup, 0.1, warmup), np.full(n_epochs - warmup, 0.1)])
    print(f"{len(X_trn)} training and {len(X_val)} validation images, {n_epochs} epochs")

    model = cellpose.CellposeModel(gpu=False, model_type="cyto2")
    if args.epochs:
        # Cellpose skips empty training masks but keeps all validation images.
        record_losses(model, MODELS / args.name, sum(mask.any() for mask in Y_trn), len(Y_val))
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
