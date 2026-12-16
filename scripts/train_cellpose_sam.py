"""Fine-tune cpsam_v2 with the Cellpose 2 split and nominal image budget."""

import argparse
import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from cellpose import train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adipocytes.data import data_dir, list_unique_crops, load, load_generated, split_crops
from adipocytes.evaluate import metric, score_image
from adipocytes.models import MODELS, SAM_BASE, checkpoints, load_sam, sam_segmenter, to_grey, train_diameter


def prepare(group):
    images, masks = [], []
    for crop in group:
        image, mask = load(crop)
        images.append(to_grey(image).round().astype(np.uint8))
        masks.append(mask.astype(np.uint16))
    return images, masks


def groups(augmented):
    crops = list_unique_crops()
    parts = split_crops(crops)
    original_val = parts["val"].copy()
    if augmented:
        for key in ("train", "val"):
            folder = data_dir() / "augmented" / key
            if not (folder / "manifest.csv").is_file():
                raise FileNotFoundError("Generate both manifests with scripts/augment.py in the stardist environment")
            extra = load_generated(folder, crops)
            hosts = {c.name for c in parts[key]}
            if not extra or any(c.host not in hosts for c in extra):
                raise ValueError(f"Empty or inconsistent {key} augmentation manifest")
            parts[key].extend(extra)
    return parts["train"], parts["val"], original_val


@contextmanager
def training_transforms(device):
    # Cellpose 4.2 builds the rotation matrix in float64, which Apple GPUs cannot use.
    # Rotate the image and its labels together on CPU, then train on the GPU.
    original = train.random_rotate_and_resize

    batches = 0

    def rotate_on_cpu(*args, device, **kwargs):
        nonlocal batches
        batches += 1
        if batches % 100 == 0:
            print(f"Processed {batches} training and validation batches", flush=True)
        images, labels, scales = original(*args, device=torch.device("cpu"), **kwargs)
        return images.to(device), labels.to(device), scales

    if device.type == "mps":
        train.random_rotate_and_resize = rotate_on_cpu
    try:
        yield
    finally:
        train.random_rotate_and_resize = original


def fit(model, folder, training, validation, epochs, batch_size):
    images, masks = prepare(training)
    val_images, val_masks = prepare(validation)
    # Cellpose calls its validation arguments test_data/test_labels. Never pass the test split.
    start = time.monotonic()
    final, losses, val_losses = train.train_seg(
        model.net, train_data=images, train_labels=masks, test_data=val_images,
        test_labels=val_masks, min_train_masks=1, rescale=True, batch_size=batch_size,
        n_epochs=epochs, learning_rate=1e-5, weight_decay=0.1, save_path=folder,
        save_each=True, save_every=max(2, epochs // 6),
        model_name=folder.name)
    minutes = (time.monotonic() - start) / 60
    with (folder / "history.csv").open("w") as out:
        out.write("epoch,loss,val_loss\n")
        for i, loss in enumerate(losses):
            # Cellpose 4.2.1.1 stores zeros between validation passes.
            val = val_losses[i] if i == 5 or i % 10 == 0 else ""
            out.write(f"{i + 1},{loss},{val}\n")
    return Path(final), minutes


def validate(folder, original, final, epochs, device=None):
    # Cellpose 4 saves intermediate checkpoints with zero-based indices and the last without a suffix.
    weights = [(int(p.name.rsplit("_", 1)[1]) + 1, p) for p in checkpoints(folder.name)]
    diameter = train_diameter()
    with (folder / "val_f1_history.csv").open("w") as out:
        print("epoch,f1", file=out)
        for epoch, path in weights + [(epochs, final)]:
            segment = sam_segmenter(load_sam(path, device=device), diameter)
            rows = []
            for crop in original:
                image, mask = load(crop)
                rows.append(score_image(mask, segment(image), crop.host, crop.family))
            del segment
            f1 = metric(rows, "f1")
            print(f"{epoch},{f1:.4f}", file=out, flush=True)
            print(f"Epoch {epoch}: original validation F1 = {f1:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument("--name", help="New run directory name, default cpsam_noaug or cpsam_aug")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mps", action="store_true", help="Train on an Apple GPU")
    parser.add_argument("--epochs", type=int, help="Override the 5880-image budget")
    parser.add_argument("--dry-run", action="store_true", help="Check split and settings without training")
    args = parser.parse_args()
    if args.mps and not torch.backends.mps.is_available():
        parser.error("No Apple GPU is available to this Python process")
    name = args.name or ("cpsam_aug" if args.augmented else "cpsam_noaug")
    if not name.startswith("cpsam_") or name == SAM_BASE or Path(name).name != name:
        parser.error("Choose a new cpsam_ run name other than cpsam_v2")
    training, validation, original = groups(args.augmented)
    epochs = round(5880 / len(training))
    if args.epochs is not None:
        epochs = args.epochs
    if epochs < 2 or args.batch_size < 1:
        parser.error("Use at least two epochs (the first has zero learning rate) and a positive batch size")
    print(f"{name}: {len(training)} training, {len(validation)} validation, {epochs} epochs", flush=True)
    if args.dry_run:
        return
    folder = MODELS / name
    folder.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps") if args.mps else None
    model = load_sam(device=device)
    with training_transforms(model.device):
        final, minutes = fit(model, folder, training, validation, epochs, args.batch_size)
    run = dict(method="cellpose_sam", pretrained=SAM_BASE, augmented=args.augmented,
               epochs=epochs, batch_size=args.batch_size, train_minutes=round(minutes, 1),
               train_images=len(training), validation_images=len(validation), device=str(model.device),
               train_files=[c.name for c in training])
    (folder / "run.json").write_text(json.dumps(run, indent=2))
    del model
    if args.mps:
        torch.mps.empty_cache()
    validate(folder, original, final, epochs, device)


if __name__ == "__main__":
    main()
