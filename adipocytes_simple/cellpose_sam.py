"""Cellpose-SAM (Cellpose 4, model 'cpsam_v2') on the adipocytes, with no training (zero-shot).
Same split, same scale harmonisation and same metrics as StarDist and the baselines.

Cellpose-SAM is a "foundation model": a large vision transformer (the encoder of Meta's
Segment Anything Model, ViT-L, ~300M parameters) re-trained by the Cellpose team on many kinds
of cells. Like Cellpose 3, it predicts for every pixel a cell probability and "flows" (the
direction towards the centre of its cell); following the flows groups pixels into cells.

Run in the `cellposesam` environment, from this folder:
    python cellpose_sam.py --max-crops 3     # quick test: 3 val + 3 test crops
    python cellpose_sam.py                   # full run -> results/cellpose_sam.json

Choice made on the VALIDATION set: invert the image or not. Cellpose was trained mostly on
bright cells on a dark background; here adipocytes are white on pink tissue, so both
versions are tried.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from data import list_crops, load_image, load_mask, load_split, rescale_pair, resize_labels, split_crops
from metrics import evaluate, summary_line

ROOT = Path(__file__).resolve().parent


def segment(model, img, invert=False, batch_size=8):
    """RGB uint8 image (H, W, 3) at the harmonised scale -> instance image (H, W)."""
    if invert:
        img = 255 - img
    masks = model.eval(img, channel_axis=-1, batch_size=batch_size)[0]
    return masks.astype(np.int32)


def predict(model, crops, invert, batch_size):
    """Segment each crop at the harmonised scale, compare at the original size."""
    gts, preds = [], []
    for k, c in enumerate(crops):
        t0 = time.time()
        img, gt = load_image(c["image"]), load_mask(c["mask"])
        small, _ = rescale_pair(img, None, c["scale"])
        preds.append(resize_labels(segment(model, small, invert, batch_size), gt.shape))
        gts.append(gt)
        print(f"  {k + 1}/{len(crops)} {c['name'][:40]:<40} {preds[-1].max():>4} objects "
              f"(truth {gt.max():>4})  {time.time() - t0:.0f} s", flush=True)
    return gts, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cpsam_v2", help="'cpsam_v2', 'cpsam' or a path to weights")
    ap.add_argument("--max-crops", type=int, default=None, help="for a quick test")
    ap.add_argument("--batch-size", type=int, default=8, help="lower it if the GPU runs out of memory")
    args = ap.parse_args()

    import torch
    from cellpose import models
    gpu = torch.cuda.is_available()
    print("GPU available:", gpu, "| CPU threads used by torch:", torch.get_num_threads())
    # bfloat16 (Cellpose's default) is fast on GPUs but emulated, i.e. very slow, on most
    # laptop CPUs: use normal 32-bit floats when there is no GPU.
    model = models.CellposeModel(gpu=gpu, pretrained_model=args.model, use_bfloat16=gpu)

    crops = list_crops()
    split = split_crops(crops)
    _, _, val = load_split(crops, split, "val", drop_missing=True)
    _, _, tst = load_split(crops, split, "test")
    val, tst = val[: args.max_crops], tst[: args.max_crops]

    # choose 'invert' on the VALIDATION set, never on the test set
    val_f1 = {}
    for invert in [False, True]:
        print(f"validation, invert={invert}")
        g, p = predict(model, val, invert, args.batch_size)
        val_f1[invert] = evaluate(g, p, threshs=(0.5,))[0.5]["f1_pooled"]
        print(f"  -> val F1@0.5 = {val_f1[invert]:.3f}")
    invert = max(val_f1, key=val_f1.get)

    print(f"test, invert={invert}")
    gts, preds = predict(model, tst, invert, args.batch_size)
    keep = [i for i, c in enumerate(tst) if not c["missing"]]
    res = evaluate(gts, preds)
    res_clean = evaluate([gts[i] for i in keep], [preds[i] for i in keep])
    name = "cellpose_sam" if args.max_crops is None else "cellpose_sam_quicktest"
    print(summary_line(name, res))
    print(summary_line(name + " (no unannotated)", res_clean))

    (ROOT / "results").mkdir(exist_ok=True)
    out = {name: {"model": args.model, "invert": invert, "val_f1": {str(k): v for k, v in val_f1.items()},
                  "test": {str(k): v for k, v in res.items()},
                  "test_clean": {str(k): v for k, v in res_clean.items()}}}
    json.dump(out, open(ROOT / "results" / f"{name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
