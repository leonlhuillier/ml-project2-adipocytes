"""Cellpose 4 adapter. Keep imports separate from the Cellpose 2 environment."""

import json
from pathlib import Path

import numpy as np

from .models import MODELS, to_grey

BASE = "cpsam_v2"


def load_model(weights=BASE):
    import torch
    from cellpose.models import CellposeModel

    if weights != BASE:
        weights = str(Path(weights).resolve(strict=True))

    return CellposeModel(
        pretrained_model=weights,
        gpu=torch.cuda.is_available(),
        use_bfloat16=False,
    )


def final_weights(name):
    if name == BASE:
        return BASE

    folder = MODELS / name
    run = json.loads((folder / "run.json").read_text())

    if run["method"] != "cellpose_sam":
        raise ValueError(f"{name} is not a Cellpose-SAM run")

    return folder / "models" / name


def segmenter(model, diameter):
    def segment(image):
        labels, *_ = model.eval(
            to_grey(image),
            diameter=diameter,
            batch_size=8,
        )
        return labels.astype(np.int32)

    return segment
