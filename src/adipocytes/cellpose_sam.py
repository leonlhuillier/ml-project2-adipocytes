import json
from pathlib import Path

import numpy as np

from .models import MODELS, to_grey

BASE = "cpsam_v2"


def load_model(weights=BASE):
    """Load a pretrained or fine-tuned Cellpose-SAM model.

    Returns:
        The loaded Cellpose model.
    """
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
    """Find the final Cellpose-SAM weights for a run.

    Returns:
        The pretrained model name or the path to the trained weights.
    """
    if name == BASE:
        return BASE

    folder = MODELS / name
    run = json.loads((folder / "run.json").read_text())

    if run["method"] != "cellpose_sam":
        raise ValueError(f"{name} is not a Cellpose-SAM run")

    return folder / "models" / name


def segmenter(model, diameter):
    """Create a segmentation function for a Cellpose-SAM model.

    Returns:
        A function that predicts an instance-labelled mask.
    """
    def segment(image):
        """Predict cell instances in one image.

        Returns:
            An integer array of instance labels.
        """
        labels, *_ = model.eval(
            to_grey(image),
            diameter=diameter,
            batch_size=8,
        )
        return labels.astype(np.int32)

    return segment
