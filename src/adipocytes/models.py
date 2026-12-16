import json
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np

from .baselines import threshold_watershed
from .data import ROOT, cell_diameter, harmonise_image, list_unique_crops, load, split_crops, to_shape

MODELS = ROOT / "models"
SAM_BASE = "cpsam_v2"
STARDIST_BASE = "2D_versatile_he"


def require_cellpose(major, environment):
    """Check that the installed Cellpose major version is correct.

    Returns:
        None; raises an error if the version differs.
    """
    if version("cellpose").split(".")[0] != str(major):
        raise RuntimeError(f"Activate the {environment} environment for Cellpose {major}")


def import_cellpose():
    """Cellpose 2.3.2 with two fixes for recent libraries: PyTorch's MKL-DNN crashes on its
    network on CPU, and scipy >= 1.11 changed the output of scipy.stats.mode.

    Returns:
        The Cellpose models module.
    """
    require_cellpose(2, "cellpose2")
    import cellpose.core
    import cellpose.models
    import scipy.stats
    cellpose.core.check_mkl = cellpose.models.check_mkl = lambda use_torch=True: False
    cellpose.core.mode = lambda a: (np.atleast_1d(scipy.stats.mode(a, keepdims=False)[0]),)
    return cellpose.models


def checkpoints(name):
    """Weights saved during a Cellpose training run, by epoch; the last one is the final model.

    Returns:
        A list of checkpoint paths ordered by epoch.
    """
    return sorted((MODELS / name / "models").glob("*_epoch_*"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def train_diameter():
    """Median adipocyte diameter of the training crops at the harmonised scale (~24 px),
    given to Cellpose so that it resizes the images to its own cell size.

    Returns:
        The median training-cell diameter in pixels.
    """
    return cell_diameter([load(c)[1] for c in split_crops(list_unique_crops())["train"]])


def to_grey(image):
    """Cellpose is used on grey levels (channels=[0, 0]): mean of the three colours.

    Returns:
        A grayscale float array.
    """
    return image.astype(np.float32).mean(axis=-1)


def cellpose_segmenter(model, diameter):
    """Create a prediction function for a Cellpose 2 model.

    Returns:
        A function that predicts an instance-labelled mask.
    """
    return lambda image: model.eval([to_grey(image)], channels=[0, 0], diameter=diameter,
                                    batch_size=8)[0][0].astype(np.int32)


def load_sam(weights=SAM_BASE, device=None):
    """Load a pretrained or fine-tuned Cellpose-SAM model.

    Returns:
        The loaded Cellpose model.
    """
    require_cellpose(4, "cellpose-sam")
    import torch
    from cellpose.models import CellposeModel

    # Cellpose silently falls back to the default if a custom path is missing.
    if weights != SAM_BASE:
        weights = str(Path(weights).resolve(strict=True))
    return CellposeModel(pretrained_model=weights, gpu=torch.cuda.is_available(),
                         device=device, use_bfloat16=False)


def sam_segmenter(model, diameter):
    """Create a prediction function for a Cellpose-SAM model.

    Returns:
        A function that predicts an instance-labelled mask.
    """
    def segment(image):
        """Predict cell instances in an image with Cellpose-SAM.

        Returns:
            An integer array of instance labels.
        """
        labels, *_ = model.eval(to_grey(image), diameter=diameter, batch_size=8)
        return labels.astype(np.int32)
    return segment


def stardist_segmenter(model):
    """Create a prediction function for a StarDist model.

    Returns:
        A function that predicts an instance-labelled mask.
    """
    from csbdeep.utils import normalize
    return lambda image: model.predict_instances(normalize(image, 1, 99.8, axis=(0, 1, 2)),
                                                 show_tile_progress=False, verbose=False)[0]


def segmenter(method):
    """Function harmonised RGB image -> instance labels.

    Returns:
        A function that segments an image using the selected method.
    """
    if method == "threshold":
        return threshold_watershed
    if method == STARDIST_BASE:
        from stardist.models import StarDist2D
        return stardist_segmenter(StarDist2D.from_pretrained(STARDIST_BASE))
    if method == SAM_BASE:
        return sam_segmenter(load_sam(), train_diameter())
    if method.startswith("cpsam_"):
        folder = MODELS / method
        if json.loads((folder / "run.json").read_text())["method"] != "cellpose_sam":
            raise ValueError(f"{method} is not a Cellpose-SAM run")
        return sam_segmenter(load_sam(folder / "models" / method), train_diameter())
    if method == "cyto2":
        return cellpose_segmenter(import_cellpose().CellposeModel(gpu=False, model_type="cyto2"), train_diameter())
    if (MODELS / method / "weights_best.h5").exists():
        from stardist.models import StarDist2D
        return stardist_segmenter(StarDist2D(None, name=method, basedir=str(MODELS)))  # + its thresholds.json
    model = import_cellpose().CellposeModel(gpu=False, pretrained_model=str(checkpoints(method)[-1]))
    return cellpose_segmenter(model, train_diameter())


def predict(segment, crops):
    """Labels of each crop at its original size, and the mean time per crop in seconds.

    Returns:
        A list of predicted masks and the average time per crop in seconds.
    """
    start, out = time.time(), []
    for crop in crops:
        image, mask = load(crop, harmonise=False)
        out.append(to_shape(segment(harmonise_image(image, crop)), mask.shape))
    return out, (time.time() - start) / len(crops)
