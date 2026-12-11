"""Run a segmentation method on the crops.

A method is 'threshold' (no learning), 'cyto2' (Cellpose 2 without training) or the name of a
trained model folder in models/: StarDist if it holds weights_best.h5, Cellpose 2 otherwise.
Every method works on images at the harmonised scale (adipocytes ~24 px); predict() resizes its
output back to the crop's original size. StarDist needs the `stardist` environment and Cellpose
the `cellpose2` environment: each library is imported only when its method is used.
"""

import time

import numpy as np

from .baselines import threshold_watershed
from .data import ROOT, cell_diameter, harmonise_image, list_unique_crops, load, split_crops, to_shape

MODELS = ROOT / "models"


def import_cellpose():
    """Cellpose 2.3.2 with two fixes for recent libraries: PyTorch's MKL-DNN crashes on its
    network on CPU, and scipy >= 1.11 changed the output of scipy.stats.mode."""
    import cellpose.core
    import cellpose.models
    import scipy.stats
    cellpose.core.check_mkl = cellpose.models.check_mkl = lambda use_torch=True: False
    cellpose.core.mode = lambda a: (np.atleast_1d(scipy.stats.mode(a, keepdims=False)[0]),)
    return cellpose.models


def checkpoints(name):
    """Weights saved during a Cellpose training run, by epoch; the last one is the final model."""
    return sorted((MODELS / name / "models").glob("*_epoch_*"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def train_diameter():
    """Median adipocyte diameter of the training crops at the harmonised scale (~24 px),
    given to Cellpose so that it resizes the images to its own cell size."""
    return cell_diameter([load(c)[1] for c in split_crops(list_unique_crops())["train"]])


def to_grey(image):
    """Cellpose is used on grey levels (channels=[0, 0]): mean of the three colours."""
    return image.astype(np.float32).mean(axis=-1)


def cellpose_segmenter(model, diameter):
    return lambda image: model.eval([to_grey(image)], channels=[0, 0], diameter=diameter,
                                    batch_size=8)[0][0].astype(np.int32)


def stardist_segmenter(model):
    from csbdeep.utils import normalize
    return lambda image: model.predict_instances(normalize(image, 1, 99.8, axis=(0, 1, 2)),
                                                 show_tile_progress=False, verbose=False)[0]


def segmenter(method):
    """Function harmonised RGB image -> instance labels."""
    if method == "threshold":
        return threshold_watershed
    if method == "cyto2":
        return cellpose_segmenter(import_cellpose().CellposeModel(gpu=False, model_type="cyto2"), train_diameter())
    if (MODELS / method / "weights_best.h5").exists():
        from stardist.models import StarDist2D
        return stardist_segmenter(StarDist2D(None, name=method, basedir=str(MODELS)))  # + its thresholds.json
    model = import_cellpose().CellposeModel(gpu=False, pretrained_model=str(checkpoints(method)[-1]))
    return cellpose_segmenter(model, train_diameter())


def predict(segment, crops):
    """Labels of each crop at its original size, and the mean time per crop in seconds."""
    start, out = time.time(), []
    for crop in crops:
        image, mask = load(crop, harmonise=False)
        out.append(to_shape(segment(harmonise_image(image, crop)), mask.shape))
    return out, (time.time() - start) / len(crops)
