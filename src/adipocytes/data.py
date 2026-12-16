import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from skimage.transform import rescale, resize

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "results" / "predictions"
SCALE = {"ndpi": 0.25, "numbered": 1.0}
MISSING_ANNOTATION = {("test", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r1.tif"),
                      ("train", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r5.tif")}


@dataclass
class Crop:
    name: str            # file name (a train and a test crop can have the same name)
    folder: str          # 'train' or 'test' (the lab's folder), or the folder of a generated image
    image_path: Path
    mask_path: Path
    slide: str           # slide name (duplicate names of one slide are merged)
    family: str          # 'ndpi' or 'numbered'
    host: str            # original crop it comes from (itself for an original crop)
    missing_annotation: bool = False

    @property
    def scale(self) -> float:
        """Get the harmonisation scale for this crop.

        Returns:
            The scale factor for the crop image source.
        """
        return SCALE[self.family]


def data_dir() -> Path:
    """data/ground_truth_round_2 (or 'data 2/ground_truth_round_2') in the repository.

    Returns:
        The path to the dataset directory.
    """
    for folder in ("data", "data 2"):
        if (ROOT / folder / "ground_truth_round_2").is_dir():
            return ROOT / folder / "ground_truth_round_2"
    raise FileNotFoundError("Put the lab's data in data/ground_truth_round_2/")


def slide_of(filename: str) -> str:
    """'608.tif_r2.tif' -> '608.tif' (everything before the last '_rN').

    Returns:
        The slide name extracted from the crop filename.
    """
    return filename.rsplit("_r", 1)[0]


def list_unique_crops() -> list[Crop]:
    """All crops of train/ and test/, each kept once (files with identical pixels are duplicates).
    
    Duplicates also tell which slide names belong to the same slide (e.g. '350.tif' and a UUID):
    names that share a crop are merged, and the readable (non-UUID) name is kept.

    Returns:
        A sorted list of unique crops.
    """
    root = data_dir()
    duplicates = {}                                  # pixel hash -> [(folder, file name)]
    for folder in ("train", "test"):
        for path in sorted((root / folder / "images").glob("*.tif")):
            pixels = tifffile.imread(path)
            key = hashlib.md5(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()
            duplicates.setdefault(key, []).append((folder, path.name))

    # union-find: slide names that share a crop belong to the same slide
    parent = {}

    def root_of(slide):
        """Find the representative name for a group of duplicate slides.

        Returns:
            The representative slide name.
        """
        while parent.setdefault(slide, slide) != slide:
            slide = parent[slide]
        return slide

    for files in duplicates.values():
        first = root_of(slide_of(files[0][1]))
        for _, name in files[1:]:
            parent[root_of(slide_of(name))] = first
    names_of = {}                                    # root -> all names of that slide
    for slide in parent:
        names_of.setdefault(root_of(slide), []).append(slide)

    is_uuid = lambda s: len(s) == 36                 # noqa: E731

    crops = []
    for files in duplicates.values():
        folder, name = sorted(files, key=lambda f: (is_uuid(slide_of(f[1])), f[1]))[0]
        names = sorted(names_of[root_of(slide_of(name))], key=lambda s: (is_uuid(s), s))
        crops.append(Crop(name=name, folder=folder,
                          image_path=root / folder / "images" / name,
                          mask_path=root / folder / "masks" / name,
                          slide=names[0],
                          family="ndpi" if any(".ndpi" in s for s in names) else "numbered",
                          host=name,
                          missing_annotation=any(f in MISSING_ANNOTATION for f in files)))
    crops.sort(key=lambda c: (c.slide, c.folder, c.name))
    return crops


def split_crops(crops: list[Crop], seed: int = 42) -> dict[str, list[Crop]]:
    """Test = the lab's test folder; the lab's train folder is split at random into
    75% training and 25% validation crops. Crops with a missing annotation are left out.

    Returns:
        A dictionary containing train, validation and test crop lists.
    """
    lab_train = sorted((c for c in crops if c.folder == "train"), key=lambda c: str(c.image_path))
    np.random.default_rng(seed).shuffle(lab_train)
    n_val = round(0.25 * len(lab_train))
    part = {c.image_path: "val" for c in lab_train[:n_val]} | {c.image_path: "train" for c in lab_train[n_val:]}
    return {p: [c for c in crops if part.get(c.image_path, "test") == p and not c.missing_annotation]
            for p in ("train", "val", "test")}


def load(crop: Crop, harmonise: bool = True):
    """(RGB uint8 image, int32 instance mask); harmonise=True shrinks ndpi crops x0.25.

    Returns:
        The image array and instance mask array.
    """
    image, mask = tifffile.imread(crop.image_path), tifffile.imread(crop.mask_path).astype(np.int32)
    if harmonise:
        image, mask = harmonise_image(image, crop), harmonise_mask(mask, crop)
    return image, mask


def harmonise_image(image: np.ndarray, crop: Crop) -> np.ndarray:
    """Resize an image to the common scale for its source.

    Returns:
        The original or rescaled image array.
    """
    if crop.scale == 1.0:
        return image
    return rescale(image, crop.scale, channel_axis=-1, anti_aliasing=True, preserve_range=True).round().astype(np.uint8)


def harmonise_mask(mask: np.ndarray, crop: Crop) -> np.ndarray:
    """Nearest neighbour, so that no new object numbers appear.

    Returns:
        The original or rescaled instance mask.
    """
    if crop.scale == 1.0:
        return mask
    return rescale(mask, crop.scale, order=0, anti_aliasing=False, preserve_range=True).astype(np.int32)


def to_shape(labels: np.ndarray, shape) -> np.ndarray:
    """Resize a predicted instance image back to the crop's original size (nearest neighbour).

    Returns:
        An instance mask at the requested shape.
    """
    if labels.shape == tuple(shape):
        return labels
    return resize(labels, shape, order=0, anti_aliasing=False, preserve_range=True).astype(np.int32)


def load_generated(folder: Path, crops: list[Crop]) -> list[Crop]:
    """Images generated from original crops (augmented training/validation images, perturbed test
    copies), listed in folder/manifest.csv. Each keeps the image type, hence the scale, of its host.

    Returns:
        A list of generated Crop objects.
    """
    hosts = {(c.folder, c.name): c for c in crops}
    with open(folder / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    generated = []
    for r in rows:
        host = hosts[(r["host_folder"], r["host_name"])]
        generated.append(Crop(name=r["generated_image"], folder=folder.name,
                              image_path=folder / "images" / r["generated_image"],
                              mask_path=folder / "masks" / r["generated_image"],
                              slide=host.slide, family=host.family, host=host.name))
    return generated


def cell_diameter(masks: list[np.ndarray]) -> float:
    """Median adipocyte diameter in pixels: per image, the median of sqrt(area) / (sqrt(pi) / 2)
    (diameter of a disc of the same area), then the median over images (as cellpose.utils.diameters).

    Returns:
        The median equivalent cell diameter in pixels.
    """
    per_image = []
    for m in masks:
        if m.max() > 0:
            areas = np.unique(m, return_counts=True)[1][1:]
            per_image.append(np.median(areas ** 0.5) / (np.pi ** 0.5 / 2))
    return float(np.median(per_image))


def evaluation_sets(crops: list[Crop]) -> dict[str, list[Crop]]:
    """{set name: crops}: the test crops, then each perturbed copy of them (robustness test,
    made by scripts/augment.py --robustness).

    Returns:
        A dictionary of evaluation set names and their crop lists.
    """
    sets = {"test": split_crops(crops)["test"]}
    for folder in sorted((data_dir() / "augmented" / "robustness").glob("*")):
        sets[f"robustness/{folder.name}"] = load_generated(folder, crops)
    return sets
