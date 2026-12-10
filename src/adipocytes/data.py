"""Chargement des données du labo, suppression des doublons et split par lame.

Ce qu'il faut savoir sur `ground_truth_round_2` (vérifié le 11 nov. 2026) :

* `train/images` + `train/masks` : 263 fichiers, mais seulement **130 crops différents**.
  Presque chaque crop existe deux fois, sous un nom UUID (`010cdb72-..._r1.tif`) et sous
  son nom d'origine (`350.tif_r1.tif`). Les deux masques contiennent les mêmes objets,
  seuls les numéros d'objet changent.
* `test/images` + `test/masks` : 29 fichiers, **15 crops différents**.
* `test/labels` : ce ne sont PAS des vérités terrain, ce sont les **prédictions** du modèle
  StarDist du labo (le nombre d'objets correspond à `n_pred` du CSV de `QC-Results`).
* Les masques sont des **images d'instances** uint16 : 0 = fond, 1, 2, 3... = un adipocyte
  chacun. Ils paraissent noirs dans une visionneuse classique car les valeurs (0 à ~300)
  sont minuscules par rapport au maximum affichable d'un uint16 (65535).
* Deux sources d'images à des échelles différentes :
    - lames numérotées (`NNN.tif`) : adipocytes de ~24 px de diamètre ;
    - lames `H18....ndpi` : adipocytes de ~93 px, environ 4x plus grands.
  On ramène les lames ndpi à l'échelle des autres avec un facteur 0.25 (voir `SCALE`).
* Toutes les lames du dossier test apparaissent aussi dans le dossier train (avec d'autres
  crops) : il faut donc refaire un split **par lame** pour avoir un test honnête.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

DATASET_NAME = "ground_truth_round_2"

# Facteur de redimensionnement par source d'images, pour que tous les adipocytes aient
# environ la même taille en pixels (~24 px de diamètre). Mesuré sur les masques :
# diamètre médian 93 px (ndpi) contre 24 px (lames numérotées), soit un rapport ~4.
SCALE = {"ndpi": 0.25, "numbered": 1.0, "uuid": 1.0}

# Crops dont le masque est VIDE alors que l'image contient clairement de nombreux adipocytes
# (vérifié visuellement le 11 nov. 2026 sur les 19 crops à masque vide) : il s'agit d'une
# annotation manquante, pas d'une absence d'adipocytes. Les 17 autres crops vides sont de
# vrais exemples négatifs (os, verre, tissu hématopoïétique) et sont gardés.
# Format : (dossier d'origine, nom de fichier).
MISSING_ANNOTATION = {
    ("test", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r1.tif"),
    ("train", "H1812563-1A-HE - 2018-11-09 14.04.32.ndpi_r5.tif"),
}


@dataclass
class Crop:
    """Un crop unique (les doublons sont regroupés dans `aliases`)."""

    name: str                 # nom de fichier retenu
    folder: str               # 'train' ou 'test' (dossier d'origine du labo)
    image_path: Path
    mask_path: Path
    slide: str                # identifiant de lame unifié (tous les alias réunis)
    family: str               # 'ndpi', 'numbered' ou 'uuid'
    aliases: list[str] = field(default_factory=list)  # autres noms du même crop

    @property
    def scale(self) -> float:
        return SCALE[self.family]

    @property
    def missing_annotation(self) -> bool:
        """Vrai si le masque est vide alors que l'image contient des adipocytes."""
        return (self.folder, self.name) in MISSING_ANNOTATION or any(
            (self.folder, a) in MISSING_ANNOTATION for a in self.aliases)


# --------------------------------------------------------------------------- chemins
def find_data_dir(start: Path | None = None) -> Path:
    """Trouve le dossier `ground_truth_round_2`, que les données soient dans `data/` ou
    dans `data 2/` à la racine du dépôt."""
    start = Path(start or Path.cwd()).resolve()
    for root in [start, *start.parents]:
        for sub in ("data", "data 2"):
            cand = root / sub / DATASET_NAME
            if cand.is_dir():
                return cand
    raise FileNotFoundError(
        f"Dossier '{DATASET_NAME}' introuvable dans data/ ou 'data 2/' "
        f"au-dessus de {start}. Placez les données du labo dans data/{DATASET_NAME}/."
    )


def slide_of(filename: str) -> str:
    """Nom de lame = tout ce qui précède le dernier `_rN` (ex. `608.tif_r2.tif` -> `608.tif`)."""
    return filename.rsplit("_r", 1)[0]


def _family(names: list[str]) -> str:
    if any(".ndpi" in n for n in names):
        return "ndpi"
    if any(slide_of(n).split(".tif")[0].isdigit() for n in names):
        return "numbered"
    return "uuid"


# --------------------------------------------------------------------------- lecture
def load_image(path: Path) -> np.ndarray:
    """Image RGB uint8 (H, W, 3)."""
    return tifffile.imread(path)


def load_mask(path: Path) -> np.ndarray:
    """Image d'instances (H, W) : 0 = fond, k > 0 = adipocyte numéro k."""
    return tifffile.imread(path).astype(np.int32)


def _pixel_hash(path: Path) -> str:
    a = tifffile.imread(path)
    return hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest()


# --------------------------------------------------------------------------- inventaire
def list_unique_crops(data_dir: Path | None = None, verbose: bool = True) -> list[Crop]:
    """Liste tous les crops (train + test), supprime les doublons et unifie les lames.

    Deux fichiers sont des doublons si leurs pixels sont identiques. Deux noms de lame
    sont la même lame s'ils partagent au moins un crop identique (ex. `350.tif` et
    `010cdb72-...` désignent la même lame).
    """
    data_dir = Path(data_dir or find_data_dir())
    groups: dict[str, list[tuple[str, str]]] = {}   # hash -> [(folder, filename)]
    for folder in ("train", "test"):
        img_dir = data_dir / folder / "images"
        for p in sorted(img_dir.glob("*.tif")):
            groups.setdefault(_pixel_hash(p), []).append((folder, p.name))

    # union-find sur les noms de lame
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for members in groups.values():
        slides = [slide_of(n) for _, n in members]
        for s in slides[1:]:
            parent[find(s)] = find(slides[0])
        find(slides[0])

    # noms de toutes les lames réunies sous un même identifiant
    names_of_root: dict[str, set[str]] = {}
    for s in list(parent):
        names_of_root.setdefault(find(s), set()).add(s)

    crops = []
    for members in groups.values():
        # on garde de préférence le nom "lisible" (non UUID) s'il existe
        members = sorted(members, key=lambda m: (len(slide_of(m[1])) == 36, m[1]))
        folder, name = members[0]
        root = find(slide_of(name))
        slide_names = sorted(names_of_root[root], key=lambda s: (len(s) == 36, s))
        crops.append(
            Crop(
                name=name,
                folder=folder,
                image_path=data_dir / folder / "images" / name,
                mask_path=data_dir / folder / "masks" / name,
                slide=slide_names[0],
                family=_family(slide_names),
                aliases=[n for _, n in members[1:]],
            )
        )
    crops.sort(key=lambda c: (c.slide, c.folder, c.name))
    if verbose:
        n_files = sum(len(m) for m in groups.values())
        print(f"{n_files} fichiers -> {len(crops)} crops uniques, "
              f"{len({c.slide for c in crops})} lames")
    return crops


# --------------------------------------------------------------------------- split

def split_by_slide(crops, seed=42):
    """keep original test and randomly split train into 75% train and 25% val."""

    rng = np.random.default_rng(seed)  # reproducible split

    assignment = {}  # store image assignments
    train_crops = []  # images available for train and val

    for crop in crops:
        folder = Path(crop.image_path).parent.parent.name  # train or test

        if folder == "test":
            assignment[crop.image_path] = "test"  # keep original test
        elif folder == "train":
            train_crops.append(crop)  # collect training images

    train_crops.sort(key=lambda c: str(c.image_path))  # fixed order
    rng.shuffle(train_crops)  # randomly mix all training images

    n_val = round(len(train_crops) * 0.25)  # 25% validation

    for i, crop in enumerate(train_crops):
        if i < n_val:
            assignment[crop.image_path] = "val"  # validation
        else:
            assignment[crop.image_path] = "train"  # training

    return assignment



# --------------------------------------------------------------------------- échelle
def rescale_pair(img: np.ndarray, mask: np.ndarray | None, factor: float):
    """Redimensionne une image (interpolation lissée) et son masque (plus proche voisin,
    pour ne pas inventer de nouveaux numéros d'objets)."""
    if factor == 1.0:
        return img, mask
    from skimage.transform import rescale

    img_s = rescale(img, factor, channel_axis=-1, anti_aliasing=True,
                    preserve_range=True).round().astype(np.uint8)
    mask_s = None
    if mask is not None:
        mask_s = rescale(mask, factor, order=0, anti_aliasing=False,
                         preserve_range=True).astype(np.int32)
    return img_s, mask_s


def resize_labels(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Remet une image d'instances à la taille `shape` (plus proche voisin)."""
    if labels.shape == tuple(shape):
        return labels
    from skimage.transform import resize

    return resize(labels, shape, order=0, anti_aliasing=False,
                  preserve_range=True).astype(np.int32)


def load_split(crops: list[Crop], assignment: dict[str, str], part: str,
               rescale: bool = True, drop_missing_annotation: bool = False):
    """Charge (X, Y, crops) pour une partie du split, à l'échelle harmonisée.

    drop_missing_annotation=True retire les crops non annotés (voir MISSING_ANNOTATION) :
    à utiliser pour l'entraînement et la validation, pour ne pas apprendre au modèle que
    des adipocytes sont du fond.
    """
    X, Y, kept = [], [], []
    for c in crops:
        if assignment[c.image_path] != part:
            continue
        if drop_missing_annotation and c.missing_annotation:
            continue
        img, mask = load_image(c.image_path), load_mask(c.mask_path)
        if rescale:
            img, mask = rescale_pair(img, mask, c.scale)
        X.append(img)
        Y.append(mask)
        kept.append(c)
    return X, Y, kept


# --------------------------------------------------------------------------- augmentation
def load_augmented(crops: list[Crop], part: str, rescale: bool = True,
                   data_dir: Path | None = None):
    """Charge (X, Y, crops) des images augmentées de `part` ('train' ou 'val'), créées par
    scripts/generate_augmentations.py. Chaque image garde le type (et donc l'échelle) de
    son crop d'origine, lu dans manifest.csv."""
    data_dir = Path(data_dir or find_data_dir())
    folder = data_dir / "augmented" / part
    if not (folder / "manifest.csv").exists():
        raise FileNotFoundError(f"{folder}/manifest.csv : lancer scripts/generate_augmentations.py")
    hosts = {(c.folder, c.name): c for c in crops}
    X, Y, kept = [], [], []
    with open(folder / "manifest.csv", newline="") as f:
        for row in csv.DictReader(f):
            host = hosts[(row["host_folder"], row["host_name"])]
            name = row["generated_image"]
            img = load_image(folder / "images" / name)
            mask = load_mask(folder / "masks" / name)
            if rescale:
                img, mask = rescale_pair(img, mask, host.scale)
            X.append(img)
            Y.append(mask)
            kept.append(Crop(name=name, folder=f"augmented/{part}", image_path=folder / "images" / name,
                             mask_path=folder / "masks" / name, slide=host.slide, family=host.family))
    return X, Y, kept
