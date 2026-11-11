"""Pavage : estimer le nombre d'adipocytes quand les membranes ne sont plus visibles.

Problème : là où le scanner a saturé le blanc, plusieurs adipocytes voisins forment une
seule grande tache. Le modèle la détecte comme UN objet (ou ne la détecte pas), et le
comptage est trop bas. Le pavage estime combien d'adipocytes "devraient" s'y trouver :

    N_estimé ≈ aire de la tache / aire de référence d'un adipocyte

L'aire de référence est la médiane des adipocytes "normaux" de la même image (ou de la
même lame), car la taille des adipocytes varie d'un patient à l'autre.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops


def reference_area(labels: np.ndarray, default: float | None = None) -> float | None:
    """Aire médiane des objets, en ignorant les 10 % les plus grands (souvent des amas)
    et ceux qui touchent le bord (coupés, donc trop petits)."""
    props = [p for p in regionprops(labels)
             if p.bbox[0] > 0 and p.bbox[1] > 0
             and p.bbox[2] < labels.shape[0] and p.bbox[3] < labels.shape[1]]
    areas = np.array([p.area for p in props], dtype=float)
    if len(areas) < 5:
        return default
    areas = areas[areas <= np.percentile(areas, 90)]
    return float(np.median(areas))


def estimate_count(labels: np.ndarray, ref_area: float | None = None,
                   cluster_factor: float = 2.0, max_solidity: float | None = 0.9,
                   max_cluster_factor: float = 10.0,
                   fat_mask: np.ndarray | None = None,
                   min_uncovered_frac: float = 0.5) -> dict:
    """Comptage corrigé par pavage.

    1. Un objet compte pour 1, sauf s'il ressemble à un amas.
    2. Un amas = un objet à la fois GRAND (aire > cluster_factor x ref) et de forme
       IRRÉGULIÈRE (solidité < max_solidity). La solidité = aire / aire de l'enveloppe
       convexe : ~1 pour un adipocyte bien rond, plus faible pour plusieurs adipocytes
       fusionnés (la tache a des « creux »). Sans ce critère, de gros adipocytes isolés
       seraient découpés à tort. Un amas compte pour round(aire / ref).
    3. Garde-fou : un objet plus grand que max_cluster_factor x ref n'est PAS pavé (il
       compte pour 1). Une zone aussi grande est plus souvent du fond de lame blanc ou une
       erreur de segmentation qu'un amas d'adipocytes ; la paver multiplierait l'erreur.
    4. (optionnel) Les zones de graisse `fat_mask` non couvertes par un objet, d'aire
       >= min_uncovered_frac x ref, comptent pour round(aire / ref).

    Valeurs par défaut (cluster_factor=2.0, max_solidity=0.9) choisies sur la validation,
    avec des membranes perdues simulées (notebook 04).
    """
    ref = ref_area or reference_area(labels)
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    out = dict(n_detected=int(len(ids)), ref_area=ref, n_clusters=0, extra_from_clusters=0,
               extra_from_uncovered=0, n_too_big=0)
    if ref is None or len(ids) == 0:
        out["n_estimated"] = out["n_detected"]
        return out
    too_big = areas > max_cluster_factor * ref
    out["n_too_big"] = int(too_big.sum())
    big = (areas > cluster_factor * ref) & ~too_big
    if max_solidity is not None and big.any():
        solidity = {p.label: p.solidity for p in regionprops(labels) if p.label in set(ids[big])}
        big &= np.array([solidity.get(i, 1.0) < max_solidity for i in ids])
    est_big = np.maximum(1, np.round(areas[big] / ref)).astype(int)
    out["n_clusters"] = int(big.sum())
    out["extra_from_clusters"] = int(est_big.sum() - big.sum())
    if fat_mask is not None:
        uncovered = label(fat_mask & (labels == 0))
        a = np.bincount(uncovered.ravel())[1:]
        a = a[a >= min_uncovered_frac * ref]
        out["extra_from_uncovered"] = int(np.round(a / ref).clip(min=1).sum())
    out["n_estimated"] = (out["n_detected"] + out["extra_from_clusters"]
                          + out["extra_from_uncovered"])
    return out


def simulate_lost_membranes(labels: np.ndarray, frac: float = 0.3, seed: int = 0) -> np.ndarray:
    """Simule des membranes invisibles : fusionne une fraction des adipocytes avec leurs
    voisins directs. Sert à TESTER le pavage, car on connaît le vrai nombre d'objets."""
    rng = np.random.default_rng(seed)
    lab = labels.copy()
    ids = [i for i in np.unique(lab) if i]
    rng.shuffle(ids)
    used = set()
    for i in ids[: int(frac * len(ids))]:
        if i in used:
            continue
        obj = lab == i
        ring = ndi.binary_dilation(obj, iterations=3) & ~obj
        neigh = set(np.unique(lab[ring])) - {0} - used
        if not neigh:
            continue
        group = {i, *neigh}
        merged = np.isin(lab, list(group))
        merged = ndi.binary_closing(merged, iterations=3) & (merged | (lab == 0))
        lab[merged] = i
        used |= group
    # renumérotation 1..n
    u = np.unique(lab)
    lut = np.zeros(lab.max() + 1, dtype=np.int32)
    lut[u[u > 0]] = np.arange(1, (u > 0).sum() + 1)
    return lut[lab]
