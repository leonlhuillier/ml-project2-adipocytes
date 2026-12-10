"""Métriques d'évaluation : niveau pixel, niveau objet (instance) et niveau biologique.

Toutes les fonctions prennent des images d'instances (0 = fond, k > 0 = objet k),
qu'elles viennent de la vérité terrain, de StarDist, de Cellpose ou d'une baseline.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- pixel
def pixel_iou(gt: np.ndarray, pred: np.ndarray) -> float:
    """IoU = |A ∩ B| / |A ∪ B| sur les pixels "adipocyte" (toutes instances confondues).
    Renvoie nan si les deux images sont vides."""
    a, b = gt > 0, pred > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    """Dice = 2 |A ∩ B| / (|A| + |B|). Toujours >= IoU."""
    a, b = gt > 0, pred > 0
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


# --------------------------------------------------------------------------- objets
def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Matrice (n_gt, n_pred) des IoU entre chaque objet vrai et chaque objet prédit.

    Astuce : on compte les pixels de chaque paire (objet vrai, objet prédit) en une seule
    passe avec np.bincount, au lieu de comparer les objets deux à deux.
    """
    _, g = np.unique(gt, return_inverse=True)   # renumérote 0..n_gt
    _, p = np.unique(pred, return_inverse=True)  # renumérote 0..n_pred
    g, p = g.reshape(-1), p.reshape(-1)
    ng, npred = g.max() + 1, p.max() + 1
    overlap = np.bincount(g * npred + p, minlength=ng * npred).reshape(ng, npred)
    area_g = overlap.sum(1, keepdims=True)
    area_p = overlap.sum(0, keepdims=True)
    union = area_g + area_p - overlap
    iou = overlap / np.maximum(union, 1)
    has_bg_g, has_bg_p = (gt == 0).any(), (pred == 0).any()
    return iou[int(has_bg_g):, int(has_bg_p):]   # on retire la ligne/colonne du fond


def match(gt: np.ndarray, pred: np.ndarray, thresh: float = 0.5) -> dict:
    """Appariement un-pour-un entre objets vrais et prédits (algorithme hongrois).

    Une paire compte comme vrai positif (TP) si son IoU >= thresh.
    FP = objet prédit sans partenaire, FN = objet vrai sans partenaire.
    """
    iou = iou_matrix(gt, pred)
    n_true, n_pred = iou.shape
    tp, matched = 0, []
    if n_true and n_pred:
        rows, cols = linear_sum_assignment(-iou)       # maximise la somme des IoU
        ok = iou[rows, cols] >= thresh
        tp = int(ok.sum())
        matched = iou[rows, cols][ok].tolist()
    fp, fn = n_pred - tp, n_true - tp
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return dict(thresh=thresh, tp=tp, fp=fp, fn=fn, n_true=n_true, n_pred=n_pred,
                precision=precision, recall=recall, f1=f1, matched_ious=matched,
                mean_matched_iou=float(np.mean(matched)) if matched else float("nan"))


def match_ids(gt: np.ndarray, pred: np.ndarray, thresh: float = 0.5):
    """Same matching as match(), but returns the label numbers, to draw them:
    (predicted labels that are TP, predicted labels that are FP, true labels that are FN)."""
    iou = iou_matrix(gt, pred)
    ids_g, ids_p = np.unique(gt), np.unique(pred)
    ids_g = ids_g[1:] if (gt == 0).any() else ids_g      # same order as the rows of iou
    ids_p = ids_p[1:] if (pred == 0).any() else ids_p    # same order as the columns
    tp_p, tp_g = set(), set()
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        ok = iou[rows, cols] >= thresh
        tp_g, tp_p = set(ids_g[rows[ok]].tolist()), set(ids_p[cols[ok]].tolist())
    return tp_p, set(ids_p.tolist()) - tp_p, set(ids_g.tolist()) - tp_g


def evaluate_dataset(gts: list[np.ndarray], preds: list[np.ndarray],
                     threshs=(0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Agrège sur tout un jeu d'images.

    * F1 "poolé" : on additionne TP, FP, FN de toutes les images puis on calcule F1
      (chaque objet compte autant ; c'est ce que fait StarDist par défaut).
    * F1 moyen par image : moyenne des F1 de chaque image (chaque image compte autant).
    """
    out = {}
    for t in threshs:
        ms = [match(g, p, t) for g, p in zip(gts, preds)]
        tp, fp, fn = (sum(m[k] for m in ms) for k in ("tp", "fp", "fn"))
        matched = [iou for m in ms for iou in m["matched_ious"]]
        out[t] = dict(
            tp=tp, fp=fp, fn=fn,
            precision=tp / (tp + fp) if tp + fp else float("nan"),
            recall=tp / (tp + fn) if tp + fn else float("nan"),
            f1_pooled=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
            f1_mean_per_image=float(np.nanmean([m["f1"] for m in ms])),
            # IoU moyenne des paires appariées (vrais positifs) : qualité des contours
            mean_matched_iou=float(np.mean(matched)) if matched else float("nan"),
        )
    ious = [pixel_iou(g, p) for g, p in zip(gts, preds)]
    out["pixel_iou_mean"] = float(np.nanmean(ious))
    out["count_abs_error_mean"] = float(np.mean(
        [abs(len(np.unique(p)) - len(np.unique(g))) for g, p in zip(gts, preds)]))
    out["fat_fraction_abs_error_mean"] = float(np.mean(
        [abs((p > 0).mean() - (g > 0).mean()) for g, p in zip(gts, preds)]))
    return out


def summary_line(name: str, res: dict) -> str:
    r = res[0.5]
    return (f"{name:<28} F1@0.5={r['f1_pooled']:.3f}  précision={r['precision']:.3f}  "
            f"rappel={r['recall']:.3f}  IoU pixel={res['pixel_iou_mean']:.3f}  "
            f"erreur comptage={res['count_abs_error_mean']:.1f} obj/crop")
