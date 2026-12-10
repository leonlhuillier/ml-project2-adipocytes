"""Baseline classique (seuillage + watershed) sur le test, avec les mêmes métriques que les
modèles appris (dont l'IoU des paires appariées). Sert de référence dans les figures.

    python scripts/baseline_classical.py        # -> results/baseline_classical.json
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adipocytes.baselines import classical_segmentation  # noqa: E402
from adipocytes.data import (list_unique_crops, load_image, load_mask, load_split,  # noqa: E402
                             rescale_pair, resize_labels, split_by_slide)
from adipocytes.evaluate import evaluate_dataset, summary_line  # noqa: E402


def main():
    crops = list_unique_crops()
    split = split_by_slide(crops)
    _, _, c_tst = load_split(crops, split, "test")
    gts, preds = [], []
    t0 = time.time()
    for c in c_tst:
        img, gt = load_image(c.image_path), load_mask(c.mask_path)
        img_s, _ = rescale_pair(img, None, c.scale)
        preds.append(resize_labels(classical_segmentation(img_s), gt.shape))
        gts.append(gt)
    seconds = time.time() - t0
    keep = [i for i, c in enumerate(c_tst) if not c.missing_annotation]
    res = evaluate_dataset(gts, preds)
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_per_source import per_source
    path = ROOT / "results" / "per_source.json"
    allres = json.load(open(path)) if path.exists() else {}
    allres["threshold_watershed"] = per_source(gts, preds, c_tst, seconds)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(allres, open(path, "w"), indent=2)
    res_clean = evaluate_dataset([gts[i] for i in keep], [preds[i] for i in keep])
    print(summary_line("baseline seuillage + watershed", res_clean))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"name": "threshold_watershed", "n_test_crops": len(c_tst),
               "test": {str(k): v for k, v in res.items()}, "n_test_crops_clean": len(keep),
               "test_clean": {str(k): v for k, v in res_clean.items()}},
              open(ROOT / "results" / "baseline_classical.json", "w"), indent=2)


if __name__ == "__main__":
    main()
