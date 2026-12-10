"""Val + test scores, per-source scores, count/pavage numbers for the report."""
import json, os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from csbdeep.utils import normalize
from stardist.models import StarDist2D
import data as d, metrics as m
from train import predict_test

crops = d.list_crops(); split = d.split_crops(crops)
_, _, tst = d.load_split(crops, split, "test")
_, _, val = d.load_split(crops, split, "val", drop_missing=True)
keep = [i for i, c in enumerate(tst) if not c["missing"]]
out = {}
for name in sys.argv[1:]:
    model = StarDist2D.from_pretrained("2D_versatile_he") if name == "raw" else StarDist2D(None, name=name, basedir="models")
    gv, pv = predict_test(model, val)
    gt, pt = predict_test(model, tst)
    gt = [gt[i] for i in keep]; pt = [pt[i] for i in keep]; fam = [tst[i]["family"] for i in keep]
    r = m.evaluate(gt, pt)
    res = {"val_f1": m.evaluate(gv, pv, threshs=(0.5,))[0.5]["f1_pooled"],
           "f1": r[0.5]["f1_pooled"], "f1_9": r[0.9]["f1_pooled"], "p": r[0.5]["precision"], "r": r[0.5]["recall"],
           "iou": r["pixel_iou_mean"], "cnt": r["count_abs_error_mean"], "fat": r["fat_fraction_abs_error_mean"],
           "f1_tau": [r[t]["f1_pooled"] for t in m.IOU_THRESHOLDS],
           "n_pred": int(sum(len(np.unique(p)) - 1 for p in pt)), "n_true": int(sum(len(np.unique(g)) - 1 for g in gt)),
           "n_pavage": int(sum(m.pavage_count(p) for p in pt))}
    for f in ["ndpi", "numbered"]:
        idx = [i for i, x in enumerate(fam) if x == f]
        res[f] = m.evaluate([gt[i] for i in idx], [pt[i] for i in idx], threshs=(0.5,))[0.5]["f1_pooled"]
    hist = f"models/{name}/history.csv"
    if os.path.exists(hist):
        import pandas as pd
        h = pd.read_csv(hist); res["best_epoch"] = int(h["epoch"][h["val_loss"].idxmin()]) + 1
    out[name] = res
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "f1_tau"}), flush=True)
    import pickle; pickle.dump(pt, open(f"preds_{name}.pkl", "wb"))
json.dump(out, open(f"analysis_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
