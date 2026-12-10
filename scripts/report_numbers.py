"""Numbers of the report, computed from the saved results (no model is run).

    python scripts/report_numbers.py      # -> reports/report_numbers.tex

The .tex file defines one LaTeX macro per number used in the text (e.g. \\SNF = test F1 of
StarDist without augmentation) and the body of the main results table (\\ResultsRows), so the
report is updated by re-running this script and recompiling.

Model codes: TW threshold + watershed, CZ Cellpose 2 cyto2 without training, SN / SA StarDist
without / with augmentation, SL StarDist with augmentation at its last epoch, CN / CA Cellpose 2
without / with augmentation.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from robustness_test import VARIANTS, cluster_bootstrap  # noqa: E402

MODELS = {"TW": "threshold_watershed", "CZ": "cellpose2_cyto2_zeroshot", "SN": "sd_he_noaug",
          "SA": "sd_he_aug", "SL": "sd_he_aug_last", "CN": "cp2_noaug", "CA": "cp2_aug"}
REFS = {"threshold_watershed": "baseline_classical.json", "cellpose2_cyto2_zeroshot": "cellpose2_zeroshot.json"}
VAR = {"original": "Orig", "chain": "Chain", "add_adipocytes": "Add", "erase_membranes": "Erase",
       "color_switch": "Color", "blur_crop": "Blur", "rotate_flip": "Rot", "gaussian_noise": "Noise",
       "jpeg": "Jpeg", "strong_blur": "SBlur", "strong_color": "SColor"}
PAIRS = {"SD": ("sd_he_aug", "sd_he_noaug"), "SDL": ("sd_he_aug_last", "sd_he_noaug"),
         "CP": ("cp2_aug", "cp2_noaug"), "CNvsSN": ("cp2_noaug", "sd_he_noaug"),
         "CAvsSA": ("cp2_aug", "sd_he_aug"), "SNvsCZ": ("sd_he_noaug", "cellpose2_cyto2_zeroshot"),
         "CNvsCZ": ("cp2_noaug", "cellpose2_cyto2_zeroshot")}


def test_metrics(name):
    f = ROOT / "results" / REFS[name] if name in REFS else ROOT / "models" / name / "test_metrics.json"
    return json.load(open(f)) if f.exists() else None


def bootstrap_f1(per_crop, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(per_crop), len(per_crop))
        tp, fp, fn = (sum(per_crop[i][k] for i in idx) for k in ("tp", "fp", "fn"))
        vals.append(2 * tp / (2 * tp + fp + fn))
    return np.percentile(vals, [2.5, 97.5])


def matched_iou_diff(per_a, per_b, n_boot=2000, seed=0):
    """Difference of the mean IoU of matched cells, crops resampled (paired)."""
    hosts = sorted({p["host"] for p in per_a})
    rng = np.random.default_rng(seed)

    def value(per, chosen):
        m = [v for h in chosen for p in per if p["host"] == h for v in p["matched_ious"]]
        return np.mean(m) if m else np.nan

    vals = []
    for _ in range(n_boot):
        chosen = [hosts[i] for i in rng.integers(0, len(hosts), len(hosts))]
        vals.append(value(per_a, chosen) - value(per_b, chosen))
    return value(per_a, hosts) - value(per_b, hosts), np.nanpercentile(vals, [2.5, 97.5])


def f1_tau_diff(per_a, per_b, tau=0.9, n_boot=2000, seed=0):
    """Difference of F1 at IoU tau (> 0.5: a pair matched at 0.5 is a TP at tau if its IoU >= tau),
    crops resampled (paired)."""
    hosts = sorted({p["host"] for p in per_a})
    rng = np.random.default_rng(seed)

    def value(per, chosen):
        sel = [p for h in chosen for p in per if p["host"] == h]
        tp = sum(sum(v >= tau for v in p["matched_ious"]) for p in sel)
        n_pred, n_true = sum(p["tp"] + p["fp"] for p in sel), sum(p["tp"] + p["fn"] for p in sel)
        return 2 * tp / (n_pred + n_true) if n_pred + n_true else np.nan

    vals = []
    for _ in range(n_boot):
        chosen = [hosts[i] for i in rng.integers(0, len(hosts), len(hosts))]
        vals.append(value(per_a, chosen) - value(per_b, chosen))
    return value(per_a, hosts) - value(per_b, hosts), np.nanpercentile(vals, [2.5, 97.5])


def sgn(x, d=3):
    return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$")


def main():
    per_source = json.load(open(ROOT / "results" / "per_source.json"))
    rob = json.load(open(ROOT / "results" / "robustness.json"))
    macros, rows = {}, []
    for code, name in MODELS.items():
        tm = test_metrics(name)
        if tm is None or "test_clean" not in tm:
            print("missing:", name)
            continue
        t, ps = tm["test_clean"], per_source.get(name)
        m = {"F": t["0.5"]["f1_pooled"], "Fnine": t["0.9"]["f1_pooled"], "P": t["0.5"]["precision"],
             "R": t["0.5"]["recall"], "Px": t["pixel_iou_mean"], "Mi": t["0.5"]["mean_matched_iou"],
             "Cnt": t["count_abs_error_mean"], "Fat": t["fat_fraction_abs_error_mean"],
             "Npred": t["0.5"]["tp"] + t["0.5"]["fp"], "Ntrue": t["0.5"]["tp"] + t["0.5"]["fn"]}
        if ps:
            m["Flo"], m["Fhi"] = bootstrap_f1(ps["per_crop"])
            m["Fndpi"], m["Fnum"], m["Sec"] = ps["ndpi"]["f1"], ps["numbered"]["f1"], ps["seconds_per_crop"]
        m["Tmin"] = tm.get("train_minutes", 0.0)
        if "thresholds" in tm:                                       # StarDist: probability / NMS
            macros[code + "thr"] = f"{tm['thresholds']['prob']:.2f}\\,/\\,{tm['thresholds']['nms']:.1f}"
        h = ROOT / "models" / name / "val_f1_history.csv"
        if h.exists():
            m["Val"] = pd.read_csv(h)["f1"].iloc[-1]
        for k, v in m.items():
            if k in ("Cnt", "Tmin"):
                macros[code + k] = f"{v:.1f}"
            elif k == "Sec":
                macros[code + k] = f"{v:.2f}" if v < 1 else f"{v:.1f}"
            elif k in ("Npred", "Ntrue"):
                macros[code + k] = f"{int(v)}"
            else:
                macros[code + k] = f"{v:.3f}"
        for v in VARIANTS:
            if name in rob and v in rob[name]:
                macros[f"r{code}{VAR[v]}"] = f"{rob[name][v]['f1']:.3f}"
        rows.append((code, m))

    for pc, (a, b) in PAIRS.items():
        if a not in rob or b not in rob:
            continue
        for v in VARIANTS:
            if v in rob[a] and v in rob[b]:
                d, (lo, hi) = cluster_bootstrap(rob[a][v]["per_image"], rob[b][v]["per_image"])
                macros[f"d{pc}{VAR[v]}"] = sgn(d)
                macros[f"ci{pc}{VAR[v]}"] = f"[{sgn(lo)}, {sgn(hi)}]"
        d, (lo, hi) = cluster_bootstrap(rob[a]["original"]["per_image"], rob[b]["original"]["per_image"],
                                        metric="pixel_iou")
        macros[f"dPx{pc}"], macros[f"ciPx{pc}"] = sgn(d), f"[{sgn(lo)}, {sgn(hi)}]"
        d, (lo, hi) = f1_tau_diff(rob[a]["original"]["per_image"], rob[b]["original"]["per_image"])
        macros[f"dNine{pc}"], macros[f"ciNine{pc}"] = sgn(d), f"[{sgn(lo)}, {sgn(hi)}]"
        d, (lo, hi) = matched_iou_diff(rob[a]["original"]["per_image"], rob[b]["original"]["per_image"])
        macros[f"dMi{pc}"], macros[f"ciMi{pc}"] = sgn(d), f"[{sgn(lo)}, {sgn(hi)}]"

    # table body: best value per column in bold (among all rows)
    label = {"TW": r"Threshold + watershed & -- ", "CZ": r"Cellpose 2 cyto2, no training & -- ",
             "SN": r"StarDist, fine-tuned & no ", "SA": r"StarDist, fine-tuned & yes ",
             "SL": r"\quad same, last epoch$^\dagger$ & yes ",
             "CN": r"Cellpose 2, fine-tuned & no ", "CA": r"Cellpose 2, fine-tuned & yes "}
    cols = [("F", 3, max), ("Fnine", 3, max), ("P", 3, max), ("R", 3, max), ("Px", 3, max), ("Mi", 3, max),
            ("Cnt", 1, min), ("Fat", 3, min), ("Fndpi", 2, max), ("Fnum", 2, max)]
    best = {c: f([m[c] for code, m in rows if code != "SL"]) for c, _, f in cols}
    lines = []
    for code, m in rows:
        cells = [label[code]]
        cells.append(f"& {m['Tmin']:.0f} " if m["Tmin"] else "& 0 ")
        cells.append(f"& {m['Sec']:.2f} " if m["Sec"] < 1 else f"& {m['Sec']:.1f} ")
        for c, d, _ in cols:
            s = f"{m[c]:.{d}f}"
            s = s[1:] if s.startswith("0.") else s
            if c == "F":
                s += f" {{\\scriptsize [{m['Flo']:.3f}, {m['Fhi']:.3f}]}}".replace("0.", ".")
            if code != "SL" and round(m[c], d) == round(best[c], d):
                s = r"\textbf{" + s.split(" {")[0] + "}" + (" " + s.split(" ", 1)[1] if " " in s else "")
            cells.append("& " + s + " ")
        lines.append("".join(cells) + r"\\")
        if code in ("CZ",):
            lines.append(r"\midrule")
    macros_tex = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()))
    out = ROOT / "reports" / "report_numbers.tex"
    out.write_text("% generated by scripts/report_numbers.py -- do not edit\n" + macros_tex +
                   "\n\\newcommand{\\ResultsRows}{%\n" + "\n".join(lines) + "\n}\n")
    print("->", out, f"({len(macros)} macros)")
    for ln in lines:
        print(ln)


if __name__ == "__main__":
    main()
