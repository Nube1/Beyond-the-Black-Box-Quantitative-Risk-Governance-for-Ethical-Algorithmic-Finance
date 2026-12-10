"""paired_change.py -- the change in the Brazilian rejection gap when sex is removed, as one
paired estimand.

With women as group 1, H = 1 historical approval and I = 1 inclusion in the labelled sample,

    Delta_m(r) = Pr{R_m(r)=1 | G=1, H=1, I=1} - Pr{R_m(r)=1 | G=0, H=1, I=1},

and the quantity of interest is Delta_without_sex(r) - Delta_with_sex(r) at the audit's operating
point. Both gaps are recomputed on the same resampled customers (paired bootstrap, 1,000
resamples). The fitted out-of-fold decisions are held fixed: thresholds are not recomputed and no
model is refitted, so the interval reflects sampling of customers only, not model or threshold
variability.

Usage: python code/paired_change.py
Outputs: results/paired_change.json, paper/paired_change_results.tex
"""
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gap(r, g):
    return 100 * (r[g == 1].mean() - r[g == 0].mean())


if __name__ == "__main__":
    o = pd.read_csv(os.path.join(ROOT, "results", "brazil_oof.csv.gz"))
    g = o["g"].values; rb = o["r_base"].values.astype(float); rd = o["r_dropgroup"].values.astype(float)
    pt = dict(with_sex=gap(rb, g), without_sex=gap(rd, g)); pt["change"] = pt["without_sex"] - pt["with_sex"]
    rng = np.random.default_rng(2026); B = []
    for _ in range(1000):
        i = rng.integers(0, len(g), len(g))
        a, b = gap(rb[i], g[i]), gap(rd[i], g[i]); B.append(dict(with_sex=a, without_sex=b, change=b - a))
    B = pd.DataFrame(B)
    res = {k: dict(mean=float(v), lo=float(B[k].quantile(0.025)), hi=float(B[k].quantile(0.975))) for k, v in pt.items()}
    json.dump(res, open(os.path.join(ROOT, "results", "paired_change.json"), "w"), indent=1)
    c = res["change"]
    open(os.path.join(ROOT, "paper", "paired_change_results.tex"), "w").write(
        "% Written by code/paired_change.py -- do not edit by hand.\n"
        f"\\renewcommand{{\\BrGapChange}}{{{c['mean']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]}}\n")
    print(json.dumps(res, indent=1))
