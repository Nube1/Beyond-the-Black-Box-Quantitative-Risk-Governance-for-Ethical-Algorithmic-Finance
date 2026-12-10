"""repair_and_eo.py -- two follow-up analyses from the saved out-of-fold decisions.

1. The measurement-repair null. For each dataset, the paired difference in the rejection gap
   between the QRGF model (protected variables removed + AD-3) and the model with protected
   variables removed only, with a bootstrap interval over applicants. The interval's half-width
   indicates the smallest change these data could detect. For Brazil and the United States,
   which have missing values, it also reports how missingness differs by group and whether
   applicants with missing values default more (a sign that missingness carries information that
   a zero/missing split alone may not handle).

2. The cost of Equalized Odds post-processing. For each dataset: overall rejection rate, each
   group's rejection rate, the bad rate among accepted applicants and the share of defaulters
   accepted, under the baseline and under Equalized Odds. Because Equalized Odds rejects a
   different share, the baseline is also evaluated at Equalized Odds' own rejection rate (cut-off
   at the matching quantile of the baseline's out-of-fold scores).

Usage: python code/repair_and_eo.py --data-dir path/to/credit-scoring-data-sets
Outputs: results/repair_and_eo.json, results/eo_cost.csv, paper/repair_eo_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba
import run_audits

ROOT = core.ROOT
DATASETS = {"brazil": "Br", "taiwan": "Tw", "german": "Ge", "usa": "Us"}


def gap(r, g):
    return 100 * (r[g == 1].mean() - r[g == 0].mean())


def ci(B, k):
    return float(np.quantile(B[k], 0.025)), float(np.quantile(B[k], 0.975))


def repair(oof, n_boot=1000, seed=2026):
    y, g = oof["y"].values, oof["g"].values
    rq, rn = oof["r_qrgf"].values.astype(float), oof["r_noprot"].values.astype(float)
    point = gap(rq, g) - gap(rn, g)
    rng = np.random.default_rng(seed); B = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)); B.append(gap(rq[i], g[i]) - gap(rn[i], g[i]))
    lo, hi = np.quantile(B, [0.025, 0.975])
    return dict(mean=float(point), lo=float(lo), hi=float(hi), half_width=float((hi - lo) / 2))


def eo_cost(oof, n_boot=500, seed=2026):
    y, g = oof["y"].values, oof["g"].values
    pb, rb, re = oof["p_base"].values, oof["r_base"].values.astype(bool), oof["r_eo"].values.astype(bool)
    rb_m = pb >= np.quantile(pb, 1 - re.mean())             # baseline at Equalized Odds' rejection rate

    def stats(r, yy, gg):
        acc = ~r
        return dict(rej=100 * r.mean(), rej_group=100 * r[gg == 1].mean(), rej_rest=100 * r[gg == 0].mean(),
                    gap=gap(r, gg), bad_among_accepted=100 * yy[acc].mean(),
                    defaulters_accepted=100 * acc[yy == 1].mean())
    out = {}
    for name, r in (("base", rb), ("eo", re), ("base_at_eo_rate", rb_m)):
        pt = stats(r, y, g)
        rng = np.random.default_rng(seed); B = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y)); B.append(stats(r[i], y[i], g[i]))
        B = pd.DataFrame(B)
        out[name] = {k: dict(mean=float(v), lo=ci(B, k)[0], hi=ci(B, k)[1]) for k, v in pt.items()}
    return out


def missingness(data_dir):
    res = {}
    df, X, y, g, d = ba.design(bab.load(data_dir))
    miss = X.isna()
    cols = [c for c in X.columns if miss[c].mean() > 0.01]
    res["brazil"] = {c: dict(share_missing=float(miss[c].mean()),
                             missing_women=float(miss.loc[g == 1, c].mean()), missing_men=float(miss.loc[g == 0, c].mean()),
                             bad_if_missing=float(y[miss[c].values].mean()), bad_if_present=float(y[~miss[c].values].mean()))
                     for c in cols}
    u = pd.read_csv(os.path.join(data_dir, "3. Kaggle", "Give Me Some Credit", "cs-training.csv"), index_col=0)
    u = u[u["age"] > 0]
    yu = u["SeriousDlqin2yrs"].values; gu = (u["age"] < 30).values
    res["usa"] = {}
    for c in ("MonthlyIncome", "NumberOfDependents"):
        m = u[c].isna().values
        res["usa"][c] = dict(share_missing=float(m.mean()), missing_group=float(m[gu].mean()), missing_rest=float(m[~gu].mean()),
                             bad_if_missing=float(yu[m].mean()), bad_if_present=float(yu[~m].mean()))
    return res


def latex(res):
    m = {}
    f = lambda x, fmt=".1f": f"{x['mean']:{fmt}} [{x['lo']:{fmt}}, {x['hi']:{fmt}}]"
    for name, p in DATASETS.items():
        r = res["repair"][name]
        m[f"Rep{p}Diff"] = f(r); m[f"Rep{p}Half"] = f"{r['half_width']:.1f}"
        e = res["eo"][name]
        for var, t in (("base", "Base"), ("eo", "EO"), ("base_at_eo_rate", "BaseM")):
            for k, kt in (("rej", "Rej"), ("rej_group", "RejG"), ("rej_rest", "RejR"), ("gap", "Gap"),
                          ("bad_among_accepted", "BadAcc"), ("defaulters_accepted", "DefAcc")):
                m[f"Eo{p}{t}{kt}"] = f"{e[var][k]['mean']:.1f}" if k in ("rej", "rej_group", "rej_rest", "bad_among_accepted", "defaulters_accepted") else f(e[var][k])
    if "missing" in res:
        b = res["missing"]["brazil"]
        top = max(b, key=lambda c: b[c]["share_missing"])
        m["MisBrN"] = str(len(b))
        m["MisBrMaxSexDiff"] = f"{100 * max(abs(v['missing_women'] - v['missing_men']) for v in b.values()):.1f}"
        m["MisBrMaxBadDiff"] = f"{100 * max(abs(v['bad_if_missing'] - v['bad_if_present']) for v in b.values()):.1f}"
        m["MisUsIncShare"] = f"{100 * res['missing']['usa']['MonthlyIncome']['share_missing']:.1f}"
        m["MisUsIncGroup"] = f"{100 * res['missing']['usa']['MonthlyIncome']['missing_group']:.1f}"
        m["MisUsIncRest"] = f"{100 * res['missing']['usa']['MonthlyIncome']['missing_rest']:.1f}"
        m["MisUsIncBadMiss"] = f"{100 * res['missing']['usa']['MonthlyIncome']['bad_if_missing']:.1f}"
        m["MisUsIncBadPres"] = f"{100 * res['missing']['usa']['MonthlyIncome']['bad_if_present']:.1f}"
    return "% Written by code/repair_and_eo.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); a = ap.parse_args()
    res = {"repair": {}, "eo": {}}
    rows = []
    for name in DATASETS:
        oof = pd.read_csv(os.path.join(ROOT, "results", f"{name}_oof.csv.gz"))
        res["repair"][name] = repair(oof)
        res["eo"][name] = eo_cost(oof)
        for var, s in res["eo"][name].items():
            rows.append(dict(dataset=name, model=var, **{k: v["mean"] for k, v in s.items()}))
    if a.data_dir:
        res["missing"] = missingness(a.data_dir)
    json.dump(res, open(os.path.join(ROOT, "results", "repair_and_eo.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "eo_cost.csv"), index=False)
    open(os.path.join(ROOT, "paper", "repair_eo_results.tex"), "w").write(latex(res))
    print(json.dumps(res["repair"], indent=1))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    if "missing" in res:
        print(json.dumps(res["missing"], indent=1))
