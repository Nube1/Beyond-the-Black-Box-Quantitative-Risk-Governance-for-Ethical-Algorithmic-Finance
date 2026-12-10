"""taiwan_ablation.py -- which features carry the Taiwanese gap after sex is removed?

In Taiwan women default less and the sex-blind model still rejects them less often than men
(Table 6), although the activity footprint barely differs by sex. This script asks which other
features carry that difference. Starting from the sex-blind model, each variant removes one group
of features and is refitted under the protocol of audit_core.py (5-fold CV x seeds, seed-averaged
out-of-fold decisions, rejection share = bad rate). Paired changes in the women-minus-men
rejection gap are bootstrapped over applicants.

It also reports, for each feature group, how far women and men differ (standardised mean
difference), so that a change in the gap can be read beside a difference in the inputs.

Feature removal shows association within one specification. It does not show which feature
"causes" the gap, and removals overlap.

Usage: python code/taiwan_ablation.py --data-dir path/to/credit-scoring-data-sets [--seeds 10]
Outputs: results/taiwan_ablation_results.json, results/taiwan_ablation_oof.csv.gz,
         paper/taiwan_ablation_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import run_audits

ROOT = core.ROOT
GROUPS = {
    "limit": lambda c: c == "LIMIT_BAL",
    "paystatus": lambda c: c.startswith("PAY_") and not c.startswith("PAY_AMT"),
    "bill": lambda c: c.startswith("BILL_AMT"),
    "payamt": lambda c: c.startswith("PAY_AMT"),
    "age": lambda c: c == "AGE",
    "edu": lambda c: c.startswith("EDUCATION_"),
    "marriage": lambda c: c.startswith("MARRIAGE_"),
}
TAG = {"base": "Ref", "limit": "Limit", "paystatus": "Pay", "bill": "Bill", "payamt": "Payamt", "age": "Age",
       "edu": "Edu", "marriage": "Mar", "demog": "Demog"}


def variants(X):
    X = X.drop(columns=["SEX"])
    out = {"base": X}
    for k, f in GROUPS.items():
        out[k] = X.drop(columns=[c for c in X.columns if f(c)])
    demog = [c for c in X.columns if GROUPS["age"](c) or GROUPS["edu"](c) or GROUPS["marriage"](c)]
    out["demog"] = X.drop(columns=demog)
    return out


def smd(X, g):
    """Standardised mean difference, women minus men, per feature group (mean over its columns)."""
    res = {}
    for k, f in GROUPS.items():
        cols = [c for c in X.columns if f(c)]
        vals = [(X.loc[g == 1, c].mean() - X.loc[g == 0, c].mean()) / X[c].std() for c in cols if X[c].std() > 0]
        res[k] = dict(mean_smd=float(np.mean(vals)), max_abs_smd=float(np.max(np.abs(vals))), n_cols=len(cols))
    return res


def latex(res):
    nz = lambda t: t[1:] if t.startswith("-") and float(t) == 0 else t           # no negative zero
    f = lambda k, fmt: f"{nz(format(res[k]['mean'], fmt))} [{nz(format(res[k]['lo'], fmt))}, {nz(format(res[k]['hi'], fmt))}]"
    m = {}
    for k, t in TAG.items():
        m[f"TwAb{t}Gap"] = f(f"gap_{k}", ".1f"); m[f"TwAb{t}AUC"] = f(f"auc_{k}", ".3f")
        if k != "base":
            m[f"TwAb{t}DGap"] = f(f"dgap_{k}", ".1f"); m[f"TwAb{t}DAUC"] = f(f"dauc_{k}", "+.3f")
    for k in GROUPS:
        m[f"TwSmd{TAG[k]}"] = nz(f"{res['smd'][k]['mean_smd']:+.2f}").replace("+0.00", "0.00")
    return "% Written by code/taiwan_ablation.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=10); a = ap.parse_args()
    data_dir = run_audits.fetch_repo() if a.fetch else a.data_dir
    D = run_audits.taiwan(data_dir)
    X, y, g, d = D["variants"]["base"], D["y"], D["g"], D["d"]
    V = {k: core.clean(v) for k, v in variants(X).items()}
    core.run("taiwan_ablation", V, y, g, d, seeds=a.seeds, n_boot=200,
             meta=dict(country="Taiwan", group="women", reference="sex-blind model"))
    oof = pd.read_csv(os.path.join(ROOT, "results", "taiwan_ablation_oof.csv.gz"))
    res = bab.paired(oof)                         # every variant is compared with 'base' (the sex-blind model)
    res["smd"] = smd(X, g)
    json.dump(res, open(os.path.join(ROOT, "results", "taiwan_ablation_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "taiwan_ablation_results.tex"), "w").write(latex(res))
    for k in TAG:
        key = "gap_base" if k == "base" else f"dgap_{k}"
        print(k, {a: round(b, 2) for a, b in res[key].items()}, "auc", round(res[f"auc_{k}"]["mean"], 3))
    print(json.dumps(res["smd"], indent=1))
