"""brazil_remaining.py -- what carries the Brazilian penalty that remains after the four groups?

After sex, the footprint fields, marital status, age and state of birth are removed, women are
still rejected more often than men (brazil_shapley.py). This script starts from that model and
removes one further group at a time, choosing the groups whose distributions differ most by sex:

  mate        spouse's education level and profession (recorded mainly for married applicants)
  occupation  applicant's profession code and occupation type
  dependants  number of dependants
  payday      chosen payment day
  residence   residential state, residence type and months in residence

Paired changes in the women-minus-men rejection gap are bootstrapped over applicants, as in
brazil_ablation.py. It also reports the standardised sex difference of every remaining column.
These are associations within one specification.

Usage: python code/brazil_remaining.py --data-dir path/to/credit-scoring-data-sets [--seeds 5]
Outputs: results/brazil_remaining_results.json, paper/brazil_remaining_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba
import run_audits

ROOT = core.ROOT
FOUR = ["SEX", "MARITAL_STATUS", "AGE", "STATE_OF_BIRTH"]
GROUPS = {"mate": ["MATE_EDUCATION_LEVEL", "MATE_PROFESSION_CODE"],
          "occupation": ["PROFESSION_CODE", "OCCUPATION_TYPE"],
          "dependants": ["QUANT_DEPENDANTS"],
          "payday": ["PAYMENT_DAY"],
          "residence": ["RESIDENCIAL_STATE", "RESIDENCE_TYPE", "MONTHS_IN_RESIDENCE"]}
TAG = {"base": "Ref", "mate": "Mate", "occupation": "Occ", "dependants": "Dep", "payday": "Pay", "residence": "Res"}


def variants(X):
    base = X.drop(columns=sorted(set(ba.cols(X, FOUR + ba.FOOTPRINT))))
    out = {"base": base.fillna(0.0)}
    for k, fields in GROUPS.items():
        out[k] = base.drop(columns=sorted(set(ba.cols(base, fields)))).fillna(0.0)
    return out


def smd(X, g):
    base = X.drop(columns=sorted(set(ba.cols(X, FOUR + ba.FOOTPRINT))))
    out = {}
    for c in base.columns:
        sd = base[c].std()
        if sd > 0:
            out[c] = float((base.loc[g == 1, c].mean() - base.loc[g == 0, c].mean()) / sd)
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def payday_table(X, y, g, min_n=300):
    """Bad rate and share of women by chosen payment day (days with at least min_n applicants)."""
    t = pd.DataFrame({"day": X["PAYMENT_DAY"], "y": y, "g": g}).groupby("day").agg(
        n=("y", "size"), bad=("y", "mean"), women=("g", "mean"))
    t = t[t["n"] >= min_n]
    early, late = t.loc[[5, 10]], t.loc[[20, 25]]
    w = lambda d, c: float((d[c] * d["n"]).sum() / d["n"].sum())
    return dict(by_day={str(int(k)): {c: float(v[c]) for c in ("n", "bad", "women")} for k, v in t.iterrows()},
                early_bad=w(early, "bad"), early_women=w(early, "women"), late_bad=w(late, "bad"), late_women=w(late, "women"))


def latex(res):
    nz = lambda t: t[1:] if t.startswith("-") and float(t) == 0 else t
    f = lambda k, fmt: f"{nz(format(res[k]['mean'], fmt))} [{nz(format(res[k]['lo'], fmt))}, {nz(format(res[k]['hi'], fmt))}]"
    m = {}
    for k, t in TAG.items():
        m[f"Rm{t}Gap"] = f(f"gap_{k}", ".1f"); m[f"Rm{t}AUC"] = f(f"auc_{k}", ".3f")
        if k != "base":
            m[f"Rm{t}DGap"] = f(f"dgap_{k}", ".1f"); m[f"Rm{t}DAUC"] = f(f"dauc_{k}", "+.3f")
    s = res["smd"]
    m["RmSmdMateEdu"] = f"{s['MATE_EDUCATION_LEVEL']:+.2f}"; m["RmSmdOcc"] = f"{s['OCCUPATION_TYPE']:+.2f}"
    m["RmSmdPay"] = f"{s['PAYMENT_DAY']:+.2f}"
    if "payday" in res:
        p = res["payday"]
        m["RmPdEarlyBad"] = f"{100 * p['early_bad']:.1f}"; m["RmPdLateBad"] = f"{100 * p['late_bad']:.1f}"
        m["RmPdEarlyWomen"] = f"{100 * p['early_women']:.0f}"; m["RmPdLateWomen"] = f"{100 * p['late_women']:.0f}"
    return "% Written by code/brazil_remaining.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    data_dir = run_audits.fetch_repo() if a.fetch else a.data_dir
    df, X, y, g, d = ba.design(bab.load(data_dir))
    core.run("brazil_remaining", variants(X), y, g, d, seeds=a.seeds, n_boot=100,
             meta=dict(country="Brazil", group="women", reference="sex, footprint, marital, age, state removed"))
    oof = pd.read_csv(os.path.join(ROOT, "results", "brazil_remaining_oof.csv.gz"))
    res = bab.paired(oof)
    res["smd"] = smd(X, g)
    res["payday"] = payday_table(X, y, g)
    json.dump(res, open(os.path.join(ROOT, "results", "brazil_remaining_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "brazil_remaining_results.tex"), "w").write(latex(res))
    for k in TAG:
        key = "gap_base" if k == "base" else f"dgap_{k}"
        print(k, {a: round(b, 2) for a, b in res[key].items()}, "auc", round(res[f"auc_{k}"]["mean"], 3))
    print(list(res["smd"].items())[:10])
