"""brazil_shapley5.py -- Shapley decomposition with payment day as a fifth group, and a proxy check.

brazil_remaining.py found that, once sex, footprint fields, marital status, age and state of birth
are removed, the chosen payment day carries most of the remaining Brazilian penalty. Because
Shapley values share out overlap between correlated groups, payment day might simply be standing
in for marital status. This script:

  1. refits the sex-blind model with every combination of five groups removed (footprint,
     marital status, age, state of birth, payment day: 32 models) and computes Shapley values and
     each group's marginal contributions, as brazil_shapley.py does for four groups;
  2. reports how payment day relates to marital status, sex and default: the share choosing a late
     day (20th or 25th) by sex within each marital status, and Cramer's V between payment day and
     marital status.

Usage: python code/brazil_shapley5.py --data-dir path/to/credit-scoring-data-sets [--seeds 5]
Outputs: results/brazil_shapley5_results.json, paper/brazil_shapley5_results.tex
"""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba
import brazil_shapley as bs
import run_audits

ROOT = core.ROOT
bs.PLAYERS = ["foot", "mar", "age", "state", "pay"]
bs.TAG = {"foot": "Foot", "mar": "Mar", "age": "Age", "state": "State", "pay": "Pay"}


def variants(X):
    cols = {"foot": ba.cols(X, ba.FOOTPRINT), "mar": ba.cols(X, ["MARITAL_STATUS"]), "age": ba.cols(X, ["AGE"]),
            "state": ba.cols(X, ["STATE_OF_BIRTH"]), "pay": ba.cols(X, ["PAYMENT_DAY"])}
    sex = ba.cols(X, ["SEX"]); out = {}
    for r in range(len(bs.PLAYERS) + 1):
        for S in itertools.combinations(bs.PLAYERS, r):
            out[bs.key(S)] = X.drop(columns=sorted(set(sex + [c for s in S for c in cols[s]]))).fillna(0.0)
    return out


def proxy_check(df, y, g):
    pay = df["PAYMENT_DAY"].values; mar = df["MARITAL_STATUS"].astype(str).values
    late = np.isin(pay, [20, 25])
    tab = pd.crosstab(pay, mar).values.astype(float)
    n = tab.sum(); e = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = ((tab - e) ** 2 / e).sum(); v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))
    by = {}
    for m in pd.unique(mar):
        sel = mar == m
        if sel.sum() >= 1000:
            by[m] = dict(n=int(sel.sum()), late_women=float(late[sel & (g == 1)].mean()), late_men=float(late[sel & (g == 0)].mean()))
    # default by late day within sex and marital status (does lateness predict default beyond them?)
    d = pd.DataFrame({"late": late, "y": y, "g": g, "m": mar})
    within = d.groupby(["g", "m"]).apply(lambda t: t.loc[t.late, "y"].mean() - t.loc[~t.late, "y"].mean() if t.late.sum() >= 200 and (~t.late).sum() >= 200 else np.nan).dropna()
    return dict(cramers_v_pay_marital=v, late_by_marital=by,
                late_minus_early_bad_within_sex_marital=dict(min=float(within.min()), max=float(within.max()), n_cells=int(len(within))))


def latex(res):
    r1 = lambda x: (lambda t: "0.0" if t == "-0.0" else t)(f"{x:.1f}")
    f = lambda k: f"{r1(res[k]['mean'])} [{r1(res[k]['lo'])}, {r1(res[k]['hi'])}]"
    m = {f"ShF{bs.TAG[p]}": f(p) for p in bs.PLAYERS}
    m["ShFTotal"] = f("total"); m["ShFGapNone"] = r1(res["gap_none"]); m["ShFGapAll"] = r1(res["gap_all"])
    mg = bs.marginals(res["gaps"])
    with_mar = [v for S, v in mg["pay"] if "mar" not in S]; no_mar = [v for S, v in mg["pay"] if "mar" in S]
    m["ShFPayWithMarLo"] = r1(min(with_mar)); m["ShFPayWithMarHi"] = r1(max(with_mar))
    m["ShFPayNoMarLo"] = r1(min(no_mar)); m["ShFPayNoMarHi"] = r1(max(no_mar))
    p = res["proxy"]
    m["PxCramerV"] = f"{p['cramers_v_pay_marital']:.2f}"
    m["PxWithinLo"] = f"{100 * p['late_minus_early_bad_within_sex_marital']['min']:.1f}"
    m["PxWithinHi"] = f"{100 * p['late_minus_early_bad_within_sex_marital']['max']:.1f}"
    m["PxCells"] = str(p['late_minus_early_bad_within_sex_marital']['n_cells'])
    diffs = [100 * (v["late_women"] - v["late_men"]) for v in p["late_by_marital"].values()]
    m["PxLateGapLo"] = f"{min(diffs):.0f}"; m["PxLateGapHi"] = f"{max(diffs):.0f}"; m["PxMarN"] = str(len(diffs))
    return "% Written by code/brazil_shapley5.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    data_dir = run_audits.fetch_repo() if a.fetch else a.data_dir
    df, X, y, g, d = ba.design(bab.load(data_dir))
    core.run("brazil_shapley5", variants(X), y, g, d, seeds=a.seeds, n_boot=50,
             meta=dict(country="Brazil", group="women", reference="sex-blind model"))
    oof = pd.read_csv(os.path.join(ROOT, "results", "brazil_shapley5_oof.csv.gz"))
    res = bs.decompose(oof, n_boot=500)
    res["proxy"] = proxy_check(df, y, g)
    json.dump(res, open(os.path.join(ROOT, "results", "brazil_shapley5_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "brazil_shapley5_results.tex"), "w").write(latex(res))
    print(json.dumps({k: v for k, v in res.items() if k not in ("gaps", "marginals")}, indent=1))
