"""brazil_shapley.py -- a Shapley decomposition of the Brazilian sex-blind penalty.

brazil_ablation.py removes feature groups one or two at a time, and the changes overlap. Here
every combination of four groups (footprint fields, marital status, age, state of birth) is
removed from the sex-blind model, giving 16 refitted models under the protocol of audit_core.py.
With v(S) the fall in the women-minus-men rejection gap when the groups in S are removed, the
Shapley value of a group is its average marginal fall over all orders of removal. The four values
add up to v(all four). Intervals come from a bootstrap over applicants, recomputing all 16 gaps
on each resample.

The decomposition allocates the change between groups in an order-free way. It is still an
association within one model class and one specification, and it does not show whether a group is
a proxy for missing information or a genuine risk factor.

Usage: python code/brazil_shapley.py --data-dir path/to/credit-scoring-data-sets [--seeds 5]
Outputs: results/brazil_shapley_results.json, results/brazil_shapley_oof.csv.gz,
         paper/brazil_shapley_results.tex
"""
import argparse, itertools, json, math, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba
import run_audits

ROOT = core.ROOT
PLAYERS = ["foot", "mar", "age", "state"]
TAG = {"foot": "Foot", "mar": "Mar", "age": "Age", "state": "State"}


def key(S):
    return ("rm_" + "_".join(s for s in PLAYERS if s in S)) if S else "base"   # 'base' = sex-blind model


def variants(X):
    cols = {"foot": ba.cols(X, ba.FOOTPRINT), "mar": ba.cols(X, ["MARITAL_STATUS"]),
            "age": ba.cols(X, ["AGE"]), "state": ba.cols(X, ["STATE_OF_BIRTH"])}
    sex = ba.cols(X, ["SEX"])
    out = {}
    for r in range(len(PLAYERS) + 1):
        for S in itertools.combinations(PLAYERS, r):
            drop = sex + [c for s in S for c in cols[s]]
            out[key(S)] = X.drop(columns=sorted(set(drop))).fillna(0.0)
    return out


def shapley(gaps):
    """gaps: dict key(S) -> gap. v(S) = gap(none) - gap(S)."""
    v = lambda S: gaps[key(())] - gaps[key(S)]
    n = len(PLAYERS); phi = {}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]; tot = 0.0
        for r in range(n):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                tot += w * (v(S + (p,)) - v(S))
        phi[p] = tot
    phi["total"] = v(tuple(PLAYERS))
    return phi


def marginals(gaps):
    """For each group, its marginal fall in the gap given each set S of other groups already removed."""
    out = {}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]
        out[p] = [(S, gaps[key(S)] - gaps[key(S + (p,))])
                  for r in range(len(PLAYERS)) for S in itertools.combinations(others, r)]
    return out


def decompose(oof, n_boot=1000, seed=2026):
    g = oof["g"].values
    names = [c[2:] for c in oof.columns if c.startswith("r_") and c != "r_eo"]
    R = {k: oof[f"r_{k}"].values.astype(float) for k in names}
    gap = lambda r, gg: 100 * (r[gg == 1].mean() - r[gg == 0].mean())
    point_g = {k: gap(R[k], g) for k in names}
    point = shapley(point_g)
    rng = np.random.default_rng(seed); B = []
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        B.append(shapley({k: gap(R[k][i], g[i]) for k in names}))
    B = pd.DataFrame(B)
    res = {k: {"mean": float(point[k]), "lo": float(B[k].quantile(0.025)), "hi": float(B[k].quantile(0.975))}
           for k in point}
    res["gap_none"] = point_g[key(())]; res["gap_all"] = point_g[key(tuple(PLAYERS))]
    res["gaps"] = point_g
    res["marginals"] = {p: [[list(S), v] for S, v in vs] for p, vs in marginals(point_g).items()}
    return res


def latex(res):
    r1 = lambda x: (lambda t: "0.0" if t == "-0.0" else t)(f"{x:.1f}")      # no negative zero
    f = lambda k: f"{r1(res[k]['mean'])} [{r1(res[k]['lo'])}, {r1(res[k]['hi'])}]"
    m = {f"Sh{TAG[p]}": f(p) for p in PLAYERS}
    m["ShTotal"] = f("total"); m["ShGapNone"] = f"{res['gap_none']:.1f}"; m["ShGapAll"] = f"{res['gap_all']:.1f}"
    for p in PLAYERS:
        m[f"Sh{TAG[p]}Share"] = f"{100 * res[p]['mean'] / res['gap_none']:.0f}"
    mg = marginals(res["gaps"])
    with_age = [v for S, v in mg["foot"] if "age" not in S]; no_age = [v for S, v in mg["foot"] if "age" in S]
    m["ShFootWithAgeLo"] = r1(min(with_age)); m["ShFootWithAgeHi"] = r1(max(with_age))
    m["ShFootNoAgeLo"] = r1(min(no_age)); m["ShFootNoAgeHi"] = r1(max(no_age))
    m["ShMarMargLo"] = r1(min(v for _, v in mg["mar"])); m["ShMarMargHi"] = r1(max(v for _, v in mg["mar"]))
    m["ShAgeMargLo"] = r1(min(v for _, v in mg["age"])); m["ShAgeMargHi"] = r1(max(v for _, v in mg["age"]))
    return "% Written by code/brazil_shapley.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--macros-only", action="store_true", help="rewrite the .tex from the saved JSON"); a = ap.parse_args()
    if a.macros_only:
        res = json.load(open(os.path.join(ROOT, "results", "brazil_shapley_results.json")))
        res["marginals"] = {p: [[list(S), v] for S, v in vs] for p, vs in marginals(res["gaps"]).items()}
        json.dump(res, open(os.path.join(ROOT, "results", "brazil_shapley_results.json"), "w"), indent=1)
        open(os.path.join(ROOT, "paper", "brazil_shapley_results.tex"), "w").write(latex(res)); sys.exit(0)
    data_dir = run_audits.fetch_repo() if a.fetch else a.data_dir
    df, X, y, g, d = ba.design(bab.load(data_dir))
    core.run("brazil_shapley", variants(X), y, g, d, seeds=a.seeds, n_boot=100,
             meta=dict(country="Brazil", group="women", reference="sex-blind model"))
    oof = pd.read_csv(os.path.join(ROOT, "results", "brazil_shapley_oof.csv.gz"))
    res = decompose(oof)
    json.dump(res, open(os.path.join(ROOT, "results", "brazil_shapley_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "brazil_shapley_results.tex"), "w").write(latex(res))
    print(json.dumps({k: v for k, v in res.items() if k != "gaps"}, indent=1))
