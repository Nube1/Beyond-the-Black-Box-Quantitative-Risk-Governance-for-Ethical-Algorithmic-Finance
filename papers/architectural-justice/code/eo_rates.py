"""eo_rates.py -- does the Equalized Odds post-processor equalise error rates, and what
happens at a common rejection budget?

Decision convention: Y = 1 is an observed bad outcome, R = 1 is rejection. Within group g,
t_g = Pr(R=1 | Y=1, G=g) and u_g = Pr(R=1 | Y=0, G=g); the rejection rate is
r_g = b_g t_g + (1 - b_g) u_g.

1. Held-out t_g, u_g and their differences, with 95% intervals from a bootstrap over applicants
   (fitted decisions held fixed), for the baseline at its audit cut-off and for the fairlearn
   ThresholdOptimizer decisions saved by the main audit.

2. A common rejection budget r (the dataset's bad rate, the audit's operating point). On each of
   20 random halvings of the applicants, group-specific deterministic cut-offs on the baseline's
   out-of-fold scores are chosen on one half to reject the share r overall and to minimise
   max(|t_1 - t_0|, |u_1 - u_0|); they are then applied to the other half. Reported: the achieved
   differences and the rejection gap on the held-out halves (median and 2.5-97.5 percentile range
   across halvings). Without randomisation, deterministic cut-offs generally cannot equalise both
   rates at a fixed budget; the result says how close they come.

3. For every rule: target and achieved rejection rate, positive predictive value of a rejection in
   each group (PPV_g = Pr(Y=1 | R=1, G=g)) and its difference, and a decision loss at the same
   budget: the misclassification rate Pr(R != Y), with rejection read as a prediction of a bad
   outcome. At the common budget a single cut-off on the same halves is evaluated alongside the group
   cut-offs. Ties: R = 1 when the score is at or above the cut-off (scores are continuous, so ties
   are rare).

4. Tolerance check of the base-rate rule (Algorithm 1). With prespecified illustrative tolerances
   of 5 points for |PPV_1 - PPV_0| and for max(|t_1 - t_0|, |u_1 - u_0|), each criterion is judged
   for the baseline and the post-processor: 'pass' if the 95% interval of the difference lies within
   the tolerance, 'fail' if it lies wholly outside, 'inconclusive' otherwise.

The 20-split ranges in (2) describe variability across random splits; they are not confidence
intervals. Intervals in (1) and (4) are bootstrap intervals over applicants with decisions fixed.

Usage: python code/eo_rates.py
Outputs: results/eo_rates.json, paper/eo_rates_results.tex
"""
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {"brazil": "Br", "taiwan": "Tw", "german": "Ge", "usa": "Us"}


def rates(r, y, g):
    out = {}
    for k in (0, 1):
        s = g == k
        out[f"t{k}"] = r[s & (y == 1)].mean(); out[f"u{k}"] = r[s & (y == 0)].mean(); out[f"r{k}"] = r[s].mean()
    out["dt"] = out["t1"] - out["t0"]; out["du"] = out["u1"] - out["u0"]; out["gap"] = out["r1"] - out["r0"]
    out["rej"] = r.mean()
    for k in (0, 1):
        s = (g == k) & r
        out[f"ppv{k}"] = y[s].mean() if s.any() else np.nan
    out["dppv"] = out["ppv1"] - out["ppv0"]
    out["err"] = max(abs(out["dt"]), abs(out["du"]))
    out["loss"] = (r.astype(int) != y).mean()
    return out


def boot(r, y, g, n_boot=1000, seed=2026):
    pt = rates(r, y, g); rng = np.random.default_rng(seed); B = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)); B.append(rates(r[i], y[i], g[i]))
    B = pd.DataFrame(B)
    return {k: dict(mean=float(v), lo=float(B[k].quantile(0.025)), hi=float(B[k].quantile(0.975))) for k, v in pt.items()}


def budget_rule(p, y, g, budget, fit, grid=np.linspace(0, 1, 401)):
    """Group cut-offs rejecting `budget` overall on the fitting half, minimising max |dt|,|du|."""
    pf, yf, gf = p[fit], y[fit], g[fit]
    n0, n1 = (gf == 0).sum(), (gf == 1).sum()
    p0, p1 = np.sort(pf[gf == 0])[::-1], np.sort(pf[gf == 1])[::-1]
    best = None
    for q0 in grid:                                   # share of group 0 rejected
        q1 = (budget * (n0 + n1) - q0 * n0) / n1
        if not 0 <= q1 <= 1:
            continue
        k0, k1 = int(round(q0 * n0)), int(round(q1 * n1))
        c0 = p0[k0 - 1] if k0 > 0 else np.inf; c1 = p1[k1 - 1] if k1 > 0 else np.inf
        r = np.where(gf == 1, pf >= c1, pf >= c0)
        s = rates(r, yf, gf); obj = max(abs(s["dt"]), abs(s["du"]))
        if best is None or obj < best[0]:
            best = (obj, c0, c1)
    return best[1], best[2]


def budget(p, y, g, r_target, n_split=20, seed=7):
    rng = np.random.default_rng(seed); rows = []
    for _ in range(n_split):
        fit = np.zeros(len(y), bool); fit[rng.permutation(len(y))[: len(y) // 2]] = True
        c0, c1 = budget_rule(p, y, g, r_target, fit)
        ev = ~fit
        r = np.where(g[ev] == 1, p[ev] >= c1, p[ev] >= c0)
        c = np.quantile(p[fit], 1 - r_target)                       # single cut-off, same budget, same halves
        rs = p[ev] >= c
        rows.append({**rates(r, y[ev], g[ev]), **{f"single_{k}": v for k, v in rates(rs, y[ev], g[ev]).items()}})
    B = pd.DataFrame(rows)
    keys = ("dt", "du", "gap", "rej", "dppv", "loss")
    return {k: dict(median=float(B[k].median()), lo=float(B[k].quantile(0.025)), hi=float(B[k].quantile(0.975)))
            for k in keys + tuple(f"single_{q}" for q in keys)}


TOL = 0.05


def verdict(lo, hi, tol=TOL):
    if -tol <= lo and hi <= tol:
        return "pass"
    if lo > tol or hi < -tol:
        return "fail"
    return "inconclusive"


def tolerance(o, y, g, n_boot=1000, seed=11):
    """Pass/fail/inconclusive for |dPPV| and max(|dt|,|du|) for baseline and post-processor."""
    out = {}
    for name, r in (("base", o["r_base"].values.astype(bool)), ("eo", o["r_eo"].values.astype(bool))):
        rng = np.random.default_rng(seed); B = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y)); B.append(rates(r[i], y[i], g[i]))
        B = pd.DataFrame(B)
        dt_lo, dt_hi = B["dt"].quantile([0.025, 0.975]); du_lo, du_hi = B["du"].quantile([0.025, 0.975])
        pp_lo, pp_hi = B["dppv"].quantile([0.025, 0.975])
        eo_v = [verdict(dt_lo, dt_hi), verdict(du_lo, du_hi)]
        eo_verdict = "fail" if "fail" in eo_v else ("pass" if all(v == "pass" for v in eo_v) else "inconclusive")
        out[name] = dict(pp=verdict(pp_lo, pp_hi), eo=eo_verdict,
                         dppv=dict(lo=float(pp_lo), hi=float(pp_hi)))
    return out


def latex(res):
    m = {}
    pc = lambda x: f"{100 * x:.1f}"
    for name, p in DATASETS.items():
        for var, t in (("base", "Base"), ("eo", "EO")):
            for k, kt in (("dt", "Dt"), ("du", "Du")):
                v = res[name][var][k]; m[f"Er{p}{t}{kt}"] = f"{pc(v['mean'])} [{pc(v['lo'])}, {pc(v['hi'])}]"
        b = res[name]["budget"]
        for k, kt in (("dt", "Dt"), ("du", "Du"), ("gap", "Gap"), ("rej", "Rej"), ("dppv", "Dppv"), ("loss", "Loss"),
                      ("single_dt", "SDt"), ("single_du", "SDu"), ("single_gap", "SGap"), ("single_rej", "SRej"),
                      ("single_dppv", "SDppv"), ("single_loss", "SLoss")):
            m[f"Eb{p}{kt}"] = f"{pc(b[k]['median'])} [{pc(b[k]['lo'])}, {pc(b[k]['hi'])}]"
        m[f"Eb{p}Target"] = pc(res[name]["budget_target"])
        for var, t in (("base", "Base"), ("eo", "EO")):
            v = res[name][var]
            for k, kt in (("dppv", "Dppv"), ("rej", "Rej"), ("loss", "Loss"), ("gap", "Gap")):
                m[f"Er{p}{t}{kt}"] = f"{pc(v[k]['mean'])} [{pc(v[k]['lo'])}, {pc(v[k]['hi'])}]" if k in ("dppv", "gap") else pc(v[k]["mean"])
            tv = res[name]["tolerance"][var]
            m[f"Tv{p}{t}PP"] = tv["pp"]; m[f"Tv{p}{t}EO"] = tv["eo"]
        m[f"Tv{p}Rule"] = res[name]["rule"]; m[f"Tv{p}BaseGap"] = pc(res[name]["base_rate_gap"])
    return "% Written by code/eo_rates.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    res = {}
    for name in DATASETS:
        o = pd.read_csv(os.path.join(ROOT, "results", f"{name}_oof.csv.gz"))
        y, g = o["y"].values, o["g"].values
        meta = json.load(open(os.path.join(ROOT, "results", f"{name}_results.json")))["meta"]
        res[name] = {"base": boot(o["r_base"].values.astype(bool), y, g),
                     "eo": boot(o["r_eo"].values.astype(bool), y, g),
                     "budget": budget(o["p_base"].values, y, g, meta["bad_rate"]),
                     "budget_target": meta["bad_rate"],
                     "tolerance": tolerance(o, y, g)}
        bgap = abs(y[g == 1].mean() - y[g == 0].mean())
        res[name]["base_rate_gap"] = float(bgap)
        res[name]["rule"] = "Predictive Parity" if bgap > 0.05 else "Equalized Odds"
        print(name, res[name]["rule"], res[name]["tolerance"],
              {v: {k: round(res[name][v][k]["mean"], 4) for k in ("dt", "du", "gap", "rej", "dppv", "loss")} for v in ("base", "eo")},
              {k: round(res[name]["budget"][k]["median"], 4) for k in res[name]["budget"]}, flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "eo_rates.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "eo_rates_results.tex"), "w").write(latex(res))
