"""Numerical checks of the statements added to Section 3 in the second revision.

These are simulations at chosen parameter values. They illustrate the statements; they do
not prove them for other values, and the parameters are not estimates for any market.

  B1  Boundary regime: if condition (ii) fails for group 0 only (alpha*beta_0 >= rho >
      alpha*beta_1), group 0 is driven towards the upper boundary while group 1 settles near
      its interior mean m*_1 = (rho*b + alpha*a_1)/(rho - alpha*beta_1); a gap remains.
  B2  AD-4 / floor b: with a common slope the interior gap Delta* = alpha(a0-a1)/(1-q) does
      not depend on b, while both groups' levels rise with b.
  B3  Theorem 2(b): with Gaussian shocks, the mean time to first reach tau from below is at
      least 1/p_bar, p_bar = Pr(eps >= rho(tau - b)), and it falls as b rises. Paths that have
      not crossed by T are counted at T, so for small b the simulated mean is a lower bound.

Writes results/theory_checks.json and paper/theory_results.tex.

    python code/theory_checks.py
"""
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def step(pi, a, beta, rho, alpha, b, sigma, rng):
    A = (rng.random(pi.size) < np.clip(a + beta * pi, 0, 1)).astype(float)
    return np.clip((1 - rho) * pi + rho * b + alpha * A + sigma * rng.standard_normal(pi.size), 0, 1)


def mean_path(a, beta, rho, alpha, b, sigma, T, N, pi0, rng):
    pi = np.full(N, pi0)
    for _ in range(T):
        pi = step(pi, a, beta, rho, alpha, b, sigma, rng)
    return pi


def b1(rng):
    # Small information jumps (alpha) keep group 1 away from the bounds, so m*_1 applies to it.
    # With large jumps projection binds often and group 1's mean falls below m*_1 (see README).
    rho, alpha, b, sigma = 0.05, 0.06, 0.2, 0.02
    a0, beta0, a1, beta1 = 0.10, 0.90, 0.05, 0.50          # alpha*beta0 = 0.054 > rho > alpha*beta1 = 0.03
    T, N = 1000, 100_000
    p0 = mean_path(a0, beta0, rho, alpha, b, sigma, T, N, 0.3, rng)
    p1 = mean_path(a1, beta1, rho, alpha, b, sigma, T, N, 0.3, rng)
    m1 = (rho * b + alpha * a1) / (rho - alpha * beta1)
    return dict(params=dict(rho=rho, alpha=alpha, b=b, sigma=sigma, a0=a0, beta0=beta0, a1=a1, beta1=beta1, T=T, N=N),
                cond_ii_group0=alpha * beta0 < rho, cond_ii_group1=alpha * beta1 < rho,
                m0_sim=float(p0.mean()), share0_above_095=float((p0 > 0.95).mean()),
                m1_sim=float(p1.mean()), m1_star=m1, gap_sim=float(p0.mean() - p1.mean()))


def b2(rng):
    rho, alpha, beta, sigma = 0.3, 0.2, 0.5, 0.02
    a0, a1 = 0.35, 0.15
    q = 1 - rho + alpha * beta
    dstar = alpha * (a0 - a1) / (1 - q)
    out = dict(delta_star=dstar, by_b={})
    for b in (0.1, 0.2, 0.3):
        p0 = mean_path(a0, beta, rho, alpha, b, sigma, 120, 100_000, 0.3, rng)
        p1 = mean_path(a1, beta, rho, alpha, b, sigma, 120, 100_000, 0.3, rng)
        out["by_b"][str(b)] = dict(m0=float(p0.mean()), m1=float(p1.mean()), gap=float(p0.mean() - p1.mean()),
                                   m0_star=(rho * b + alpha * a0) / (rho - alpha * beta),
                                   m1_star=(rho * b + alpha * a1) / (rho - alpha * beta))
    return out


def b3(rng):
    rho, alpha, tau, sigma, pi0 = 0.3, 0.2, 0.5, 0.05, 0.3
    N, T = 20_000, 20_000
    out = {}
    for b in (0.1, 0.2, 0.3, 0.4):
        pbar = 0.5 * math.erfc(rho * (tau - b) / (sigma * math.sqrt(2)))
        pi = np.full(N, pi0); hit = np.full(N, T, float); alive = np.ones(N, bool)
        for t in range(1, T + 1):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            pi[idx] = np.clip((1 - rho) * pi[idx] + rho * b + sigma * rng.standard_normal(idx.size), 0, 1)
            crossed = idx[pi[idx] >= tau]
            hit[crossed] = t; alive[crossed] = False
        out[str(b)] = dict(p_bar=pbar, bound_1_over_pbar=1 / pbar, mean_hit=float(hit.mean()),
                           censored_share=float(alive.mean()))
    return dict(params=dict(rho=rho, tau=tau, sigma=sigma, pi0=pi0, N=N, T=T), by_b=out)


def main(seed=0):
    rng = np.random.default_rng(seed)
    res = dict(B1=b1(rng), B2=b2(rng), B3=b3(rng))
    r1, r2, r3 = res["B1"], res["B2"], res["B3"]["by_b"]
    bs = sorted(r3, key=float)
    res["checks"] = {
        "B1 group 0 near the upper boundary": r1["m0_sim"] > 0.9,
        "B1 group 1 mean is interior": 0.05 < r1["m1_sim"] < 0.95,
        "B1 group 1 mean within 0.03 of m*_1": abs(r1["m1_sim"] - r1["m1_star"]) < 0.03,
        "B1 a gap remains": r1["gap_sim"] > 0.2,
        "B2 gap within 0.01 of Delta* for every b": all(abs(v["gap"] - r2["delta_star"]) < 0.01 for v in r2["by_b"].values()),
        "B2 levels rise with b": all(r2["by_b"][x]["m1"] < r2["by_b"][y]["m1"] for x, y in zip(("0.1", "0.2"), ("0.2", "0.3"))),
        "B3 mean first-passage time >= 1/p_bar": all(r3[b]["mean_hit"] >= r3[b]["bound_1_over_pbar"] for b in bs),
        "B3 mean first-passage time (censored at T: a lower bound) falls as b rises": all(r3[x]["mean_hit"] > r3[y]["mean_hit"] for x, y in zip(bs, bs[1:])),
    }
    (ROOT / "results" / "theory_checks.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda x, d=2: f"{x:.{d}f}"
    macros = {"ThyBoundMzero": f(r1["m0_sim"]), "ThyBoundMone": f(r1["m1_sim"]), "ThyBoundMoneStar": f(r1["m1_star"]),
              "ThyDeltaStar": f(r2["delta_star"]),
              "ThyGapLow": f(r2["by_b"]["0.1"]["gap"], 3), "ThyGapHigh": f(r2["by_b"]["0.3"]["gap"], 3),
              "ThyHitLow": f"{r3[bs[0]]['mean_hit']:.0f}", "ThyBoundLow": f"{r3[bs[0]]['bound_1_over_pbar']:.0f}",
              "ThyHitHigh": f"{r3[bs[-1]]['mean_hit']:.1f}", "ThyBoundHigh": f"{r3[bs[-1]]['bound_1_over_pbar']:.1f}"}
    tex = "% Written by code/theory_checks.py -- do not edit by hand.\n" + "".join(
        f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (ROOT / "paper" / "theory_results.tex").write_text(tex)
    print(json.dumps({k: res[k] for k in ("B1", "B2")}, indent=1, default=float))
    print(json.dumps(res["B3"]["by_b"], indent=1))
    for k, v in res["checks"].items():
        print(("PASS " if v else "FAIL ") + k)


if __name__ == "__main__":
    main()
