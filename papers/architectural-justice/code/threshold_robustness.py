"""threshold_robustness.py -- do the rejection gaps of Table 6 depend on the audit threshold?

Table 6 rejects a share of applicants equal to each dataset's bad rate (26.1% in Brazil). Lenders
choose their own cut-offs, so this script recomputes the group-minus-rest rejection gap at
rejection rates of 10%, 20%, 30% and 40%, for every model variant, from the seed-averaged
out-of-fold scores saved by run_audits.py (cut-off = the matching quantile of those scores).
No model is refitted. 95% intervals: percentile bootstrap over applicants (500 resamples).

Outputs: results/threshold_robustness.json, results/threshold_robustness.csv,
         paper/threshold_results.tex (macros for Table 7)
"""
import json, os
import numpy as np, pandas as pd
RATE_WORD = {10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty"}  # TeX macro names take letters only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DATASETS = {"brazil": "Br", "taiwan": "Tw", "german": "Ge", "usa": "Us"}
RATES = [0.10, 0.20, 0.30, 0.40]
VARIANTS = {"base": "Base", "dropgroup": "Drop", "noprot": "Noprot", "qrgf": "Qrgf"}


def gaps(p, g, rate):
    r = p >= np.quantile(p, 1 - rate)
    return 100 * (r[g == 1].mean() - r[g == 0].mean())


def main(n_boot=500, seed=11):
    rows, out = [], {}
    rng = np.random.default_rng(seed)
    for name, pre in DATASETS.items():
        oof = pd.read_csv(os.path.join(RES, f"{name}_oof.csv.gz"))
        g = oof["g"].values; n = len(g)
        idx = [rng.integers(0, n, n) for _ in range(n_boot)]
        for k, tag in VARIANTS.items():
            if f"p_{k}" not in oof:
                continue
            p = oof[f"p_{k}"].values
            for rate in RATES:
                est = gaps(p, g, rate)
                bs = np.array([gaps(p[i], g[i], rate) for i in idx])
                lo, hi = np.quantile(bs, [0.025, 0.975])
                rows.append(dict(dataset=name, variant=k, reject_rate=rate, gap_pp=est, lo=lo, hi=hi))
                out[f"{pre}{tag}R{RATE_WORD[int(round(rate * 100))]}"] = f"{est:.1f} [{lo:.1f}, {hi:.1f}]"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "threshold_robustness.csv"), index=False)
    json.dump(rows, open(os.path.join(RES, "threshold_robustness.json"), "w"), indent=1)
    # sign of the Brazilian sex-blind gap at every rate: the claim the paper rests on
    br = df[(df.dataset == "brazil") & (df.variant == "dropgroup")]
    out["BrDropAllPositive"] = "yes" if (br.lo > 0).all() else "no"
    open(os.path.join(ROOT, "paper", "threshold_results.tex"), "w").write(
        "% Written by code/threshold_robustness.py -- do not edit by hand.\n"
        + "".join(f"\\renewcommand{{\\Th{k}}}{{{v}}}\n" for k, v in out.items()) + "\\renewcommand{\\ThComputed}{1}\n")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
