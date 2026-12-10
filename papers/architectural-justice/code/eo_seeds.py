"""eo_seeds.py -- Equalized Odds before and after seed voting.

The main audit (audit_core.py) fits a randomised Equalized-Odds post-processor (fairlearn
ThresholdOptimizer on the baseline score) separately in each seed of the cross-validation, and the
reported rule rejects an applicant when at least half of the seed-level rules reject them. Even if every
seed-level rule had equal error rates, voting could make them unequal, because how often the seed-level
rules agree can differ by group. This script refits the baseline model and its post-processor exactly as
audit_core.oof_seed does (same folds, seeds and random_state), keeps each seed's held-out decisions, and
reports for each seed and for the voted rule:

    t1 - t0   difference in the rate at which eventual defaulters were rejected (group minus rest, pp)
    u1 - u0   the same for repayers
    rejection rate

It also checks that the voted decisions reproduce those saved by the main audit (results/<name>_oof.csv.gz).

Usage: python code/eo_seeds.py --data-dir path/to/credit-scoring-data-sets [--german-csv path/to/germancredit.csv]
Outputs: results/eo_seeds.json, paper/eo_seeds_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import run_audits as ra

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = {"brazil": 10, "taiwan": 10, "german": 10, "usa": 5}
PRE = {"brazil": "Br", "taiwan": "Tw", "german": "Ge", "usa": "Us"}


def rates(r, y, g):
    t = lambda grp: r[(g == grp) & (y == 1)].mean()
    u = lambda grp: r[(g == grp) & (y == 0)].mean()
    return dict(dt=100 * (t(1) - t(0)), du=100 * (u(1) - u(0)), rej=100 * r.mean())


def one(name, D):
    y = np.asarray(D["y"], int); g = np.asarray(D["g"], int)
    base = core.clean(D["variants"]["base"].reset_index(drop=True))
    rr = float(y.mean())
    seeds = []
    for s in range(SEEDS[name]):
        _, _, reo = core.oof_seed({"base": base}, y, g, s, rr)
        seeds.append(reo)
        print(f"[{name}] seed {s} done", flush=True)
    E = np.array(seeds)
    voted = E.mean(0) >= 0.5
    saved = pd.read_csv(os.path.join(ROOT, "results", f"{name}_oof.csv.gz"))["r_eo"].values.astype(bool)
    per = pd.DataFrame([rates(e, y, g) for e in E])
    agree = lambda grp, yy: float(np.mean(np.abs(E[:, (g == grp) & (y == yy)].mean(0) - 0.5) * 2))
    out = dict(seeds=SEEDS[name],
               per_seed={k: dict(median=float(per[k].median()), min=float(per[k].min()), max=float(per[k].max()),
                                 values=[float(v) for v in per[k]]) for k in per},
               voted=rates(voted, y, g),
               voted_matches_saved=float((voted == saved).mean()),
               # mean agreement of seed-level rules (1 = unanimous, 0 = evenly split), by group and outcome
               agreement={f"g{grp}_y{yy}": agree(grp, yy) for grp in (0, 1) for yy in (0, 1)})
    return out


def macros(R):
    f = lambda v: f"{v:.1f}".replace("-0.0", "0.0")
    lines = ["% Written by code/eo_seeds.py\n"]
    for n, o in R.items():
        p = PRE[n]
        for k, lab in (("dt", "Dt"), ("du", "Du")):
            ps = o["per_seed"][k]
            lines.append(f"\\renewcommand{{\\Es{p}Seed{lab}}}{{{f(ps['median'])} [{f(ps['min'])}, {f(ps['max'])}]}}\n")
            lines.append(f"\\renewcommand{{\\Es{p}Vote{lab}}}{{{f(o['voted'][k])}}}\n")
        lines.append(f"\\renewcommand{{\\Es{p}SeedRej}}{{{f(o['per_seed']['rej']['median'])}}}\n")
        lines.append(f"\\renewcommand{{\\Es{p}VoteRej}}{{{f(o['voted']['rej'])}}}\n")
    return "".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--german-csv", help="germancredit.csv; downloaded from scorecardpy 0.1.9.7 if omitted")
    ap.add_argument("--only", default="brazil,taiwan,german,usa")
    a = ap.parse_args()
    path = os.path.join(ROOT, "results", "eo_seeds.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    make = {"brazil": lambda: ra.brazil(a.data_dir), "taiwan": lambda: ra.taiwan(a.data_dir),
            "german": lambda: ra.german(a.german_csv or ra.german_audit.fetch()), "usa": lambda: ra.usa(a.data_dir)}
    for n in a.only.split(","):
        R[n] = one(n, make[n]())
        json.dump(R, open(path, "w"), indent=1)
    R = {n: R[n] for n in ("brazil", "taiwan", "german", "usa") if n in R}
    open(os.path.join(ROOT, "paper", "eo_seeds_results.tex"), "w").write(macros(R))
