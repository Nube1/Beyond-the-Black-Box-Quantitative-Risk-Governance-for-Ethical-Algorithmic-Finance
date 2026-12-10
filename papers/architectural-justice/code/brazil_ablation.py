"""brazil_ablation.py -- which features carry the Brazilian sex-blind penalty against women?

Starting from the sex-blind model (sex removed, missing values set to 0), each variant removes
further fields and is refitted under the protocol of audit_core.py (5-fold CV x 10 seeds,
seed-averaged out-of-fold decisions, rejection share = bad rate). Paired changes in the
women-minus-men rejection gap, and in AUC, are bootstrapped over applicants (1,000 resamples).

Variants (all without sex):
  nosex                 reference: the sex-blind model of Table 6
  nofoot                - the ten fields behind the eight footprint records
  nomarital             - marital status
  nofoot_nomarital      - both
  noage                 - age
  nostate               - state of birth
  noprot                - every protected variable (sex, marital status, age, state of birth, nationality)
  noprot_nofoot         - every protected variable and the footprint fields

Usage: python code/brazil_ablation.py --data-dir path/to/credit-scoring-data-sets   (or --fetch)
Outputs: results/brazil_ablation_results.json, results/brazil_ablation_oof.csv.gz,
         paper/brazil_ablation_results.tex
"""
import argparse, io, json, os, sys, tempfile, zipfile
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_audit as ba
import run_audits

ROOT = core.ROOT


def load(data_dir):
    outer = zipfile.ZipFile(os.path.join(data_dir, "2. PAKDD 2009 Data Mining Competition", "PAKDD 2010.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("PAKDD-2010 training data.zip")))
    tmp = os.path.join(tempfile.mkdtemp(), "PAKDD2010_Modeling_Data.txt")
    open(tmp, "wb").write(inner.read("PAKDD2010_Modeling_Data.txt"))
    return ba.load(tmp)


def variants(X):
    sex = ba.cols(X, ["SEX"]); foot = ba.cols(X, ba.FOOTPRINT); mar = ba.cols(X, ["MARITAL_STATUS"])
    age = ba.cols(X, ["AGE"]); state = ba.cols(X, ["STATE_OF_BIRTH"]); prot = ba.cols(X, ba.PROTECTED)
    d = lambda drop: X.drop(columns=sorted(set(drop))).fillna(0.0)
    return {"base": d(sex), "nofoot": d(sex + foot), "nomarital": d(sex + mar), "nofoot_nomarital": d(sex + foot + mar),
            "noage": d(sex + age), "nostate": d(sex + state), "noprot": d(prot), "noprot_nofoot": d(prot + foot)}


def paired(oof, n_boot=1000, seed=2026):
    y, g = oof["y"].values, oof["g"].values
    names = [c[2:] for c in oof.columns if c.startswith("r_") and c != "r_eo"]
    gap = lambda r, gg: 100 * (r[gg == 1].mean() - r[gg == 0].mean())
    R = {k: oof[f"r_{k}"].values for k in names}; P = {k: oof[f"p_{k}"].values for k in names}
    point = {}
    for k in names:
        point[f"gap_{k}"] = gap(R[k], g); point[f"auc_{k}"] = roc_auc_score(y, P[k])
        ref = "noprot" if k == "noprot_nofoot" else "base"
        point[f"dgap_{k}"] = point[f"gap_{k}"] - gap(R[ref], g)
        point[f"dauc_{k}"] = point[f"auc_{k}"] - roc_auc_score(y, P[ref])
    rng = np.random.default_rng(seed); B = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)); m = {}
        for k in names:
            ref = "noprot" if k == "noprot_nofoot" else "base"
            m[f"gap_{k}"] = gap(R[k][i], g[i]); m[f"auc_{k}"] = roc_auc_score(y[i], P[k][i])
            m[f"dgap_{k}"] = m[f"gap_{k}"] - gap(R[ref][i], g[i])
            m[f"dauc_{k}"] = m[f"auc_{k}"] - roc_auc_score(y[i], P[ref][i])
        B.append(m)
    B = pd.DataFrame(B)
    return {k: {"mean": float(v), "lo": float(B[k].quantile(0.025)), "hi": float(B[k].quantile(0.975))}
            for k, v in point.items()}


def latex(res):
    f = lambda k, fmt: f"{res[k]['mean']:{fmt}} [{res[k]['lo']:{fmt}}, {res[k]['hi']:{fmt}}]"
    tag = {"base": "Ref", "nofoot": "Foot", "nomarital": "Mar", "nofoot_nomarital": "FootMar", "noage": "Age",
           "nostate": "State", "noprot": "Noprot", "noprot_nofoot": "NoprotFoot"}
    m = {}
    for k, t in tag.items():
        m[f"Ab{t}Gap"] = f(f"gap_{k}", ".1f"); m[f"Ab{t}AUC"] = f(f"auc_{k}", ".3f")
        if k != "base":
            m[f"Ab{t}DGap"] = f(f"dgap_{k}", ".1f"); m[f"Ab{t}DAUC"] = f(f"dauc_{k}", "+.3f")
    m["AbFootShare"] = f"{-100 * res['dgap_nofoot']['mean'] / res['gap_base']['mean']:.0f}"   # share of the sex-blind penalty
    return "% Written by code/brazil_ablation.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()) + "\\renewcommand{\\AbComputed}{1}\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=10); a = ap.parse_args()
    data_dir = run_audits.fetch_repo() if a.fetch else a.data_dir
    df, X, y, g, d = ba.design(load(data_dir))
    core.run("brazil_ablation", variants(X), y, g, d, seeds=a.seeds, n_boot=200,
             meta=dict(country="Brazil", group="women", reference="sex-blind model"))
    oof = pd.read_csv(os.path.join(ROOT, "results", "brazil_ablation_oof.csv.gz"))
    res = paired(oof)
    full = json.load(open(os.path.join(ROOT, "results", "brazil_results.json")))
    res["gap_baseline_withsex"] = full["gap_base_pp"]          # the reversal is measured from this
    json.dump(res, open(os.path.join(ROOT, "results", "brazil_ablation_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "brazil_ablation_results.tex"), "w").write(latex(res))
    for k in ("gap_base", "gap_nofoot", "dgap_nofoot", "dgap_nomarital", "dgap_nofoot_nomarital", "dgap_noage",
              "dgap_nostate", "dgap_noprot_nofoot", "auc_base", "auc_nofoot"):
        print(k, {a: round(b, 3) for a, b in res[k].items()})
