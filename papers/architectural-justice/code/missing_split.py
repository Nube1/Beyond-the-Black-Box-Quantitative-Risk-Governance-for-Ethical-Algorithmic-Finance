"""missing_split.py -- the effect of separating recorded zeros from missing values, alone.

The QRGF variant of the main audit bundles several changes (missing values kept distinct,
missingness indicators, density normalisation, and in Taiwan a regularity feature), so its
contrast with the model without protected variables cannot isolate any one of them. Here the
only change is how missing values reach the model. Both variants drop the protected variables:

  base  missing values set to 0 (zero and missing conflated), as in the main audit
  nan   missing values left missing, so the gradient-boosted trees route them separately

Brazil and the United States have missing values in the raw data. Taiwan has none; there the
"nan" variant codes a month with no bill and no payment as missing rather than zero. The German
data have no missing values and no zero-activity coding, so the comparison does not apply.

Paired changes in the protected-group rejection gap and in AUC are bootstrapped over applicants
with the fitted out-of-fold predictions held fixed (brazil_ablation.paired).

Usage: python code/missing_split.py --data-dir path/to/credit-scoring-data-sets [--seeds 5]
Outputs: results/missing_split_results.json, paper/missing_split_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba
import run_audits

ROOT = core.ROOT


def brazil(data_dir):
    df, X, y, g, d = ba.design(bab.load(data_dir))
    Xn = X.drop(columns=ba.cols(X, ba.PROTECTED))
    return {"base": Xn.fillna(0.0), "nan": Xn}, y, g, d


def taiwan(data_dir):
    D = run_audits.taiwan(data_dir)
    X = D["variants"]["noprot"].copy()
    Xn = X.copy()
    for i in range(1, 7):
        idle = (X[f"BILL_AMT{i}"] == 0) & (X[f"PAY_AMT{i}"] == 0)
        Xn.loc[idle, [f"BILL_AMT{i}", f"PAY_AMT{i}"]] = np.nan
    return {"base": X, "nan": Xn}, D["y"], D["g"], D["d"]


def usa(data_dir):
    D = run_audits.usa(data_dir)                                   # same sample and coding as the main audit
    X = D["variants"]["base"]                                       # (missing already set to 0 there)
    df = pd.read_csv(os.path.join(data_dir, "3. Kaggle", "Give Me Some Credit", "cs-training.csv"), index_col=0)
    df = df[df["age"] >= 18].reset_index(drop=True)
    Xn = df.drop(columns=["SeriousDlqin2yrs", "age"]).astype(float)
    return {"base": Xn.fillna(0.0), "nan": Xn}, D["y"], D["g"], D["d"]


def latex(res):
    m = {}
    for name, p in (("brazil", "Br"), ("taiwan", "Tw"), ("usa", "Us")):
        r = res[name]
        f = lambda k, fmt: f"{r[k]['mean']:{fmt}} [{r[k]['lo']:{fmt}}, {r[k]['hi']:{fmt}}]"
        m[f"Ms{p}DGap"] = f("dgap_nan", ".1f"); m[f"Ms{p}DAUC"] = f("dauc_nan", "+.3f")
        m[f"Ms{p}GapBase"] = f("gap_base", ".1f")
    return "% Written by code/missing_split.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    res = {}
    for name, make in (("brazil", brazil), ("taiwan", taiwan), ("usa", usa)):
        V, y, g, d = make(a.data_dir)
        core.run(f"missing_split_{name}", V, y, g, d, seeds=a.seeds, n_boot=50, meta=dict(dataset=name))
        oof = pd.read_csv(os.path.join(ROOT, "results", f"missing_split_{name}_oof.csv.gz"))
        res[name] = bab.paired(oof)
        print(name, {k: round(v["mean"], 3) for k, v in res[name].items() if k.startswith(("dgap", "dauc", "gap_base"))}, flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "missing_split_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "missing_split_results.tex"), "w").write(latex(res))
