"""run_audits.py -- runs the shared audit (audit_core.py) on four real credit datasets and
writes the LaTeX macros the paper reads.

Data (all public; fetched with --fetch from the GitHub repository JLZml/Credit-Scoring-Data-Sets,
except German Credit, which ships in the scorecardpy package on PyPI):
  brazil  PAKDD 2010 private-label credit card applications, Brazil      group: women
  taiwan  Default of Credit Card Clients (Yeh & Lien 2009), Taiwan        group: women
  german  German Credit (Statlog), Germany                               group: under 25
  usa     Give Me Some Credit (Kaggle 2011), United States               group: under 30

Variants per dataset:
  base       every variable, including protected ones; missing values set to 0
  dropgroup  the group attribute removed (sex, or age)           [omitted where it equals noprot]
  noprot     every protected variable removed; missing still 0
  qrgf       protected variables removed; missing kept distinct with indicators (AD-3); plus a
             density- or household-normalised amount (AD-3); Taiwan also regularity (AD-2)

Usage: python code/run_audits.py --fetch [--only brazil,taiwan,german,usa]
       python code/run_audits.py --data-dir path/to/credit-scoring-data-sets --german-csv path
"""
import argparse, glob, io, json, os, subprocess, sys, tarfile, tempfile, zipfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_audit, german_audit

ROOT = core.ROOT
REPO = "https://github.com/JLZml/credit-scoring-data-sets"


DATA_COMMIT = "dd454322df86d98ff97d6035357aa9a5c450c783"   # JLZml/Credit-Scoring-Data-Sets, 9 May 2019


def fetch_repo():
    d = tempfile.mkdtemp()
    subprocess.run(["git", "clone", "--depth", "1", REPO, d], check=True, capture_output=True,
                   env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != DATA_COMMIT:
        print(f"warning: data repository is at {head}, not the pinned {DATA_COMMIT}; results may differ", flush=True)
    return d


# ---------------------------------------------------------------- Brazil
def brazil(data_dir):
    outer = zipfile.ZipFile(os.path.join(data_dir, "2. PAKDD 2009 Data Mining Competition", "PAKDD 2010.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("PAKDD-2010 training data.zip")))
    tmp = os.path.join(tempfile.mkdtemp(), "PAKDD2010_Modeling_Data.txt")
    open(tmp, "wb").write(inner.read("PAKDD2010_Modeling_Data.txt"))
    raw = brazil_audit.load(tmp)
    base, nosex, noprot, q, y, g, d = brazil_audit.prepare(raw)
    meta = dict(country="Brazil", group="women", source="PAKDD 2010", n_excluded=int(len(raw) - len(y)),
                density_items=8)
    return dict(variants=dict(base=base, dropgroup=nosex, noprot=noprot, qrgf=q), y=y, g=g, d=d, meta=meta)


# ---------------------------------------------------------------- Taiwan
def taiwan(data_dir):
    df = pd.read_excel(os.path.join(data_dir, "1. UCI Repository", "Taiwan", "default of credit card clients.xls"),
                       header=1)
    df = df.rename(columns={"default payment next month": "Y", "PAY_0": "PAY_1"})
    BILL = [f"BILL_AMT{i}" for i in range(1, 7)]; PAYA = [f"PAY_AMT{i}" for i in range(1, 7)]
    PAYS = [f"PAY_{i}" for i in range(1, 7)]
    y = df["Y"].values; g = (df["SEX"] == 2).astype(int).values           # 2 = female in UCI coding
    d = (df[BILL].ne(0) | df[PAYA].ne(0)).sum(1).values                  # months with any activity
    X = df[["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAYS + BILL + PAYA].astype(float)
    X = pd.concat([X.drop(columns=["EDUCATION", "MARRIAGE"]),
                   pd.get_dummies(df[["EDUCATION", "MARRIAGE"]].astype(str), dtype=float)], axis=1)
    prot = [c for c in X.columns if c in ("SEX", "AGE") or c.startswith(("EDUCATION_", "MARRIAGE_"))]
    q = df[["LIMIT_BAL"] + PAYS].astype(float).copy()
    nz = df[PAYA].where(df[PAYA].ne(0))                                  # AD-3: no activity is missing
    q["pay_mean_active"] = nz.mean(1)
    q["pay_cv_active"] = nz.std(1) / nz.mean(1)                          # AD-2: regularity
    q["bill_mean_active"] = df[BILL].where(df[BILL].ne(0)).mean(1)
    q["util_active"] = q["bill_mean_active"] / df["LIMIT_BAL"]           # AD-3: normalised amount
    q["frac_on_time"] = (df[PAYS] <= 0).sum(1) / 6
    q["no_activity"] = (d == 0).astype(float)
    meta = dict(country="Taiwan", group="women", source="UCI Default of Credit Card Clients", density_items=6)
    return dict(variants=dict(base=X, dropgroup=X.drop(columns=["SEX"]), noprot=X.drop(columns=prot), qrgf=q),
                y=y, g=g, d=d, meta=meta)


# ---------------------------------------------------------------- Germany
def german(csv):
    df = pd.read_csv(csv)
    base, q, y, g, d, noprot = german_audit.prepare(df)
    X = df.drop(columns=["creditability"])
    dropage = core.clean(pd.get_dummies(X.drop(columns=["age_in_years"]), dtype=float))
    meta = dict(country="Germany", group="under 25", source="German Credit (scorecardpy 0.1.9.7)", density_items=5)
    return dict(variants=dict(base=base, dropgroup=dropage, noprot=noprot, qrgf=q), y=y, g=g, d=d, meta=meta)


# ---------------------------------------------------------------- United States
def usa(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "3. Kaggle", "Give Me Some Credit", "cs-training.csv"), index_col=0)
    df = df[df["age"] >= 18].reset_index(drop=True)
    y = df["SeriousDlqin2yrs"].values; g = (df["age"] < 30).astype(int).values
    d = df["NumberOfOpenCreditLinesAndLoans"].clip(upper=20).values      # size of the credit file
    X = df.drop(columns=["SeriousDlqin2yrs"]).astype(float)
    q = X.drop(columns=["age"]).copy()                                   # AD-3: NaN kept
    for c in ("MonthlyIncome", "NumberOfDependents"):
        q[c + "_missing"] = X[c].isna().astype(float)
    q["income_per_member"] = X["MonthlyIncome"] / (1 + X["NumberOfDependents"])
    meta = dict(country="United States", group="under 30", source="Give Me Some Credit (Kaggle)",
                density_items=20, n_excluded=int(150000 - len(df)))
    return dict(variants=dict(base=X.fillna(0.0), noprot=X.drop(columns=["age"]).fillna(0.0), qrgf=q),
                y=y, g=g, d=d, meta=meta)


# ---------------------------------------------------------------- LaTeX
def fmt(o, k, f):
    return f"{o[k]['mean']:{f}} [{o[k]['lo']:{f}}, {o[k]['hi']:{f}}]"


def zero(o, k):
    return "excludes" if (o[k]["lo"] > 0 or o[k]["hi"] < 0) else "includes"


def pfmt(p):
    return "n/a" if p is None else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def macros(prefix, o, oof):
    m = {}
    names = {"base": "Base", "dropgroup": "Drop", "noprot": "Noprot", "qrgf": "Qrgf"}
    for k, nm in names.items():
        if f"auc_{k}" not in o:
            continue
        m[f"AUC{nm}"] = fmt(o, f"auc_{k}", ".3f"); m[f"DecAUC{nm}"] = fmt(o, f"decauc_{k}", ".3f")
        m[f"Gap{nm}"] = fmt(o, f"gap_{k}_pp", ".1f"); m[f"Gap{nm}Zero"] = zero(o, f"gap_{k}_pp")
        m[f"ERIfour{nm}"] = fmt(o, f"eri4_{k}", ".3f")
        if k != "base":
            m[f"AUCdiff{nm}"] = fmt(o, f"aucdiff_{k}", "+.3f"); m[f"AUCdiff{nm}Zero"] = zero(o, f"aucdiff_{k}")
            m[f"Higher{nm}"] = f"{o[f'aucdiff_{k}']['higher_seeds']} of {o[f'aucdiff_{k}']['seeds']}"
    m["DecAUCeo"] = fmt(o, "decauc_eo", ".3f"); m["GapEO"] = fmt(o, "gap_eo_pp", ".1f")
    m["GapEOZero"] = zero(o, "gap_eo_pp"); m["RejEO"] = f"{100 * o['rej_eo']['mean']:.1f}"
    m["DefaultGap"] = fmt(o, "default_gap_pp", ".1f"); m["DefaultGapZero"] = zero(o, "default_gap_pp")
    dn = o["density"]
    m["DensG"] = f"{dn['group_mean']:.2f}"; m["DensR"] = f"{dn['rest_mean']:.2f}"; m["DensP"] = pfmt(dn["p_mannwhitney"])
    m["DensStd"] = f"{dn['diff_std']:+.2f}"
    mt = o["meta"]
    m["N"] = f"{mt['n']:,}".replace(",", "{,}"); m["Ng"] = f"{mt['n_group']:,}".replace(",", "{,}")
    m["Bad"] = f"{100 * mt['bad_rate']:.1f}"
    thr = np.quantile(oof["d"], 0.25)                     # lowest quartile of density; where that
    thin = oof["d"] <= thr if thr < oof["d"].max() else oof["d"] < oof["d"].max()   # is the maximum, below it
    m["ThinG"] = f"{100 * thin[oof['g'] == 1].mean():.1f}"; m["ThinR"] = f"{100 * thin[oof['g'] == 0].mean():.1f}"
    m["DefThin"] = f"{100 * oof['y'][thin].mean():.1f}"; m["DefThick"] = f"{100 * oof['y'][~thin].mean():.1f}"
    lines = [f"% Written by code/run_audits.py -- do not edit by hand."]
    lines += [f"\\renewcommand{{\\{prefix}{k}}}{{{v}}}" for k, v in m.items()]
    lines.append(f"\\renewcommand{{\\{prefix}Computed}}{{1}}")
    return "\n".join(lines) + "\n", sorted(m)


def rewrite_macros(names=("brazil", "taiwan", "german", "usa")):
    """Rewrite paper/<name>_results.tex from saved results without refitting."""
    pre = {"brazil": "Br", "taiwan": "Tw", "german": "Ge", "usa": "Us"}
    for n in names:
        res = json.load(open(os.path.join(ROOT, "results", f"{n}_results.json")))
        oof = pd.read_csv(os.path.join(ROOT, "results", f"{n}_oof.csv.gz"))
        open(os.path.join(ROOT, "paper", f"{n}_results.tex"), "w").write(macros(pre[n], res, oof)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true"); ap.add_argument("--data-dir"); ap.add_argument("--german-csv")
    ap.add_argument("--only", default="brazil,taiwan,german,usa")
    ap.add_argument("--macros-only", action="store_true")
    a = ap.parse_args()
    if a.macros_only:
        rewrite_macros(a.only.split(",")); sys.exit(0)
    data_dir = fetch_repo() if a.fetch and not a.data_dir else a.data_dir
    gcsv = german_audit.fetch() if (a.fetch and not a.german_csv) else a.german_csv
    jobs = {"brazil": (lambda: brazil(data_dir), "Br", 10, 1000),
            "taiwan": (lambda: taiwan(data_dir), "Tw", 10, 1000),
            "german": (lambda: german(gcsv), "Ge", 10, 2000),
            "usa": (lambda: usa(data_dir), "Us", 5, 500)}
    for name in a.only.split(","):
        make, prefix, seeds, nb = jobs[name]
        D = make()
        res = core.run(name, D["variants"], D["y"], D["g"], D["d"], seeds=seeds, n_boot=nb, meta=D["meta"])
        oof = pd.read_csv(os.path.join(ROOT, "results", f"{name}_oof.csv.gz"))
        tex, keys = macros(prefix, res, oof)
        open(os.path.join(ROOT, "paper", f"{name}_results.tex"), "w").write(tex)
        print(f"[{name}] done; macros: {', '.join(keys)}", flush=True)
