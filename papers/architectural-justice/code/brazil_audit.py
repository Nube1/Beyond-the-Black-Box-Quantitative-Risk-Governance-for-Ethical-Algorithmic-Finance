"""brazil_audit.py -- the Section 7 audit on real emerging-market lending data:
the PAKDD 2010 private-label credit card data from Brazil (50,000 applicants, 26% bad).

Source: the 'PAKDD 2010.zip' archive in the public GitHub repository JLZml/Credit-Scoring-Data-Sets
(folder '2. PAKDD 2009 Data Mining Competition'); the modelling file is PAKDD2010_Modeling_Data.txt.

Usage
  python code/brazil_audit.py --fetch                       # shallow-clone the repository and read the file
  python code/brazil_audit.py path/to/PAKDD2010_Modeling_Data.txt

Design
  * protected group: women (SEX = F); the 65 applicants with sex 'N' or missing are excluded
  * data density d_i (0-8): residential phone, e-mail, VISA, MasterCard, any other card,
    a bank account, a named formal employer, a professional phone. Fields constant in the
    data (mobile phone, document flags, prior-delinquency flag) are not used.
  * baseline   : every variable, including sex, marital status, age, state of birth and
                 nationality; missing values set to 0 (the zero/missing conflation of Sec. 6.3)
  * no-sex     : sex removed only; missing set to 0
  * ablation   : protected variables removed; missing still set to 0
  * QRGF       : protected variables removed; missing kept as missing, with an indicator per
                 field (AD-3: absent is not zero); income per household member (AD-3)
  * Equalized Odds: group-specific thresholds on the baseline score (fairlearn ThresholdOptimizer)
  * 10 seeds of stratified 5-fold CV; every applicant scored once per seed out of fold;
    cut-off set on training folds to reject 26% (the bad rate)
  * 95% intervals: percentile bootstrap over applicants (1,000 resamples) on seed-averaged
    out-of-fold predictions
Outputs: results/brazil_audit_seeds.csv, results/brazil_results.json, paper/brazil_results.tex
"""
import argparse, json, os, subprocess, sys, tempfile, zipfile, io
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from fairlearn.postprocessing import ThresholdOptimizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["ID_CLIENT", "CLERK_TYPE", "PAYMENT_DAY", "APPLICATION_SUBMISSION_TYPE", "QUANT_ADDITIONAL_CARDS",
         "POSTAL_ADDRESS_TYPE", "SEX", "MARITAL_STATUS", "QUANT_DEPENDANTS", "EDUCATION_LEVEL", "STATE_OF_BIRTH",
         "CITY_OF_BIRTH", "NACIONALITY", "RESIDENCIAL_STATE", "RESIDENCIAL_CITY", "RESIDENCIAL_BOROUGH",
         "FLAG_RESIDENCIAL_PHONE", "RESIDENCIAL_PHONE_AREA_CODE", "RESIDENCE_TYPE", "MONTHS_IN_RESIDENCE",
         "FLAG_MOBILE_PHONE", "FLAG_EMAIL", "PERSONAL_MONTHLY_INCOME", "OTHER_INCOMES", "FLAG_VISA",
         "FLAG_MASTERCARD", "FLAG_DINERS", "FLAG_AMERICAN_EXPRESS", "FLAG_OTHER_CARDS", "QUANT_BANKING_ACCOUNTS",
         "QUANT_SPECIAL_BANKING_ACCOUNTS", "PERSONAL_ASSETS_VALUE", "QUANT_CARS", "COMPANY", "PROFESSIONAL_STATE",
         "PROFESSIONAL_CITY", "PROFESSIONAL_BOROUGH", "FLAG_PROFESSIONAL_PHONE", "PROFESSIONAL_PHONE_AREA_CODE",
         "MONTHS_IN_THE_JOB", "PROFESSION_CODE", "OCCUPATION_TYPE", "MATE_PROFESSION_CODE", "MATE_EDUCATION_LEVEL",
         "FLAG_HOME_ADDRESS_DOCUMENT", "FLAG_RG", "FLAG_CPF", "FLAG_INCOME_PROOF", "PRODUCT", "FLAG_ACSP_RECORD",
         "AGE", "RESIDENCIAL_ZIP_3", "PROFESSIONAL_ZIP_3", "TARGET"]
PROTECTED = ["SEX", "MARITAL_STATUS", "AGE", "STATE_OF_BIRTH", "NACIONALITY"]
NUMERIC = ["PAYMENT_DAY", "POSTAL_ADDRESS_TYPE", "QUANT_DEPENDANTS", "RESIDENCE_TYPE", "MONTHS_IN_RESIDENCE",
           "PERSONAL_MONTHLY_INCOME", "OTHER_INCOMES", "PERSONAL_ASSETS_VALUE", "QUANT_CARS", "MONTHS_IN_THE_JOB",
           "PROFESSION_CODE", "OCCUPATION_TYPE", "MATE_PROFESSION_CODE", "MATE_EDUCATION_LEVEL", "PRODUCT",
           "FLAG_EMAIL", "FLAG_VISA", "FLAG_MASTERCARD", "FLAG_DINERS", "FLAG_AMERICAN_EXPRESS", "FLAG_OTHER_CARDS",
           "QUANT_BANKING_ACCOUNTS", "MARITAL_STATUS", "AGE", "NACIONALITY"]
YN = ["FLAG_RESIDENCIAL_PHONE", "COMPANY", "FLAG_PROFESSIONAL_PHONE"]
CATEG = ["APPLICATION_SUBMISSION_TYPE", "RESIDENCIAL_STATE", "STATE_OF_BIRTH", "SEX"]
WITH_MISSING = ["RESIDENCE_TYPE", "MONTHS_IN_RESIDENCE", "PROFESSION_CODE", "OCCUPATION_TYPE",
                "MATE_PROFESSION_CODE", "MATE_EDUCATION_LEVEL"]


def fetch():
    d = tempfile.mkdtemp()
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/JLZml/credit-scoring-data-sets", d],
                   check=True, capture_output=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    outer = zipfile.ZipFile(os.path.join(d, "2. PAKDD 2009 Data Mining Competition", "PAKDD 2010.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("PAKDD-2010 training data.zip")))
    path = os.path.join(d, "PAKDD2010_Modeling_Data.txt")
    open(path, "wb").write(inner.read("PAKDD2010_Modeling_Data.txt"))
    return path


def load(path):
    return pd.read_csv(path, sep="\t", header=None, names=NAMES, encoding="latin-1",
                       low_memory=False, na_values=["NULL", " "])


FOOTPRINT = ["FLAG_RESIDENCIAL_PHONE", "FLAG_EMAIL", "FLAG_VISA", "FLAG_MASTERCARD", "FLAG_DINERS",
             "FLAG_AMERICAN_EXPRESS", "FLAG_OTHER_CARDS", "QUANT_BANKING_ACCOUNTS", "COMPANY",
             "FLAG_PROFESSIONAL_PHONE"]                       # the fields behind the eight footprint records


def design(raw):
    """Named design matrix (missing values still NaN), outcome, group and data density."""
    df = raw[raw["SEX"].isin(["F", "M"])].reset_index(drop=True)
    y = df["TARGET"].astype(int).values
    g = (df["SEX"] == "F").astype(int).values
    yn = {c: (df[c] == "Y").astype(float) for c in YN}
    other_card = ((df["FLAG_DINERS"] + df["FLAG_AMERICAN_EXPRESS"] + df["FLAG_OTHER_CARDS"].fillna(0)) > 0)
    dens = (yn["FLAG_RESIDENCIAL_PHONE"] + df["FLAG_EMAIL"] + df["FLAG_VISA"] + df["FLAG_MASTERCARD"]
            + other_card.astype(int) + (df["QUANT_BANKING_ACCOUNTS"] > 0).astype(int)
            + yn["COMPANY"] + yn["FLAG_PROFESSIONAL_PHONE"]).values
    X = df[NUMERIC].astype(float).copy()
    for c in YN:
        X[c] = yn[c]
    X = pd.concat([X, pd.get_dummies(df[CATEG].fillna("missing"), dtype=float)], axis=1)
    return df, X, y, g, dens


def cols(X, names):
    """Columns of X that belong to the given raw variables (one-hot dummies included)."""
    return [c for c in X.columns if any(c == p or c.startswith(p + "_") for p in names)]


def prepare(raw):
    df = raw[raw["SEX"].isin(["F", "M"])].reset_index(drop=True)
    y = df["TARGET"].astype(int).values
    g = (df["SEX"] == "F").astype(int).values                         # 1 = woman
    yn = {c: (df[c] == "Y").astype(float) for c in YN}
    other_card = ((df["FLAG_DINERS"] + df["FLAG_AMERICAN_EXPRESS"] + df["FLAG_OTHER_CARDS"].fillna(0)) > 0)
    dens = (yn["FLAG_RESIDENCIAL_PHONE"] + df["FLAG_EMAIL"] + df["FLAG_VISA"] + df["FLAG_MASTERCARD"]
            + other_card.astype(int) + (df["QUANT_BANKING_ACCOUNTS"] > 0).astype(int)
            + yn["COMPANY"] + yn["FLAG_PROFESSIONAL_PHONE"]).values

    X = df[NUMERIC].astype(float).copy()
    for c in YN:
        X[c] = yn[c]
    X = pd.concat([X, pd.get_dummies(df[CATEG].fillna("missing"), dtype=float)], axis=1)
    prot_cols = [c for c in X.columns if any(c == p or c.startswith(p + "_") for p in PROTECTED)]

    base = X.fillna(0.0)                                             # zero/missing conflated
    nosex = X.drop(columns=[c for c in X.columns if c.startswith("SEX_")]).fillna(0.0)
    abl = X.drop(columns=prot_cols).fillna(0.0)
    q = X.drop(columns=prot_cols).copy()                             # AD-3: NaN kept as missing
    for c in WITH_MISSING:
        q[c + "_missing"] = X[c].isna().astype(float)
    q["income_per_member"] = (df["PERSONAL_MONTHLY_INCOME"] + df["OTHER_INCOMES"]) / (1 + df["QUANT_DEPENDANTS"])
    clean = lambda D: D.set_axis([f"f{i}" for i in range(D.shape[1])], axis=1)
    return clean(base), clean(nosex), clean(abl), clean(q), y, g, dens


class F64(BaseEstimator, ClassifierMixin):
    def __init__(self, m=None):
        self.m = m
    def fit(self, X, y):
        self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        return self.m.predict_proba(X).astype(np.float64)


def mdl(seed):
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=seed, verbosity=0, n_jobs=4)


def partial_corr(a, b, y):
    res = lambda v: v - np.poly1d(np.polyfit(y, v, 1))(y)
    return float(np.corrcoef(res(a.astype(float)), res(b.astype(float)))[0, 1])


def oof_seed(models, y, g, s, rr):
    n = len(y); P = {k: np.zeros(n) for k in models}; R = {k: np.zeros(n, bool) for k in models}
    reo = np.zeros(n, bool)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(models["base"], y):
        for k, X in models.items():
            m = mdl(s).fit(X.iloc[tr], y[tr])
            P[k][te] = m.predict_proba(X.iloc[te])[:, 1]
            R[k][te] = P[k][te] >= np.quantile(m.predict_proba(X.iloc[tr])[:, 1], 1 - rr)
            if k == "base":
                to = ThresholdOptimizer(estimator=F64(m).fit(None, None), constraints="equalized_odds",
                                        prefit=True, predict_method="predict_proba")
                to.fit(X.iloc[tr].to_numpy(float), y[tr], sensitive_features=g[tr])
                reo[te] = to.predict(X.iloc[te].to_numpy(float), sensitive_features=g[te], random_state=s).astype(bool)
    return P, R, reo


def metrics(y, g, d, P, R, reo):
    gap = lambda r: 100 * (r[g == 1].mean() - r[g == 0].mean())
    out = {}
    for k in P:
        out[f"auc_{k}"] = roc_auc_score(y, P[k]); out[f"decauc_{k}"] = roc_auc_score(y, R[k])
        out[f"rej_{k}"] = R[k].mean(); out[f"gap_{k}_pp"] = gap(R[k])
        out[f"eri4_{k}"] = partial_corr(d, P[k], y)
    out["decauc_eo"] = roc_auc_score(y, reo); out["rej_eo"] = reo.mean(); out["gap_eo_pp"] = gap(reo)
    out["auc_diff"] = out["auc_qrgf"] - out["auc_base"]
    return out


def run(raw, seeds=10, rr=0.26, n_boot=1000):
    base, nosex, abl, q, y, g, d = prepare(raw)
    models = {"base": base, "nosex": nosex, "abl": abl, "qrgf": q}
    rows, Ps, Rs, Es = [], [], [], []
    for s in range(seeds):
        P, R, reo = oof_seed(models, y, g, s, rr)
        rows.append(dict(seed=s, **metrics(y, g, d, P, R, reo))); Ps.append(P); Rs.append(R); Es.append(reo)
        print(f"seed {s}: AUC base {rows[-1]['auc_base']:.4f} qrgf {rows[-1]['auc_qrgf']:.4f}", flush=True)
    Pm = {k: np.mean([p[k] for p in Ps], 0) for k in models}
    Rm = {k: np.mean([r[k] for r in Rs], 0) >= 0.5 for k in models}
    Em = np.mean(Es, 0) >= 0.5
    point = metrics(y, g, d, Pm, Rm, Em)
    rng = np.random.default_rng(2010); boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(metrics(y[i], g[i], d[i], {k: v[i] for k, v in Pm.items()}, {k: v[i] for k, v in Rm.items()}, Em[i]))
    Bt = pd.DataFrame(boots)
    res = {k: {"mean": float(point[k]), "lo": float(Bt[k].quantile(0.025)), "hi": float(Bt[k].quantile(0.975))}
           for k in point}
    Rdf = pd.DataFrame(rows); diff = Rdf.auc_qrgf - Rdf.auc_base
    res["auc_diff"].update(wilcoxon_p_across_seeds=float(stats.wilcoxon(diff).pvalue),
                           qrgf_higher_seeds=int((diff > 0).sum()), seeds=seeds)
    fd, md = y[g == 1].mean(), y[g == 0].mean()
    se = np.sqrt(fd * (1 - fd) / (g == 1).sum() + md * (1 - md) / (g == 0).sum())
    res["default_gap_F_minus_M_pp"] = {"mean": 100 * (fd - md), "lo": 100 * (fd - md - 1.96 * se), "hi": 100 * (fd - md + 1.96 * se)}
    mw = stats.mannwhitneyu(d[g == 1], d[g == 0])
    res["density"] = {"female_mean": float(d[g == 1].mean()), "male_mean": float(d[g == 0].mean()),
                      "diff_F_minus_M": float(d[g == 1].mean() - d[g == 0].mean()), "p_mannwhitney": float(mw.pvalue),
                      "thin_share_female": float((d[g == 1] <= 2).mean()), "thin_share_male": float((d[g == 0] <= 2).mean())}
    res["default_by_density"] = {int(k): float(v) for k, v in pd.Series(y).groupby(d).mean().items()}
    res["n"] = int(len(y)); res["n_female"] = int(g.sum()); res["n_excluded_sex_unknown"] = int(len(raw) - len(y))
    res["bad_rate"] = float(y.mean()); res["reject_rate_target"] = rr
    return Rdf, res


def latex(o):
    ci = lambda k, f: f"{o[k]['mean']:{f}} [{o[k]['lo']:{f}}, {o[k]['hi']:{f}}]"
    zero = lambda k: "excludes" if (o[k]["lo"] > 0 or o[k]["hi"] < 0) else "includes"
    p = o["auc_diff"]["wilcoxon_p_across_seeds"]; dn = o["density"]
    m = {"BrAUCnosex": ci("auc_nosex", ".3f"), "BrGapNosex": ci("gap_nosex_pp", ".1f"),
         "BrDecAUCnosex": ci("decauc_nosex", ".3f"), "BrGapNosexZero": zero("gap_nosex_pp"),
         "BrAUCbase": ci("auc_base", ".3f"), "BrAUCabl": ci("auc_abl", ".3f"), "BrAUCqrgf": ci("auc_qrgf", ".3f"),
         "BrDecAUCbase": ci("decauc_base", ".3f"), "BrDecAUCabl": ci("decauc_abl", ".3f"),
         "BrDecAUCqrgf": ci("decauc_qrgf", ".3f"), "BrDecAUCeo": ci("decauc_eo", ".3f"),
         "BrGapBase": ci("gap_base_pp", ".1f"), "BrGapAbl": ci("gap_abl_pp", ".1f"),
         "BrGapQrgf": ci("gap_qrgf_pp", ".1f"), "BrGapEO": ci("gap_eo_pp", ".1f"),
         "BrAUCdiff": f"{o['auc_diff']['mean']:+.4f} [{o['auc_diff']['lo']:+.4f}, {o['auc_diff']['hi']:+.4f}]",
         "BrAUCdiffZero": zero("auc_diff"), "BrHigherSeeds": f"{o['auc_diff']['qrgf_higher_seeds']} of {o['auc_diff']['seeds']}",
         "BrWilcoxonP": f"{p:.3f}" if p >= 0.001 else "<0.001",
         "BrDefaultGap": ci("default_gap_F_minus_M_pp", ".1f"),
         "BrDensF": f"{dn['female_mean']:.2f}", "BrDensM": f"{dn['male_mean']:.2f}",
         "BrDensP": f"{dn['p_mannwhitney']:.3f}" if dn['p_mannwhitney'] >= 0.001 else "<0.001",
         "BrThinF": f"{100 * dn['thin_share_female']:.1f}", "BrThinM": f"{100 * dn['thin_share_male']:.1f}",
         "BrERIfourBase": ci("eri4_base", ".3f"), "BrERIfourQrgf": ci("eri4_qrgf", ".3f"),
         "BrRejEO": f"{100 * o['rej_eo']['mean']:.1f}",
         "BrGapBaseZero": zero("gap_base_pp"), "BrGapAblZero": zero("gap_abl_pp"),
         "BrGapQrgfZero": zero("gap_qrgf_pp"), "BrGapEOZero": zero("gap_eo_pp"),
         "BrN": f"{o['n']:,}".replace(",", "{,}"), "BrNf": f"{o['n_female']:,}".replace(",", "{,}"),
         "BrNx": str(o["n_excluded_sex_unknown"]),
         "BrDefLow": f"{100 * o['default_by_density'][1]:.1f}",      # one record
         "BrDefHigh": f"{100 * o['default_by_density'][3]:.1f}"}     # three records (the median)
    lines = ["% Written by code/brazil_audit.py -- do not edit by hand."]
    lines += [f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    lines.append("\\renewcommand{\\BrComputed}{1}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    path = fetch() if a.fetch else a.path
    if not path:
        sys.exit("Give the PAKDD2010_Modeling_Data.txt path or --fetch")
    R, res = run(load(path), seeds=a.seeds)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    R.to_csv(os.path.join(ROOT, "results", "brazil_audit_seeds.csv"), index=False)
    json.dump(res, open(os.path.join(ROOT, "results", "brazil_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "brazil_results.tex"), "w").write(latex(res))
    print(json.dumps(res, indent=1))
