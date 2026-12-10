"""german_audit.py -- the Section 7 audit design applied to a real credit dataset: the
Statlog German Credit data (1,000 applicants, 300 rated bad), as shipped in the scorecardpy
package on PyPI (scorecardpy/data/germancredit.csv).

Usage
  python code/german_audit.py --fetch          # pip-download the scorecardpy source and read its CSV
  python code/german_audit.py path/to/germancredit.csv

Design (same as taiwan_audit.py, adapted to the variables available):
  * protected group: applicants younger than 25. Sex is NOT used: in this data sex cannot be
    recovered from personal_status_and_sex (Groemping 2019, South German Credit report), and
    the commonly used 'female' categories are miscoded
  * data density d_i = number of observed financial records among: checking account held,
    savings known, property known, telephone registered, any previous credit
  * baseline: gradient boosting on every variable, including sex, age and foreign-worker status
  * QRGF: drops sex, age and foreign-worker status (AD-1 analogue: no proxy attributes),
    keeps 'no account' / 'unknown' as explicit categories (AD-3: absent is not zero), and adds
    the monthly repayment burden credit_amount / duration (AD-3: amount normalised by term)
  * Equalized Odds: group-specific thresholds on the baseline score (fairlearn ThresholdOptimizer)
  * 10 seeds of stratified 5-fold CV; every applicant is scored once per seed out of fold, and
    every metric is computed on the pooled out-of-fold predictions of that seed
  * cut-off set on training folds for a 30% rejection rate (the bad rate)
  * 95% intervals: percentile bootstrap over applicants (2,000 resamples) on seed-averaged
    out-of-fold predictions, so they reflect sampling variation, not only split variation

Outputs: results/german_audit_seeds.csv, results/german_results.json, paper/german_results.tex
"""
import argparse, glob, json, os, subprocess, sys, tarfile, tempfile
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from fairlearn.postprocessing import ThresholdOptimizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTECTED = ["personal_status_and_sex", "age_in_years", "foreign_worker"]


def fetch():
    d = tempfile.mkdtemp()
    subprocess.run([sys.executable, "-m", "pip", "download", "scorecardpy==0.1.9.7", "--no-deps",
                    "--no-binary", ":all:", "-d", d], check=True, capture_output=True)
    tgz = glob.glob(os.path.join(d, "*.tar.gz"))[0]
    with tarfile.open(tgz) as t:
        m = [x for x in t.getmembers() if x.name.endswith("data/germancredit.csv")][0]
        t.extractall(d, members=[m], filter="data")
    return os.path.join(d, m.name)


def prepare(df):
    y = (df["creditability"] == "bad").astype(int).values
    g = (df["age_in_years"] < 25).astype(int).values          # 1 = under 25
    dens = ((df["status_of_existing_checking_account"] != "no checking account").astype(int)
            + (df["savings_account_and_bonds"] != "unknown/ no savings account").astype(int)
            + (df["property"] != "unknown / no property").astype(int)
            + (df["telephone"] != "none").astype(int)
            + (df["credit_history"] != "no credits taken/ all credits paid back duly").astype(int)).values
    X = df.drop(columns=["creditability"])
    base = pd.get_dummies(X, dtype=float)
    Xq = X.drop(columns=PROTECTED).copy()
    Xq["monthly_burden"] = Xq["credit_amount"] / Xq["duration_in_month"]
    qrgf = pd.get_dummies(Xq, dtype=float)
    abl = pd.get_dummies(X.drop(columns=PROTECTED), dtype=float)     # ablation: protected removed, no AD-3
    clean = lambda D: D.set_axis([f"f{i}" for i in range(D.shape[1])], axis=1)  # xgboost rejects '<' in names
    return clean(base), clean(qrgf), y, g, dens, clean(abl)


class F64(BaseEstimator, ClassifierMixin):
    def __init__(self, m=None):
        self.m = m
    def fit(self, X, y):
        self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        return self.m.predict_proba(X).astype(np.float64)


def mdl(seed):
    return xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=seed, verbosity=0)


def partial_corr(a, b, y):
    res = lambda v: v - np.poly1d(np.polyfit(y, v, 1))(y)
    return float(np.corrcoef(res(a.astype(float)), res(b.astype(float)))[0, 1])


def oof_seed(B, Q, y, g, s, reject_rate):
    n = len(y); pb = np.zeros(n); pq = np.zeros(n)
    rb = np.zeros(n, bool); rq = np.zeros(n, bool); reo = np.zeros(n, bool)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(B, y):
        mb = mdl(s).fit(B.iloc[tr], y[tr]); mq = mdl(s).fit(Q.iloc[tr], y[tr])
        pb[te] = mb.predict_proba(B.iloc[te])[:, 1]; pq[te] = mq.predict_proba(Q.iloc[te])[:, 1]
        rb[te] = pb[te] >= np.quantile(mb.predict_proba(B.iloc[tr])[:, 1], 1 - reject_rate)
        rq[te] = pq[te] >= np.quantile(mq.predict_proba(Q.iloc[tr])[:, 1], 1 - reject_rate)
        to = ThresholdOptimizer(estimator=F64(mb).fit(None, None), constraints="equalized_odds",
                                prefit=True, predict_method="predict_proba")
        to.fit(B.iloc[tr].to_numpy(float), y[tr], sensitive_features=g[tr])
        reo[te] = to.predict(B.iloc[te].to_numpy(float), sensitive_features=g[te], random_state=s).astype(bool)
    return pb, pq, rb, rq, reo


def metrics(y, g, dens, pb, pq, rb, rq, reo):
    gap = lambda r: 100 * (r[g == 1].mean() - r[g == 0].mean())
    return dict(auc_base=roc_auc_score(y, pb), auc_qrgf=roc_auc_score(y, pq),
                decauc_base=roc_auc_score(y, rb), decauc_qrgf=roc_auc_score(y, rq), decauc_eo=roc_auc_score(y, reo),
                rej_base=rb.mean(), rej_qrgf=rq.mean(), rej_eo=reo.mean(),
                gap_base_pp=gap(rb), gap_qrgf_pp=gap(rq), gap_eo_pp=gap(reo),
                eri4_base=partial_corr(dens, pb, y), eri4_qrgf=partial_corr(dens, pq, y))


def run(df, seeds=10, reject_rate=0.30, n_boot=2000):
    B, Q, y, g, dens, Ab = prepare(df)
    per_seed, P, PA = [], [], []
    for s in range(seeds):
        out = oof_seed(B, Q, y, g, s, reject_rate)
        P.append(out); per_seed.append(dict(seed=s, **metrics(y, g, dens, *out)))
        ab = oof_seed(B, Ab, y, g, s, reject_rate); PA.append((ab[1], ab[3]))
    R = pd.DataFrame(per_seed)
    # seed-averaged out-of-fold predictions; decisions are majority votes across seeds
    avg = [np.mean([p[i] for p in P], axis=0) for i in range(5)]
    pb, pq = avg[0], avg[1]; rb, rq, reo = (avg[2] >= 0.5), (avg[3] >= 0.5), (avg[4] >= 0.5)
    point = metrics(y, g, dens, pb, pq, rb, rq, reo)
    pa = np.mean([p[0] for p in PA], axis=0); ra = np.mean([p[1] for p in PA], axis=0) >= 0.5
    point["auc_abl"] = roc_auc_score(y, pa); point["gap_abl_pp"] = 100 * (ra[g == 1].mean() - ra[g == 0].mean())
    rng = np.random.default_rng(12345); boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max() or g[i].min() == g[i].max():
            continue
        m = metrics(y[i], g[i], dens[i], pb[i], pq[i], rb[i], rq[i], reo[i])
        m["auc_diff"] = m["auc_qrgf"] - m["auc_base"]
        m["auc_abl"] = roc_auc_score(y[i], pa[i]); gi = g[i]; r = ra[i]
        m["gap_abl_pp"] = 100 * (r[gi == 1].mean() - r[gi == 0].mean())
        boots.append(m)
    Bt = pd.DataFrame(boots)
    res = {k: {"mean": float(point[k]), "lo": float(Bt[k].quantile(0.025)), "hi": float(Bt[k].quantile(0.975))}
           for k in point}
    diff = R.auc_qrgf - R.auc_base
    res["auc_diff_qrgf_minus_base"] = {
        "mean": float(point["auc_qrgf"] - point["auc_base"]),
        "lo": float(Bt["auc_diff"].quantile(0.025)), "hi": float(Bt["auc_diff"].quantile(0.975)),
        "wilcoxon_p_across_seeds": float(stats.wilcoxon(diff).pvalue),
        "qrgf_higher_seeds": int((diff > 0).sum()), "seeds": seeds}
    fd, md = y[g == 1].mean(), y[g == 0].mean()
    se = np.sqrt(fd * (1 - fd) / (g == 1).sum() + md * (1 - md) / (g == 0).sum())
    res["default_gap_young_minus_older_pp"] = {"mean": 100 * (fd - md), "lo": 100 * (fd - md - 1.96 * se),
                                       "hi": 100 * (fd - md + 1.96 * se)}
    res["density_young_minus_older"] = {"mean": float(dens[g == 1].mean() - dens[g == 0].mean()),
                                "p_mannwhitney": float(stats.mannwhitneyu(dens[g == 1], dens[g == 0]).pvalue)}
    res["n"] = int(len(y)); res["n_young"] = int(g.sum()); res["bad_rate"] = float(y.mean())
    res["reject_rate_target"] = reject_rate
    return R, res


def latex(o):
    f3 = lambda v: f"{v:.3f}"; f1 = lambda v: f"{v:.1f}"
    ci3 = lambda k: f"{f3(o[k]['mean'])} [{f3(o[k]['lo'])}, {f3(o[k]['hi'])}]"
    ci1 = lambda k: f"{f1(o[k]['mean'])} [{f1(o[k]['lo'])}, {f1(o[k]['hi'])}]"
    zero = lambda k: "excludes" if (o[k]["lo"] > 0 or o[k]["hi"] < 0) else "includes"
    d = o["auc_diff_qrgf_minus_base"]; p = d["wilcoxon_p_across_seeds"]
    m = {"GeAUCbase": ci3("auc_base"), "GeAUCqrgf": ci3("auc_qrgf"),
         "GeDecAUCbase": ci3("decauc_base"), "GeDecAUCqrgf": ci3("decauc_qrgf"), "GeDecAUCeo": ci3("decauc_eo"),
         "GeGapBase": ci1("gap_base_pp"), "GeGapQrgf": ci1("gap_qrgf_pp"), "GeGapEO": ci1("gap_eo_pp"),
         "GeAUCdiff": f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]",
         "GeHigherSeeds": f"{d['qrgf_higher_seeds']} of {d['seeds']}",
         "GeWilcoxonP": f"{p:.3f}" if p >= 0.001 else "<0.001",
         "GeDefaultGap": ci1("default_gap_young_minus_older_pp"),
         "GeDensGap": f"{o['density_young_minus_older']['mean']:+.2f}",
         "GeDensP": f"{o['density_young_minus_older']['p_mannwhitney']:.3f}" if o['density_young_minus_older']['p_mannwhitney'] >= 0.001 else "<0.001",
         "GeERIfourBase": ci3("eri4_base"), "GeERIfourQrgf": ci3("eri4_qrgf"),
         "GeRejEO": f"{100 * o['rej_eo']['mean']:.1f}",
         "GeGapBaseZero": zero("gap_base_pp"), "GeGapQrgfZero": zero("gap_qrgf_pp"), "GeGapEOZero": zero("gap_eo_pp"),
         "GeAUCdiffZero": zero("auc_diff_qrgf_minus_base"),
         "GeAUCabl": ci3("auc_abl"), "GeGapAbl": ci1("gap_abl_pp"),
         "GeN": f"{o['n']:,}".replace(",", "{,}"), "GeNy": str(o["n_young"])}
    lines = ["% Written by code/german_audit.py -- do not edit by hand."]
    lines += [f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    lines.append("\\renewcommand{\\GeComputed}{1}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?"); ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    path = fetch() if a.fetch else a.path
    if not path:
        sys.exit("Give the CSV path or --fetch")
    R, res = run(pd.read_csv(path), seeds=a.seeds)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    R.to_csv(os.path.join(ROOT, "results", "german_audit_seeds.csv"), index=False)
    json.dump(res, open(os.path.join(ROOT, "results", "german_results.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "german_results.tex"), "w").write(latex(res))
    print(json.dumps(res, indent=1))
