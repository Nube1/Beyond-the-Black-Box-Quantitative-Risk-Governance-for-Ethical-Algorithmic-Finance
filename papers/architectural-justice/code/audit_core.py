"""audit_core.py -- the shared audit engine used for every real-data audit in Section 7.

For one dataset it fits several model variants with the same protocol:
  * 10 seeds (or fewer for very large data) of stratified 5-fold CV; every applicant is
    scored once per seed out of fold; predictions are averaged over seeds;
  * a cut-off set on the training folds rejects a share equal to the dataset's bad rate;
  * Equalized Odds: group-specific thresholds on the baseline score (fairlearn ThresholdOptimizer);
  * 95% intervals: percentile bootstrap over applicants on the seed-averaged predictions.

Every variant is given as a feature matrix; variant 'base' must exist.
Outputs per dataset: results/<name>_results.json, results/<name>_audit_seeds.csv,
results/<name>_oof.csv.gz (seed-averaged predictions, for the figures).
"""
import json, os
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from fairlearn.postprocessing import ThresholdOptimizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class F64(BaseEstimator, ClassifierMixin):
    """Pass-through wrapper so fairlearn receives float64 probabilities."""
    def __init__(self, m=None):
        self.m = m
    def fit(self, X, y):
        self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        return self.m.predict_proba(X).astype(np.float64)


def model(seed, n):
    depth = 3 if n < 5000 else 4
    return xgb.XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=seed,
                             verbosity=0, n_jobs=4)


def clean(D):
    return D.set_axis([f"f{i}" for i in range(D.shape[1])], axis=1)  # xgboost rejects '[', ']' and '<'


def partial_corr(a, b, y):
    res = lambda v: v - np.poly1d(np.polyfit(y, v, 1))(y)
    return float(np.corrcoef(res(np.asarray(a, float)), res(np.asarray(b, float)))[0, 1])


def oof_seed(variants, y, g, seed, rr):
    n = len(y)
    P = {k: np.zeros(n) for k in variants}; R = {k: np.zeros(n, bool) for k in variants}
    reo = np.zeros(n, bool)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y):
        for k, X in variants.items():
            m = model(seed, n).fit(X.iloc[tr], y[tr])
            P[k][te] = m.predict_proba(X.iloc[te])[:, 1]
            R[k][te] = P[k][te] >= np.quantile(m.predict_proba(X.iloc[tr])[:, 1], 1 - rr)
            if k == "base":
                to = ThresholdOptimizer(estimator=F64(m).fit(None, None), constraints="equalized_odds",
                                        prefit=True, predict_method="predict_proba")
                to.fit(X.iloc[tr].to_numpy(float), y[tr], sensitive_features=g[tr])
                reo[te] = to.predict(X.iloc[te].to_numpy(float), sensitive_features=g[te],
                                     random_state=seed).astype(bool)
    return P, R, reo


def metrics(y, g, d, P, R, reo):
    gap = lambda r: 100 * (r[g == 1].mean() - r[g == 0].mean())
    out = {}
    for k in P:
        out[f"auc_{k}"] = roc_auc_score(y, P[k]); out[f"decauc_{k}"] = roc_auc_score(y, R[k])
        out[f"rej_{k}"] = R[k].mean(); out[f"gap_{k}_pp"] = gap(R[k])
        out[f"eri4_{k}"] = partial_corr(d, P[k], y)
        if k != "base":
            out[f"aucdiff_{k}"] = out[f"auc_{k}"] - out["auc_base"]
    out["decauc_eo"] = roc_auc_score(y, reo); out["rej_eo"] = reo.mean(); out["gap_eo_pp"] = gap(reo)
    return out


def run(name, variants, y, g, d, seeds=10, n_boot=1000, meta=None):
    y = np.asarray(y, int); g = np.asarray(g, int); d = np.asarray(d, float)
    variants = {k: clean(v.reset_index(drop=True)) for k, v in variants.items()}
    rr = float(y.mean())
    rows, Ps, Rs, Es = [], [], [], []
    for s in range(seeds):
        P, R, reo = oof_seed(variants, y, g, s, rr)
        rows.append(dict(seed=s, **metrics(y, g, d, P, R, reo))); Ps.append(P); Rs.append(R); Es.append(reo)
        print(f"[{name}] seed {s}: " + ", ".join(f"{k} {rows[-1]['auc_' + k]:.4f}" for k in variants), flush=True)
    Pm = {k: np.mean([p[k] for p in Ps], 0) for k in variants}
    Rm = {k: np.mean([r[k] for r in Rs], 0) >= 0.5 for k in variants}
    Em = np.mean(Es, 0) >= 0.5
    point = metrics(y, g, d, Pm, Rm, Em)
    rng = np.random.default_rng(2026); boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(metrics(y[i], g[i], d[i], {k: v[i] for k, v in Pm.items()},
                             {k: v[i] for k, v in Rm.items()}, Em[i]))
    Bt = pd.DataFrame(boots)
    res = {k: {"mean": float(point[k]), "lo": float(Bt[k].quantile(0.025)), "hi": float(Bt[k].quantile(0.975))}
           for k in point}
    Rdf = pd.DataFrame(rows)
    for k in variants:
        if k != "base":
            diff = Rdf[f"auc_{k}"] - Rdf["auc_base"]
            res[f"aucdiff_{k}"].update(higher_seeds=int((diff > 0).sum()), seeds=seeds,
                                       wilcoxon_p_across_seeds=float(stats.wilcoxon(diff).pvalue) if seeds > 5 and diff.abs().sum() > 0 else None)
    fd, md = y[g == 1].mean(), y[g == 0].mean()
    se = np.sqrt(fd * (1 - fd) / (g == 1).sum() + md * (1 - md) / (g == 0).sum())
    res["default_gap_pp"] = {"mean": 100 * (fd - md), "lo": 100 * (fd - md - 1.96 * se), "hi": 100 * (fd - md + 1.96 * se)}
    mw = stats.mannwhitneyu(d[g == 1], d[g == 0])
    dmax = d.max()
    res["density"] = {"group_mean": float(d[g == 1].mean()), "rest_mean": float(d[g == 0].mean()),
                      "max": float(dmax), "diff_std": float((d[g == 1].mean() - d[g == 0].mean()) / d.std()),
                      "p_mannwhitney": float(mw.pvalue)}
    dq = pd.Series(d).rank(pct=True)
    res["default_by_density_quintile"] = {int(k): float(v) for k, v in
                                          pd.Series(y).groupby(np.ceil(dq * 5).clip(1, 5)).mean().items()}
    res["meta"] = dict(meta or {}, n=int(len(y)), n_group=int(g.sum()), bad_rate=rr, seeds=seeds, n_boot=n_boot,
                       variants=list(variants))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    Rdf.to_csv(os.path.join(ROOT, "results", f"{name}_audit_seeds.csv"), index=False)
    json.dump(res, open(os.path.join(ROOT, "results", f"{name}_results.json"), "w"), indent=1)
    oof = pd.DataFrame({"y": y, "g": g, "d": d, **{f"p_{k}": v for k, v in Pm.items()},
                        **{f"r_{k}": v.astype(int) for k, v in Rm.items()}, "r_eo": Em.astype(int)})
    oof.to_csv(os.path.join(ROOT, "results", f"{name}_oof.csv.gz"), index=False)
    return res
