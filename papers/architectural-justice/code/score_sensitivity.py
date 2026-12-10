"""score_sensitivity.py -- how does a fixed fitted score respond when a record is withheld?

For a fitted default score f (higher = riskier) and a set of records J, T_J(x) is the same file
with the records in J made unavailable. In the Brazilian data every footprint field is a 0/1 flag
or a count whose absence is coded 0 (missing values are also set to 0 in the sex-blind model), so
T_J sets the fields behind each record in J to 0. Then

    S_J(x) = f(T_J(x)) - f(x),        theta_J = E[S_J(X) | X holds every record in J],

and the decision change is 1{f(T_J x) > kappa} - 1{f(x) > kappa}. The model is NOT refitted:
this is score sensitivity, not the feature-removal question of brazil_ablation.py.

Protocol: the sex-blind Brazilian model of the main audit (sex removed, missing set to 0),
stratified 5-fold cross-validation x 5 seeds; each fold's model is applied to its held-out
applicants before and after the edit; kappa is that fold's training-score quantile that rejects
the dataset's bad rate. S and the decision change are averaged over seeds for each applicant,
and 95% intervals come from a bootstrap over applicants (scores held fixed).

Records (J): each of the eight footprint records singly, and 'all' (every record the file holds).

Usage: python code/score_sensitivity.py --data-dir path/to/credit-scoring-data-sets [--seeds 5]
Outputs: results/score_sensitivity.json, paper/score_sensitivity_results.tex
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_core as core
import brazil_ablation as bab
import brazil_audit as ba

ROOT = core.ROOT
RECORDS = {"homephone": ["FLAG_RESIDENCIAL_PHONE"], "email": ["FLAG_EMAIL"], "visa": ["FLAG_VISA"],
           "mastercard": ["FLAG_MASTERCARD"], "othercard": ["FLAG_DINERS", "FLAG_AMERICAN_EXPRESS", "FLAG_OTHER_CARDS"],
           "bank": ["QUANT_BANKING_ACCOUNTS"], "company": ["COMPANY"], "workphone": ["FLAG_PROFESSIONAL_PHONE"]}


def holds(X, fields):
    return (X[fields].fillna(0) > 0).any(axis=1).values


def run(X, y, g, seeds):
    X = X.drop(columns=ba.cols(X, ["SEX"])).fillna(0.0).reset_index(drop=True)
    names = list(X.columns); Xc = core.clean(X)
    edits = dict(RECORDS); edits["all"] = sum(RECORDS.values(), [])
    idx = {k: [names.index(c) for c in v] for k, v in edits.items()}
    rr = float(y.mean()); n = len(y)
    S = {k: np.zeros((seeds, n)) for k in edits}; F = {k: np.zeros((seeds, n)) for k in edits}
    for s in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(n), y):
            m = core.model(s, n).fit(Xc.iloc[tr], y[tr])
            kappa = np.quantile(m.predict_proba(Xc.iloc[tr])[:, 1], 1 - rr)
            A = Xc.iloc[te].to_numpy(float); f0 = m.predict_proba(A)[:, 1]
            for k, cols in idx.items():
                B = A.copy(); B[:, cols] = 0.0
                f1 = m.predict_proba(B)[:, 1]
                S[k][s, te] = f1 - f0
                F[k][s, te] = (f1 >= kappa).astype(float) - (f0 >= kappa).astype(float)
        print(f"[score_sensitivity] seed {s} done", flush=True)
    return {k: S[k].mean(0) for k in edits}, {k: F[k].mean(0) for k in edits}, X


def summarise(Sm, Fm, X, g, n_boot=1000, seed=2026):
    out = {}; rng = np.random.default_rng(seed)
    for k in Sm:
        fields = sum(RECORDS.values(), []) if k == "all" else RECORDS[k]
        h = holds(X, fields)
        s, f, gg = Sm[k][h], Fm[k][h], g[h]
        stat = lambda s, f, gg: dict(theta=100 * s.mean(), theta_women=100 * s[gg == 1].mean(), theta_men=100 * s[gg == 0].mean(),
                                     flip=100 * f.mean(), flip_women=100 * f[gg == 1].mean(), flip_men=100 * f[gg == 0].mean())
        pt = stat(s, f, gg); B = []
        for _ in range(n_boot):
            i = rng.integers(0, len(s), len(s)); B.append(stat(s[i], f[i], gg[i]))
        B = pd.DataFrame(B)
        out[k] = {"n_holders": int(h.sum()), "share_women_holders": float(gg.mean()),
                  **{q: dict(mean=float(v), lo=float(B[q].quantile(0.025)), hi=float(B[q].quantile(0.975))) for q, v in pt.items()}}
    return out


def latex(res):
    f = lambda v: f"{v['mean']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]"
    tag = {"homephone": "Home", "email": "Email", "visa": "Visa", "mastercard": "Master", "othercard": "Other",
           "bank": "Bank", "company": "Company", "workphone": "Work", "all": "All"}
    m = {}
    for k, t in tag.items():
        r = res[k]
        m[f"Ss{t}N"] = f"{r['n_holders']:,}".replace(",", "{,}")
        m[f"Ss{t}Theta"] = f(r["theta"]); m[f"Ss{t}Flip"] = f(r["flip"])
        m[f"Ss{t}ThetaW"] = f"{r['theta_women']['mean']:.1f}"; m[f"Ss{t}ThetaM"] = f"{r['theta_men']['mean']:.1f}"
    return "% Written by code/score_sensitivity.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    df, X, y, g, d = ba.design(bab.load(a.data_dir))
    Sm, Fm, Xs = run(X, y, g, a.seeds)
    res = summarise(Sm, Fm, Xs, g)
    json.dump(res, open(os.path.join(ROOT, "results", "score_sensitivity.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "score_sensitivity_results.tex"), "w").write(latex(res))
    for k, r in res.items():
        print(k, r["n_holders"], {q: round(r[q]["mean"], 2) for q in ("theta", "theta_women", "theta_men", "flip")})
