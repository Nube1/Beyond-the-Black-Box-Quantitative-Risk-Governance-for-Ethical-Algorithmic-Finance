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

Exact edit. The model is the sex-blind gradient-boosted model of the main audit. Its inputs for the
footprint are the raw fields FLAG_RESIDENCIAL_PHONE, COMPANY and FLAG_PROFESSIONAL_PHONE (Y=1, N=0),
FLAG_EMAIL, FLAG_VISA, FLAG_MASTERCARD, FLAG_DINERS, FLAG_AMERICAN_EXPRESS, FLAG_OTHER_CARDS (0/1)
and QUANT_BANKING_ACCOUNTS (count), with missing values set to 0. No input of the model is derived
from these fields (no density count, area code or indicator), so setting them to 0 is the complete
edit. Score scale: the model's output in [0, 1] (reported x100) and its log-odds; we do not claim
that the output is a calibrated probability.

Support. For each edited file, the eight-record footprint pattern after the edit is compared with
the patterns observed in the original data; the edit is 'supported' if at least 30 original files
have that pattern. Results are repeated on the supported subset. Transitions are reported in both
directions: accepted-to-rejected and rejected-to-accepted (each the share of holders, averaged over
seeds).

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
    L = {k: np.zeros((seeds, n)) for k in edits}; AR = {k: np.zeros((seeds, n)) for k in edits}
    RA = {k: np.zeros((seeds, n)) for k in edits}
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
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
                L[k][s, te] = logit(f1) - logit(f0)
                AR[k][s, te] = ((f0 < kappa) & (f1 >= kappa)).astype(float)    # accepted -> rejected
                RA[k][s, te] = ((f0 >= kappa) & (f1 < kappa)).astype(float)    # rejected -> accepted
        print(f"[score_sensitivity] seed {s} done", flush=True)
    mean = lambda D: {k: D[k].mean(0) for k in edits}
    return mean(S), mean(F), X, mean(L), mean(AR), mean(RA)


def pattern(X):
    """Eight-record footprint pattern (presence of each record) as a string key per file."""
    cols = np.array([holds(X, RECORDS[k]) for k in RECORDS]).T.astype(int)
    return np.array(["".join(map(str, r)) for r in cols])


def summarise(Sm, Fm, X, g, Lm, ARm, RAm, n_boot=1000, seed=2026, min_support=30):
    out = {}; rng = np.random.default_rng(seed)
    pat = pattern(X); counts = pd.Series(pat).value_counts()
    keys = list(RECORDS)
    for k in Sm:
        fields = sum(RECORDS.values(), []) if k == "all" else RECORDS[k]
        h = holds(X, fields)
        drop = keys if k == "all" else [k]
        edited = np.array(["".join("0" if keys[i] in drop else c for i, c in enumerate(p)) for p in pat])
        support = pd.Series(edited).map(counts).fillna(0).values
        res_k = {"n_holders": int(h.sum()), "share_women_holders": float(g[h].mean())}
        for sub, mask in (("", h), ("_supported", h & (support >= min_support))):
            s_, f_, l_, ar_, ra_, gg = Sm[k][mask], Fm[k][mask], Lm[k][mask], ARm[k][mask], RAm[k][mask], g[mask]
            res_k["n" + sub] = int(mask.sum())
            if mask.sum() < 30:
                continue
            stat = lambda s_, f_, l_, ar_, ra_, gg: dict(
                theta=100 * s_.mean(), theta_women=100 * s_[gg == 1].mean(), theta_men=100 * s_[gg == 0].mean(),
                logit=l_.mean(), flip=100 * f_.mean(), acc_to_rej=100 * ar_.mean(), rej_to_acc=100 * ra_.mean())
            pt = stat(s_, f_, l_, ar_, ra_, gg); B = []
            for _ in range(n_boot):
                i = rng.integers(0, len(s_), len(s_)); B.append(stat(s_[i], f_[i], l_[i], ar_[i], ra_[i], gg[i]))
            B = pd.DataFrame(B)
            for q, v in pt.items():
                res_k[q + sub] = dict(mean=float(v), lo=float(B[q].quantile(0.025)), hi=float(B[q].quantile(0.975)))
        res_k["share_supported"] = float((support[h] >= min_support).mean())
        out[k] = res_k
    return out


def latex(res):
    f = lambda v: f"{v['mean']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]"
    f2 = lambda v: f"{v['mean']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
    n = lambda x: f"{x:,}".replace(",", "{,}")
    tag = {"homephone": "Home", "email": "Email", "visa": "Visa", "mastercard": "Master", "othercard": "Other",
           "bank": "Bank", "company": "Company", "workphone": "Work", "all": "All"}
    m = {}
    for k, t in tag.items():
        r = res[k]
        m[f"Ss{t}N"] = n(r["n_holders"]); m[f"Ss{t}Theta"] = f(r["theta"]); m[f"Ss{t}Flip"] = f(r["flip"])
        m[f"Ss{t}ThetaW"] = f"{r['theta_women']['mean']:.1f}"; m[f"Ss{t}ThetaM"] = f"{r['theta_men']['mean']:.1f}"
        m[f"Ss{t}Logit"] = f2(r["logit"]); m[f"Ss{t}AR"] = f(r["acc_to_rej"]); m[f"Ss{t}RA"] = f(r["rej_to_acc"])
        m[f"Ss{t}Supp"] = f"{100 * r['share_supported']:.0f}"; m[f"Ss{t}NSupp"] = n(r["n_supported"])
        if "theta_supported" in r:
            m[f"Ss{t}ThetaS"] = f(r["theta_supported"]); m[f"Ss{t}ARS"] = f(r["acc_to_rej_supported"])
            m[f"Ss{t}RAS"] = f(r["rej_to_acc_supported"])
    return "% Written by code/score_sensitivity.py -- do not edit by hand.\n" + \
        "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    df, X, y, g, d = ba.design(bab.load(a.data_dir))
    Sm, Fm, Xs, Lm, ARm, RAm = run(X, y, g, a.seeds)
    res = summarise(Sm, Fm, Xs, g, Lm, ARm, RAm)
    json.dump(res, open(os.path.join(ROOT, "results", "score_sensitivity.json"), "w"), indent=1)
    open(os.path.join(ROOT, "paper", "score_sensitivity_results.tex"), "w").write(latex(res))
    for k, r in res.items():
        print(k, r["n_holders"], "supported", round(r["share_supported"], 3),
              {q: round(r[q]["mean"], 2) for q in ("theta", "logit", "acc_to_rej", "rej_to_acc") if q in r},
              {q: round(r[q]["mean"], 2) for q in ("theta_supported", "acc_to_rej_supported", "rej_to_acc_supported") if q in r})
