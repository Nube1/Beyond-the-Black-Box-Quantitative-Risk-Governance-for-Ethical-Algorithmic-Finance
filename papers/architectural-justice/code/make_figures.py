"""make_figures.py -- draws Figures 1, 3, 4 and 5 of the paper from the audit outputs in results/.
Run after code/run_audits.py.  Figure 2 is drawn by code/proofs_verification.py (see paper/).

  fig1_double_discrimination.png  Brazil: footprint by sex, default by footprint, rejection by model
  fig3_eri_dashboard.png          Brazil: fixed-threshold ERI-1 against a CUSUM, simulated deployment
  fig4_cross_country.png          four countries: Stage 1, rejection gaps, accuracy cost
  fig5_density_default.png        four countries: default rate by data-density quintile
Also writes results/eri_simulation.json and paper/eri_results.tex (numbers quoted in Section 6.5).
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "paper", "figures", "paper1")
os.makedirs(OUT, exist_ok=True)

import figstyle as fs
fs.apply()

DATASETS = [("brazil", "Brazil", "women"), ("taiwan", "Taiwan", "women"),
            ("german", "Germany", "under 25"), ("usa", "United States", "under 30")]
VARIANTS = [("base", "Baseline"), ("dropgroup", "Group attribute removed"),
            ("noprot", "All protected removed"), ("qrgf", "QRGF (+ AD-3)"), ("eo", "Equalized Odds")]


def load(name):
    return json.load(open(os.path.join(RES, f"{name}_results.json"))), pd.read_csv(os.path.join(RES, f"{name}_oof.csv.gz"))


# ------------------------------------------------------------------ Figure 1: Brazil
def fig1():
    o, df = load("brazil")
    # Methods:
    # 1. Data: 49,935 historically approved PAKDD 2010 Brazilian card customers with known sex (women = group); the labelled data contain no rejected applicants.
    # 2. Panel a: share of each sex holding 0-8 of eight formal-footprint records.
    # 3. Panel b: realised bad rate by number of records, with Wilson 95% intervals; counts under 300 omitted.
    # 4. Panel c: rejection rate of women and men at a 26% overall rejection rate for each model
    #    (seed-averaged out-of-fold decisions), beside each sex's realised bad rate.
    fig, axs = plt.subplots(1, 3, figsize=(fs.FULL_W, 2.45), gridspec_kw=dict(wspace=0.7, width_ratios=[1, 1, 1.05]))
    ax = axs[0]; ks = np.arange(0, 9)
    for gv, off in ((0, -0.2), (1, 0.2)):
        st = fs.GROUP[gv]
        sh = [100 * (df.d[df.g == gv] == k).mean() for k in ks]
        ax.bar(ks + off, sh, width=0.4, color=st["color"] if gv == 1 else "white", edgecolor=st["color"],
               hatch=st["hatch"], lw=0.8, label=st["label"])
    ax.set_xlabel("Formal records held (of 8)"); ax.set_ylabel("Customers (%)")
    fs.title(ax, "a", "Women hold fewer records"); ax.set_ylim(0, 52); ax.legend(loc="upper right", handlelength=1.4); ax.set_xticks(ks)
    ax = axs[1]
    t = df.groupby("d").y.agg(["mean", "size"]); t = t[t["size"] >= 300]
    z = 1.96; n = t["size"]; p = t["mean"]
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lo, hi = c - h, c + h                                   # Wilson interval; the point is the observed rate
    ax.errorbar(t.index, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="o-", color=fs.BLACK, mfc="white", ms=4, lw=1.1, capsize=2, elinewidth=0.9)
    ax.axhline(100 * df.y.mean(), color=fs.GREY, lw=0.9, ls="--", label="All customers")
    ax.set_ylim(21.5, 36.8); ax.legend(loc="upper right", handlelength=1.6)
    ax.set_xlabel("Formal records held (of 8)"); ax.set_ylabel("Bad rate (%)")
    fs.title(ax, "b", "Thinnest files default more"); ax.set_xticks(t.index); ax.set_xlim(t.index.min() - 0.4, t.index.max() + 0.4)
    ax = axs[2]
    rows = [("Bad rate\n(observed)", df.y)] + [(lab, df[f"r_{k}"]) for k, lab in
            (("base", "Baseline"), ("dropgroup", "Sex\nremoved"), ("noprot", "Protected\nremoved"), ("qrgf", "QRGF"))]
    ys = np.arange(len(rows))[::-1]
    for yv, (lab, v) in zip(ys, rows):
        w, m = 100 * v[df.g == 1].mean(), 100 * v[df.g == 0].mean()
        ax.plot([m, w], [yv, yv], color=fs.LIGHT, lw=2, zorder=1, solid_capstyle="butt")
        for gv, x in ((0, m), (1, w)):
            st = fs.GROUP[gv]
            ax.plot([x], [yv], st["marker"], color=st["color"], mfc=st["mfc"], mew=1.2, ms=5.5, zorder=2)
    ax.axhline(ys[0] - 0.5, color=fs.GREY, lw=0.6, ls=":")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel("Rate (%)")
    fs.title(ax, "c", "Without sex, women rejected more")
    for gv in (1, 0):
        st = fs.GROUP[gv]
        ax.plot([], [], st["marker"], color=st["color"], mfc=st["mfc"], mew=1.2, ms=5.5, ls="none", label=st["label"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, handlelength=1); ax.margins(x=0.1, y=0.08)
    fig.savefig(os.path.join(OUT, "fig1_double_discrimination.png")); plt.close(fig)


# ------------------------------------------------------------------ Figure 3: ERI monitoring
def eri_sim(df, weeks=40, batch=600, drift_week=25, thin_share=0.5, reps=500, seed=7):
    """Weekly batches resampled from Brazilian applicants scored by the sex-blind model.
    From drift_week, half of each batch's women are drawn from women with <=2 records."""
    rng = np.random.default_rng(seed)
    r = df["r_dropgroup"].values.astype(float); g = df.g.values; d = df.d.values
    W = np.where(g == 1)[0]; M = np.where(g == 0)[0]; Wthin = W[d[W] <= 2]
    pw = len(W) / len(g)

    def gaps(drift, n_rep):
        out = np.zeros((n_rep, weeks))
        for i in range(n_rep):
            for t in range(weeks):
                nw = rng.binomial(batch, pw); nm = batch - nw
                if drift and t >= drift_week:
                    k = int(thin_share * nw)
                    wi = np.concatenate([rng.choice(Wthin, k), rng.choice(W, nw - k)])
                else:
                    wi = rng.choice(W, nw)
                out[i, t] = 100 * (r[wi].mean() - r[rng.choice(M, nm)].mean())
        return out
    base = gaps(False, reps); drift = gaps(True, reps)
    mu0, sd0 = base.mean(), base.std()
    k = 0.5 * sd0

    def cusum(x):
        s = np.zeros_like(x)
        for t in range(x.shape[1]):
            s[:, t] = np.maximum(0, (s[:, t - 1] if t else 0) + (x[:, t] - mu0) - k)
        return s
    # h calibrated on the 40-week horizon: chosen so that, with no drift, a share 1 - exp(-40/100) = 33% of
    # 40-week deployments raise a false alarm. This fixes the alarm probability within 40 weeks; the in-control
    # run length is estimated separately below (run_lengths).
    cb = cusum(base); hs = np.linspace(0.5 * sd0, 15 * sd0, 300)
    fa = np.array([(cb >= h).any(1).mean() for h in hs])
    target = 1 - np.exp(-weeks / 100)
    h = hs[np.argmin(np.abs(fa - target))]
    cd = cusum(drift)
    first = lambda s, th: np.array([np.argmax(row >= th) if (row >= th).any() else np.nan for row in s])
    fixed_fa_base = (base >= 5).any(1).mean()
    fixed_pre = (drift[:, :drift_week] >= 5).any(1).mean()
    fixed_post = (drift[:, drift_week:] >= 5).any(1).mean()
    cus_pre = (cd[:, :drift_week] >= h).any(1).mean()
    det = first(cd[:, drift_week:], h)
    # Deployments still under surveillance when the change begins (no CUSUM alarm in weeks 0..drift_week-1),
    # and, among them, the first alarm after the change within the remaining weeks. Delay counts the first
    # drift week as week 1.
    surv = cd[:, :drift_week].max(1) < h
    det_s = first(cd[surv, drift_week:], h)
    # Independent check of the in-control run length: weekly gaps with the same distribution as the resampled
    # batches (binomial counts of rejections among nw women and batch-nw men), CUSUM with the same k and h,
    # time to first alarm over a long horizon. Rejection decisions are 0/1, so this is exact in distribution.
    pW, pM = r[W].mean(), r[M].mean()
    rl = run_lengths(rng, batch, pw, pW, pM, mu0, k, h)
    res = dict(batch=batch, weeks=weeks, drift_week=drift_week, thin_share=thin_share, reps=reps,
               in_control_mean_gap_pp=float(mu0), in_control_sd_pp=float(sd0), cusum_k=float(k), cusum_h=float(h),
               calibration_target_alarm_within_weeks=float(target),
               calibration_achieved_alarm_within_weeks=float((cb >= h).any(1).mean()),
               gap_after_drift_pp=float(drift[:, drift_week:].mean()),
               fixed5_false_alarm_any_no_drift=float(fixed_fa_base), fixed5_alarm_before_drift=float(fixed_pre),
               fixed5_alarm_after_drift=float(fixed_post), cusum_false_alarm_before_drift=float(cus_pre),
               cusum_detect_share=float(np.isfinite(det).mean()), cusum_median_delay_weeks=float(np.nanmedian(det)),
               cusum_under_surveillance_at_change=int(surv.sum()),
               cusum_first_alarm_after_change=int(np.isfinite(det_s).sum()),
               cusum_first_alarm_share=float(np.isfinite(det_s).mean()),
               cusum_first_alarm_median_delay_weeks=float(np.nanmedian(det_s + 1)),
               cusum_delay_horizon_weeks=int(weeks - drift_week),
               incontrol_runs=int(rl["runs"]), incontrol_horizon_weeks=int(rl["horizon"]),
               incontrol_censored=int(rl["censored"]),
               incontrol_mean_run_length_weeks=float(rl["mean"]), incontrol_median_run_length_weeks=float(rl["median"]),
               incontrol_run_length_ci=[float(rl["lo"]), float(rl["hi"])],
               incontrol_alarm_within_weeks=float(rl["within"]))
    return res, base, drift, cd, h


def run_lengths(rng, batch, pw, pW, pM, mu0, k, h, runs=20000, horizon=3000, chunk=500):
    """Time to first in-control CUSUM alarm, simulated directly over a long horizon."""
    first = np.full(runs, np.inf); s = np.zeros(runs); alive = np.ones(runs, bool)
    t = 0
    while t < horizon and alive.any():
        n = min(chunk, horizon - t)
        nw = rng.binomial(batch, pw, size=(runs, n)); nm = batch - nw
        gw = rng.binomial(nw, pW) / np.maximum(nw, 1); gm = rng.binomial(nm, pM) / np.maximum(nm, 1)
        x = 100 * (gw - gm) - mu0 - k
        for j in range(n):
            s = np.maximum(0, s + x[:, j])
            hit = alive & (s >= h)
            first[hit] = t + j + 1; alive &= ~hit
        t += n
    fin = np.isfinite(first)
    rlv = np.where(fin, first, horizon)
    boot = [rng.choice(rlv, runs).mean() for _ in range(200)]
    return dict(runs=runs, horizon=horizon, censored=int((~fin).sum()), mean=rlv.mean(), median=np.median(rlv),
                lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), within=float((rlv <= 40).mean()))


def fig3():
    _, df = load("brazil")
    res, base, drift, cd, h = eri_sim(df)
    json.dump(res, open(os.path.join(RES, "eri_simulation.json"), "w"), indent=1)
    m = {"EriBatch": str(res["batch"]), "EriReps": str(res["reps"]), "EriMu": f"{res['in_control_mean_gap_pp']:.1f}",
         "EriSd": f"{res['in_control_sd_pp']:.1f}", "EriAfter": f"{res['gap_after_drift_pp']:.1f}",
         "EriFixedFA": f"{100 * res['fixed5_false_alarm_any_no_drift']:.0f}",
         "EriFixedPost": f"{100 * res['fixed5_alarm_after_drift']:.0f}",
         "EriCusumFA": f"{100 * res['cusum_false_alarm_before_drift']:.0f}",
         "EriCusumDet": f"{100 * res['cusum_detect_share']:.0f}", "EriDelay": f"{res['cusum_median_delay_weeks']:.0f}",
         "EriCalib": f"{100 * res['calibration_target_alarm_within_weeks']:.0f}",
         "EriCalibAch": f"{100 * res['calibration_achieved_alarm_within_weeks']:.1f}",
         "EriSurv": str(res["cusum_under_surveillance_at_change"]),
         "EriFirst": str(res["cusum_first_alarm_after_change"]),
         "EriFirstShare": f"{100 * res['cusum_first_alarm_share']:.1f}",
         "EriFirstDelay": f"{res['cusum_first_alarm_median_delay_weeks']:.0f}",
         "EriHorizon": str(res["cusum_delay_horizon_weeks"]),
         "EriRLRuns": f"{res['incontrol_runs']:,}".replace(",", "{,}"),
         "EriRLMean": f"{res['incontrol_mean_run_length_weeks']:.0f}",
         "EriRLLo": f"{res['incontrol_run_length_ci'][0]:.0f}", "EriRLHi": f"{res['incontrol_run_length_ci'][1]:.0f}",
         "EriRLMed": f"{res['incontrol_median_run_length_weeks']:.0f}",
         "EriRLWithin": f"{100 * res['incontrol_alarm_within_weeks']:.1f}"}
    open(os.path.join(ROOT, "paper", "eri_results.tex"), "w").write(
        "% Written by code/make_figures.py\n" + "".join(f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
        + "\\renewcommand{\\EriComputed}{1}\n")
    # Methods:
    # 1. Applicants: 49,935 Brazilian card applicants with the sex-blind model's out-of-fold decisions (26% rejected).
    # 2. Each simulated week resamples 600 applicants; from week 25 half of each batch's women are drawn from women with at most two records.
    # 3. ERI-1 is the women-minus-men rejection gap per week; 500 simulated deployments with and without drift.
    # 4. Panel a: one deployment with drift (the first with no CUSUM alarm before it), fixed 5-point threshold; panel b: one-sided CUSUM of the same series, decision interval h calibrated so that 33% of 40-week deployments without drift raise a false alarm.
    # 5. Panel c: share of deployments with an alarm before the drift (all 500) and, for the CUSUM, the share of deployments still under surveillance at the drift whose first alarm came after it (fixed threshold: any alarm after the drift).
    fig, axs = plt.subplots(1, 3, figsize=(fs.FULL_W, 2.35), gridspec_kw=dict(wspace=0.75, width_ratios=[1.2, 1.2, 1]))
    t = np.arange(res["weeks"]); dw = res["drift_week"]
    ok = [j for j in range(len(cd)) if cd[j, :dw].max() < h and cd[j, dw:].max() >= h]
    i = ok[0] if ok else 0                                   # a run with no alarm before the drift
    for ax in axs[:2]:
        ax.axvspan(dw - 0.5, res["weeks"] - 0.5, color="#ebebeb", lw=0, zorder=0)
    ax = axs[0]
    ax.plot(t, drift[i], color=fs.BLACK, lw=0.9, marker="o", ms=2.2)
    ax.axhline(5, color=fs.ALARM, lw=1.0, ls="--")
    ax.text(1.02, 5, "5 pp", transform=ax.get_yaxis_transform(), fontsize=7.5, color=fs.ALARM, va="center", ha="left")
    ax.set_xlabel("Week"); ax.set_ylabel("Rejection gap,\nwomen − men (pp)"); fs.title(ax, "a", "Fixed threshold: always on")
    ax.text(dw + 0.6, ax.get_ylim()[1] * 0.97, "drift", fontsize=7.5, color="0.3", va="top")
    ax = axs[1]
    ax.plot(t, cd[i], color=fs.BLUE, lw=1.3)
    ax.axhline(h, color=fs.ALARM, lw=1.0, ls="--")
    ax.text(1.02, h, "$h$", transform=ax.get_yaxis_transform(), fontsize=7.5, color=fs.ALARM, va="center", ha="left")
    ax.set_ylim(top=h * 1.25)
    ax.set_xlabel("Week"); ax.set_ylabel("CUSUM statistic (pp)"); fs.title(ax, "b", "CUSUM: flags the drift")
    ax.text(dw + 0.6, h * 1.22, "drift", fontsize=7.5, color="0.3", va="top")
    ax = axs[2]
    fx = [res["fixed5_alarm_before_drift"], res["fixed5_alarm_after_drift"]]
    cu = [res["cusum_false_alarm_before_drift"], res["cusum_first_alarm_share"]]
    x = np.arange(2)
    ax.bar(x - 0.19, 100 * np.array(fx), 0.36, color="white", edgecolor=fs.ALARM, hatch="////", lw=0.8, label="Fixed 5 pp")
    ax.bar(x + 0.19, 100 * np.array(cu), 0.36, color=fs.BLUE, edgecolor=fs.BLUE, lw=0.8, label="CUSUM")
    ax.set_xticks(x); ax.set_xticklabels(["Before\ndrift", "After\ndrift*"]); ax.set_ylabel("Deployments with an alarm (%)")
    fs.title(ax, "c", "Alarms in 500 runs"); ax.set_ylim(0, 118)
    ax.legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8, bbox_to_anchor=(-0.02, 1.02))
    ax.text(0, -0.36, "*CUSUM: first alarm among runs\nwith none before the drift", transform=ax.transAxes,
            fontsize=7, va="top", color="0.25")
    fig.savefig(os.path.join(OUT, "fig3_eri_dashboard.png")); plt.close(fig)


# ------------------------------------------------------------------ Figure 4: four countries
def fig4():
    R = {n: json.load(open(os.path.join(RES, f"{n}_results.json"))) for n, _, _ in DATASETS}
    # Methods:
    # 1. Four public credit datasets of historically approved customers, audited with one protocol (code/audit_core.py): 5-fold CV over 10 seeds (5 for the US), seed-averaged out-of-fold predictions, simulated rejection share equal to each dataset's bad rate.
    # 2. Panel a: protected group minus the rest in the realised bad rate (percentage points), with 95% normal-approximation intervals.
    # 3. Panel b: protected group minus the rest in the footprint measure, in standard deviations of that dataset's measure (scales differ by dataset).
    # 4. Panel c: simulated rejection gap (group minus rest) for each model, with 95% bootstrap intervals over customers, predictions held fixed.
    # 5. Panel d: change in AUC against the baseline, with 95% bootstrap intervals.
    fig, axs = plt.subplots(1, 4, figsize=(fs.FULL_W, 3.1), gridspec_kw=dict(wspace=0.28, width_ratios=[0.8, 0.65, 1.35, 1.0]))
    ys = np.arange(len(DATASETS))[::-1] * 1.0
    names = [f"{c}\n({g})" for _, c, g in DATASETS]
    ebkw = dict(capsize=1.8, lw=0.9, elinewidth=0.9, ms=4.2, mew=1.0)

    def frame(ax, title, xlabel, labels=False):

        ax.axvline(0, color=fs.GREY, lw=0.7, zorder=0)
        for yv in ys[:-1]:
            ax.axhline(yv - 0.5, color=fs.LIGHT, lw=0.6, zorder=0)
        ax.set_yticks(ys); ax.set_yticklabels(names if labels else [])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.55, ys.max() + 0.55); fs.title(ax, "abcd"[list(axs).index(ax)], title); ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False)

    ax = axs[0]
    for yv, (n, _, _) in zip(ys, DATASETS):
        dg = R[n]["default_gap_pp"]
        ax.errorbar(dg["mean"], yv, xerr=[[dg["mean"] - dg["lo"]], [dg["hi"] - dg["mean"]]], fmt="o",
                    color=fs.BLACK, mfc=fs.BLACK, **ebkw)
    frame(ax, "Bad rate", "Group − rest (pp)", labels=True); ax.margins(x=0.1)
    ax = axs[1]
    for yv, (n, _, _) in zip(ys, DATASETS):
        ax.plot(R[n]["density"]["diff_std"], yv, "s", color=fs.BLACK, mfc="white", ms=4.5, mew=1.0)
    frame(ax, "Footprint", "Group − rest (SD)"); ax.set_xlim(-1.0, 0.35)
    ax = axs[2]
    offs = np.linspace(0.32, -0.32, len(VARIANTS))
    for j, (k, _) in enumerate(VARIANTS):
        st = fs.VARIANT[k]
        for yv, (n, _, _) in zip(ys, DATASETS):
            key = f"gap_{k}_pp"
            if key not in R[n]:
                continue
            e = R[n][key]
            ax.errorbar(e["mean"], yv + offs[j], xerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]],
                        fmt=st["marker"], color=st["color"], mfc=st["color"] if k in ("base", "qrgf") else "white",
                        label=st["label"] if yv == ys[0] else None, **ebkw)
    frame(ax, "Rejection gap", "Group − rest (pp)")
    ax = axs[3]
    vs = [v for v in VARIANTS if v[0] in ("dropgroup", "noprot", "qrgf")]
    offs = np.linspace(0.22, -0.22, len(vs))
    for j, (k, _) in enumerate(vs):
        st = fs.VARIANT[k]
        for yv, (n, _, _) in zip(ys, DATASETS):
            key = f"aucdiff_{k}"
            if key not in R[n]:
                continue
            e = R[n][key]
            ax.errorbar(e["mean"], yv + offs[j], xerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]],
                        fmt=st["marker"], color=st["color"], mfc=st["color"] if k == "qrgf" else "white", **ebkw)
    frame(ax, "Accuracy cost", "AUC change vs baseline")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.4, handletextpad=0.4)
    fig.savefig(os.path.join(OUT, "fig4_cross_country.png")); plt.close(fig)
    return fig


# ------------------------------------------------------------------ Figure 5: default by density
def fig5():
    # Methods:
    # 1. For each dataset, applicants are split into five groups by data density (percentile ranks; ties share a group).
    # 2. The realised bad rate of each group is divided by the dataset's overall bad rate.
    # 3. Values above 1 mean that group defaults more than average.
    fig, ax = plt.subplots(figsize=(fs.COL_W, 2.4))
    for n, c, g in DATASETS:
        st = fs.DATASET[n]
        o = load(n)[0]; q = o["default_by_density_quintile"]; br = o["meta"]["bad_rate"]
        ks = sorted(int(k) for k in q)
        v = [q[str(k)] / br for k in ks]
        ax.plot(ks, v, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, mfc="white", mew=1.0, lw=1.2, label=c)
    ax.axhline(1, color=fs.GREY, lw=0.7, zorder=0)
    ax.set_xlabel("Data-density quintile (1 = thinnest)"); ax.set_ylabel("Bad rate / overall bad rate")
    ax.set_title("Thin files are riskier in some markets only"); ax.set_xticks(range(1, 6)); ax.set_xlim(0.8, 5.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, handlelength=2.6, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "fig5_density_default.png")); plt.close(fig)


if __name__ == "__main__":
    only = sys.argv[1:]
    for f in (fig1, fig3, fig4, fig5):
        if only and f.__name__ not in only:
            continue
        f(); print("drew", f.__name__, flush=True)
