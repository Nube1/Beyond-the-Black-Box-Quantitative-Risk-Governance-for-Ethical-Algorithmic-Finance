"""Check the manuscript's statements about results against the saved result files.

Each check pairs a statement in the paper with the condition in results/ that it rests on.
This public check uses aggregate outputs.

Writes results/claims_check.md and exits with status 1 if any check fails. A pass means the
saved results agree with the wording; it says nothing beyond these data and settings.

    python code/verify_claims.py
"""
import json
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = ROOT / "results"


def load(name):
    return json.loads((R / name).read_text())


def main():
    br, tw, ge, us = (load(f"{n}_results.json") for n in ("brazil", "taiwan", "german", "usa"))
    ab = load("brazil_ablation_results.json")
    eri = load("eri_simulation.json")
    prf = load("proofs_results.json")
    rec = load("brazil_default_by_records.json")
    thy = load("theory_checks.json")
    th = pd.DataFrame(load("threshold_robustness.json"))

    pos = lambda x: x["lo"] > 0                       # 95% interval entirely above zero
    neg = lambda x: x["hi"] < 0
    has0 = lambda x: x["lo"] <= 0 <= x["hi"]
    near = lambda x, v, tol: abs(x - v) <= tol
    rates = lambda ds, var: th[(th.dataset == ds) & (th.variant == var)]

    C = []
    def c(where, text, ok):
        C.append((where, text, bool(ok)))

    # Abstract and Section 7
    c("Abstract", "Brazil: women's observed default rate lower (interval excludes 0)", neg(br["default_gap_pp"]))
    c("Abstract", "Brazil: women rejected less often with sex in the model", neg(br["gap_base_pp"]))
    c("Abstract", "Brazil: women rejected more often with sex removed", pos(br["gap_dropgroup_pp"]))
    c("Abstract, Table 7", "Brazil: sign of both gaps the same at 10-40% rejection",
      (rates("brazil", "base").hi < 0).all() and (rates("brazil", "dropgroup").lo > 0).all())
    c("Abstract", "Taiwan: women rejected less often after sex removed", neg(tw["gap_dropgroup_pp"]))
    c("Abstract", "Germany: removing age narrowed the gap (point estimates)",
      ge["gap_dropgroup_pp"]["mean"] < ge["gap_base_pp"]["mean"])
    c("Abstract", "United States: removing age narrowed the gap (point estimates)",
      us["gap_noprot_pp"]["mean"] < us["gap_base_pp"]["mean"])
    c("Abstract", "Brazil: QRGF AUC change about -0.038, interval excludes 0",
      near(br["aucdiff_qrgf"]["mean"], -0.038, 0.0015) and neg(br["aucdiff_qrgf"]))
    c("Abstract", "Taiwan, Germany, US: |QRGF AUC change| < 0.005",
      all(abs(d["aucdiff_qrgf"]["mean"]) < 0.005 for d in (tw, ge, us)))
    for nm, d in (("Brazil", br), ("Taiwan", tw), ("Germany", ge), ("United States", us)):
        c("Finding 5", f"{nm}: QRGF gap inside the no-protected-variables interval (AD-3 changed little)",
          d["gap_noprot_pp"]["lo"] <= d["gap_qrgf_pp"]["mean"] <= d["gap_noprot_pp"]["hi"])
    c("Finding 3", "ERI-4 baseline negative in Brazil, Taiwan, US, between -0.062 and -0.046",
      all(-0.0625 <= d["eri4_base"]["mean"] <= -0.0455 for d in (br, tw, us)))
    c("Finding 3", "ERI-4 baseline positive in Germany", ge["eri4_base"]["mean"] > 0)
    c("Section 6, Pillar 4", "Brazil sex-blind ERI-4 about -0.050", near(br["eri4_dropgroup"]["mean"], -0.050, 0.0015))
    for nm, d in (("Brazil", br), ("Taiwan", tw), ("United States", us)):
        c("Section 7, Equalized Odds", f"{nm}: Equalized Odds rejects fewer than the bad rate",
          d["rej_eo"]["mean"] < d["meta"]["bad_rate"])
    c("Section 7, Equalized Odds", "Taiwan: decision AUC lower under Equalized Odds than baseline",
      tw["decauc_eo"]["hi"] < tw["decauc_base"]["lo"])
    c("Section 7, rejection rate", "Taiwan: women rejected less often at every rate, every model in Table 7",
      all((rates("taiwan", v).hi < 0).all() for v in ("base", "dropgroup", "qrgf")))
    # Stage 1 and Figure 5
    c("Finding 1", "Thinner files: Brazil, Taiwan, US (density gap < 0); Germany not thinner (>= 0)",
      br["density"]["diff_std"] < 0 and tw["density"]["diff_std"] < 0 and us["density"]["diff_std"] < 0
      and ge["density"]["diff_std"] >= 0)
    q1 = lambda d: d["default_by_density_quintile"]["1"] / d["meta"]["bad_rate"]
    c("Finding 2, Figure 5", "Thinnest quintile riskier than average in Brazil and US", q1(br) > 1.05 and q1(us) > 1.05)
    c("Finding 2, Figure 5", "Thinnest quintile about average in Taiwan (within 5%)", near(q1(tw), 1, 0.05))
    c("Finding 2, Figure 5", "Thinnest quintile less risky in Germany", q1(ge) < 0.95)
    # Figure 2b and Section 8
    c("Figure 2b, Section 8", "Only one-record applicants default clearly above average", rec["only_one_above"])
    c("Figure 2b, Section 8", "Default rate not monotone in record count", not rec["monotone_decreasing"])
    # Finding 4: feature removal (paired changes)
    d = lambda k: ab[f"dgap_{k}"]
    c("Finding 4", "Removing footprint fields lowers the sex-blind penalty", neg(d("nofoot")))
    c("Finding 4", "Removing marital status lowers it", neg(d("nomarital")))
    c("Finding 4", "Removing both lowers it more than either alone (point estimates)",
      d("nofoot_nomarital")["mean"] < min(d("nofoot")["mean"], d("nomarital")["mean"]))
    c("Finding 4", "Changes overlap: footprint + marital separately exceed both together",
      d("nofoot")["mean"] + d("nomarital")["mean"] < d("nofoot_nomarital")["mean"])
    c("Finding 4", "Age: interval excludes 0", neg(d("noage")))
    c("Finding 4", "State of birth: interval includes 0", has0(d("nostate")))
    c("Finding 4", "Footprint after all protected removed: interval includes 0", has0(d("noprot_nofoot")))
    c("Finding 4", "Footprint change is about 38% of the sex-blind penalty",
      near(-100 * d("nofoot")["mean"] / ab["gap_base"]["mean"], 38, 1))
    c("Finding 4", "Ablation reference equals the main sex-blind gap",
      near(ab["gap_base"]["mean"], br["gap_dropgroup_pp"]["mean"], 0.05))
    # Pillar 4 monitoring simulation
    c("Section 6, Figure 3", "Fixed 5-point threshold alarms in every simulated deployment without drift",
      eri["fixed5_false_alarm_any_no_drift"] == 1.0)
    c("Section 6, Figure 3", "CUSUM false alarms before drift below its detection share",
      eri["cusum_false_alarm_before_drift"] < eri["cusum_detect_share"])
    # Theory
    c("Theorem 2(a)", "Bounded shocks: no path escapes the trap", prf["T2_bounded_escape_frac"] == 0)
    for k, v in thy["checks"].items():
        c("Section 3 (theory_checks.py)", k, v)

    # Measurement repair and Equalized Odds (repair_and_eo.py)
    ro = load("repair_and_eo.json")
    rp, eo, mi = ro["repair"], ro["eo"], ro["missing"]
    c("Finding 5", "Repair change: Brazil and Taiwan intervals include 0", has0(rp["brazil"]) and has0(rp["taiwan"]))
    c("Finding 5", "Repair change: US small (|.| < 1) but interval excludes 0", abs(rp["usa"]["mean"]) < 1 and not has0(rp["usa"]))
    c("Finding 5", "Repair change: Germany half-width above 5 points", rp["german"]["half_width"] > 5)
    c("Finding 5", "Brazil: missing share differs by sex by < 2 points, default by missingness by < 2 points",
      max(abs(v["missing_women"] - v["missing_men"]) for v in mi["brazil"].values()) < 0.02
      and max(abs(v["bad_if_missing"] - v["bad_if_present"]) for v in mi["brazil"].values()) < 0.02)
    inc = mi["usa"]["MonthlyIncome"]
    c("Finding 5", "US: income missing less often under 30; missing income defaults less",
      inc["missing_group"] < inc["missing_rest"] and inc["bad_if_missing"] < inc["bad_if_present"])
    c("Section 7, Table EO", "Equalized Odds rejects fewer than the baseline in all four datasets",
      all(eo[k]["eo"]["rej"]["mean"] < eo[k]["base"]["rej"]["mean"] for k in eo))
    c("Section 7, Table EO", "At equal rejection rates, bad rate among accepted equal to one decimal",
      all(round(eo[k]["eo"]["bad_among_accepted"]["mean"], 1) == round(eo[k]["base_at_eo_rate"]["bad_among_accepted"]["mean"], 1) for k in eo))
    narrowing = lambda k: (abs(eo[k]["base"]["gap"]["mean"] - eo[k]["base_at_eo_rate"]["gap"]["mean"]),
                           abs(eo[k]["base_at_eo_rate"]["gap"]["mean"] - eo[k]["eo"]["gap"]["mean"]))
    c("Section 7, Table EO", "Brazil, US: most narrowing comes with the lower rejection rate",
      all(narrowing(k)[0] > narrowing(k)[1] for k in ("brazil", "usa")))
    c("Section 7, Table EO", "Taiwan: Equalized Odds gap interval separate from baseline at same rate",
      eo["taiwan"]["eo"]["gap"]["lo"] > eo["taiwan"]["base_at_eo_rate"]["gap"]["hi"])
    c("Section 7, Table EO", "Germany: point estimate smaller, intervals overlap",
      eo["german"]["eo"]["gap"]["mean"] < eo["german"]["base_at_eo_rate"]["gap"]["mean"]
      and eo["german"]["eo"]["gap"]["hi"] >= eo["german"]["base_at_eo_rate"]["gap"]["lo"])

    # Shapley decomposition (brazil_shapley.py)
    sh = load("brazil_shapley_results.json")
    c("Finding 4, Abstract", "Shapley: marital status larger than footprint (point estimates)", sh["mar"]["mean"] > sh["foot"]["mean"])
    c("Finding 4", "Shapley: footprint and marital intervals exclude 0; age and state include 0",
      pos(sh["foot"]) and pos(sh["mar"]) and has0(sh["age"]) and has0(sh["state"]))
    c("Finding 4", "Shapley values add up to the total fall", near(sum(sh[p]["mean"] for p in ("foot", "mar", "age", "state")), sh["total"]["mean"], 1e-6))
    c("Finding 4, Abstract", "About half the penalty remains after removing all four groups", 0.4 < sh["gap_all"] / sh["gap_none"] < 0.6)

    # Taiwan feature-group removal (taiwan_ablation.py)
    ta = load("taiwan_ablation_results.json")
    groups = ("limit", "paystatus", "bill", "payamt", "age", "edu", "marriage", "demog")
    c("Finding 4 (Taiwan)", "No feature group changes the gap by more than 0.5 points (point estimates)",
      all(abs(ta[f"dgap_{k}"]["mean"]) <= 0.5 for k in groups))
    c("Finding 4 (Taiwan)", "Sex-blind gap negative, interval excludes 0", neg(ta["gap_base"]))
    c("Finding 4 (Taiwan)", "Women: fewer payment delays and younger (standardised differences < 0)",
      ta["smd"]["paystatus"]["mean_smd"] < 0 and ta["smd"]["age"]["mean_smd"] < 0)
    c("Finding 4 (Taiwan)", "Removing repayment status costs the most AUC",
      min(groups, key=lambda k: ta[f"dauc_{k}"]["mean"]) == "paystatus")
    c("Finding 4 (Taiwan)", "Ablation reference equals the main Taiwan sex-blind gap",
      near(ta["gap_base"]["mean"], tw["gap_dropgroup_pp"]["mean"], 0.05))

    # Shapley marginals and the remaining penalty (brazil_shapley.py, brazil_remaining.py)
    mg = {k: dict((",".join(S), v) for S, v in vs) for k, vs in sh["marginals"].items()}
    c("Finding 4", "Marital status: marginal fall 1.5-2.5 points whatever else is removed",
      all(1.5 <= v <= 2.5 for v in mg["mar"].values()))
    c("Finding 4", "Footprint: larger marginal fall with age present than with age removed",
      min(v for S, v in mg["foot"].items() if "age" not in S) > max(v for S, v in mg["foot"].items() if "age" in S))
    rm = load("brazil_remaining_results.json")
    c("Finding 4", "Remaining model's gap equals the Shapley all-removed gap", near(rm["gap_base"]["mean"], sh["gap_all"], 0.05))
    c("Finding 4", "Payment day: removal lowers the remaining gap, interval excludes 0", neg(rm["dgap_payday"]))
    c("Finding 4", "Spouse fields, occupation, dependants: intervals include 0",
      all(has0(rm[f"dgap_{k}"]) for k in ("mate", "occupation", "dependants")))
    c("Finding 4", "Residence: removal widens the gap", pos(rm["dgap_residence"]))
    c("Finding 4", "Late payment days: higher bad rate and more women than early days",
      rm["payday"]["late_bad"] > rm["payday"]["early_bad"] and rm["payday"]["late_women"] > rm["payday"]["early_women"])
    c("Discussion", "Payment day accounts for most of the remaining half",
      -rm["dgap_payday"]["mean"] > 0.5 * rm["gap_base"]["mean"])

    # Five-group Shapley with payment day (brazil_shapley5.py)
    s5 = load("brazil_shapley5_results.json"); px = s5["proxy"]
    order = sorted(("foot", "mar", "age", "state", "pay"), key=lambda k: -s5[k]["mean"])
    c("Abstract, Finding 4", "Five-group Shapley order: marital first, payment day second, footprint third", order[:3] == ["mar", "pay", "foot"])
    c("Finding 4", "Five Shapley values add up to the total", near(sum(s5[k]["mean"] for k in order), s5["total"]["mean"], 1e-6))
    c("Finding 4", "Removing all five groups reverses the gap", s5["gap_all"] < 0 < s5["gap_none"])
    c("Finding 4", "Payment day weakly associated with marital status (Cramer's V < 0.1)", px["cramers_v_pay_marital"] < 0.1)
    c("Finding 4", "Women choose late days more often within every common marital status",
      all(v["late_women"] > v["late_men"] for v in px["late_by_marital"].values()))
    c("Finding 4", "Late days default more within every sex-by-marital group", px["late_minus_early_bad_within_sex_marital"]["min"] > 0)

    # Sixth review: isolated zero/missing ablation, error rates, score sensitivity, paired change, operating points
    ms = load("missing_split_results.json")
    c("Finding 5", "Zero/missing alone: Brazil and Taiwan intervals include 0, US excludes 0",
      has0(ms["brazil"]["dgap_nan"]) and has0(ms["taiwan"]["dgap_nan"]) and neg(ms["usa"]["dgap_nan"]))
    c("Abstract, AD-3", "Zero/missing alone changed every gap by less than half a point",
      all(abs(ms[k]["dgap_nan"]["mean"]) < 0.5 for k in ms))
    er = load("eo_rates.json")
    small = lambda d: max(abs(d["dt"]["mean"]), abs(d["du"]["mean"])) < 0.02
    c("Section 7, error-rate table", "Equalized Odds near-equal error rates in Brazil, Taiwan, US (< 2 points)",
      all(small(er[k]["eo"]) for k in ("brazil", "taiwan", "usa")))
    c("Section 7, error-rate table", "Germany: repayer rates still differ under Equalized Odds (interval excludes 0)",
      pos(er["german"]["eo"]["du"]))
    bmax = lambda k: max(abs(er[k]["budget"]["dt"]["median"]), abs(er[k]["budget"]["du"]["median"]))
    c("Section 7, error-rate table", "Common budget: close in Brazil and Taiwan (< 2 points), not in Germany or US (> 2.5)",
      bmax("brazil") < 0.02 and bmax("taiwan") < 0.02 and bmax("german") > 0.025 and bmax("usa") > 0.025)
    ss = load("score_sensitivity.json")
    c("Finding 3", "Withholding all records raises the score by more than 5 points and moves files to rejection",
      ss["all"]["theta"]["lo"] > 5 and ss["all"]["flip"]["lo"] > 0)
    c("Finding 3", "Home phone has the largest single-record effect; e-mail and bank under a quarter point",
      max((k for k in ss if k != "all"), key=lambda k: ss[k]["theta"]["mean"]) == "homephone"
      and abs(ss["email"]["theta"]["mean"]) < 0.25 and abs(ss["bank"]["theta"]["mean"]) < 0.25)
    c("Finding 3", "Women and men: all-record effect within one point",
      abs(ss["all"]["theta_women"]["mean"] - ss["all"]["theta_men"]["mean"]) < 1)
    pc = load("paired_change.json")
    c("Finding 4", "Paired change in the Brazilian gap about 11.7 points, interval excludes 0",
      near(pc["change"]["mean"], 11.7, 0.1) and pos(pc["change"]))
    lines = ["# Claims check", "", "Each row pairs a statement in the paper with the saved result it rests on.", "",
             "| Result | Where | Statement |", "|---|---|---|"]
    lines += [f"| {'pass' if ok else '**FAIL**'} | {w} | {t} |" for w, t, ok in C]
    n_fail = sum(not ok for *_, ok in C)
    lines += ["", f"{len(C) - n_fail} of {len(C)} checks pass."]
    (R / "claims_check.md").write_text("\n".join(lines) + "\n")
    for w, t, ok in C:
        print(("PASS " if ok else "FAIL ") + f"[{w}] {t}")
    print(f"{len(C) - n_fail}/{len(C)} pass")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
