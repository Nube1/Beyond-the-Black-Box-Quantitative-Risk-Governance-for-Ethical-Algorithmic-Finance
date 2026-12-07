# Reviewer 2 report: "Architectural Justice" (Mahomane, Mahlangu, Manwa & Nuugulu)

**Recommendation: reject in current form, encourage resubmission.**
The dynamic framing is worth publishing. The empirical section, as it stands, cannot be reproduced from the released code. Several headline claims rest on that section.

Every finding below comes with a fix. Items marked **[RUN]** were checked by running code in this repository (`code/`, `results/`). Items marked **[READ]** come from reading the manuscript or the companion repo.

---

## 0. Showstoppers (an editor would desk-reject on any one of these)

### 0.1 The "30,000 real borrowers" audit is not in the released code [RUN]
The paper says (Sec. 7, footnote) that "all code, the exact seeds, and the full pipeline" are released. I cloned `Nube1/Beyond-the-Black-Box-...` (one commit, 2026-10-05).
- It contains three notebooks and a README. It does **not** contain `code/proofs_verification.py`, `code/empirical_figures.py` or `figures/paper1/`, all of which the LaTeX names.
- No notebook loads the UCI Taiwan data. Every analysis runs on `generate_emerging_market_credit_data()`, a synthetic generator with n = 10,000.
- Run as shipped, the companion notebook gives **baseline AUC 0.590, EO 0.500 and QRGF 0.589**. The paper reports **0.774, 0.687 and 0.780**. None of the paper's audit numbers can be produced from the repo.

**Fix:** commit the Taiwan pipeline. `code/taiwan_audit.py` here is a ready-made version: 10 seeds × 5-fold CV, CIs, paired Wilcoxon, ERI-4 as Table 3 defines it. Run it on the UCI file and report what it gives, whatever that is.

### 0.2 Figure 3 is labelled as real Taiwan data, but its numbers match the synthetic run [RUN]
The Fig. 3 caption reads "ERI dashboard over real borrowers … Source: authors' analysis of the UCI Taiwan data." The text says ERI-4 breaches at period 0, ERI-1 at week 12, and ERI-3 never. The synthetic notebook prints exactly the same three outcomes: `ERI-1 first breach at period 12`, `ERI-4 at period 0`, `ERI-3 none`. The simulation code (cell 6.1) only ever calls the synthetic generator.

This is a provenance error in a figure caption. Reviewers will treat it as data misrepresentation unless it is corrected.

**Fix:** relabel Fig. 3 as synthetic, or regenerate it from Taiwan data with code in the repo.

### 0.3 The "all five pillars" pass is hard-coded [RUN]
In `qrgf_audit()` (cell 7.1), three of the seven checks are boolean arguments: `has_traceability`, `has_care_annotation` and `has_federated_privacy`. They are set to `True` for QRGF and `False` for the other two models. Nothing is measured. Pillar 4 reads the **same** ERI-1 series, simulated from the baseline model, for all three models.

Even with that help, QRGF scores **6/7, not "all five"**: it fails P1 because its SHAP CV is 37.2%, above the 25% threshold. The audit is circular. The framework defines the pass, and then the framework's own model is given the pass.

**Fix:** measure each pillar from artefacts: a provenance log present and hash-checked, care transactions present as a separate annotated field, a DP accountant reporting ε. Evaluate P4 per model. Report the failure honestly.

### 0.4 Stage-2 discrimination is defined with the wrong sign [READ]
Eq. (6) defines Stage-2 as ∂f/∂d_i > 0 and then glosses it as "higher predicted default probability to applicants with sparser footprints". But Eq. (5) trains f on y = default, so f is a probability of default. Higher PD for **lower** d means ∂f/∂d_i **< 0**.

The error then spreads: ERI-4 and AD-3 are both said to "target condition (6)".

**Fix:** write ∂f/∂d_i < 0, or define f as a creditworthiness score and say so.

### 0.5 Stage-2 does not deliver the access penalty the dynamics need [READ]
The paper says Stage-2 "delivers a₁ < a₀ conditional on the information stock, which is all that Theorems 1–3 require." It does not.

A model that penalises sparsity **as such** treats two applicants with the same π the same way, whatever their group. That lowers access for everyone with low π. In Eq. (2) this is the slope β, not the intercept gap a₀ − a₁. An intercept gap at equal π needs a model that separates groups **beyond** density: proxies such as unannotated care transactions, or group-correlated features. Your own synthetic data has exactly this (`care_txn_count`, Poisson(8) for women vs Poisson(1) for men).

As written, the micro-mechanism (Sec. 3.2) and the macro-dynamics (Sec. 3.1) are not connected.

**Fix:** state a proposition along these lines. If the score depends on a feature z whose distribution given π differs by G, then a_g differs. Make density-only penalisation a β-channel that steepens the trap but does not by itself create Δ*.

---

## 1. Theory

### 1.1 Theorem 1 holds only while the noise stays inside [0, 1] [RUN]
`proofs_verification.py`, with ρ = .3, α = .2, β = .5, a₀ = .35, a₁ = .15, so q = 0.8 and Δ* = 0.20:
- σ = 0.02: Monte Carlo Δ after 60 steps = 0.2011, and the worst error against the closed form is 0.0014. ✔
- σ = 0.15: Monte Carlo Δ = 0.1635, **18% below Δ***. Projection onto [0, 1] binds, and the closed form fails.

The paper's twelve "checks" were presumably run in the easy regime.

**Fix:** give Δ* as the gap *in the interior regime*. Add a bound on the error caused by projection, or report Δ* only as an upper bound.

### 1.2 Common β is not innocuous [RUN]
With β₀ = .5 and β₁ = .3, the simulated gap is 0.2748. The exact steady state, m*_g = (ρb + αa_g)/(ρ − αβ_g), gives 0.275. Eq. (7) gives 0.200, so it **understates the gap by 27%**.

The "inclusion pivot" is a β₁-intervention, so the model as written cannot evaluate it.

Correction to the earlier informal critique: it claimed that lowering β₀ could *widen* Δ*. That is false. ∂m₀*/∂β₀ > 0, so lowering β₀ always narrows the gap, but by levelling down. Make that the policy warning: density normalisation that lowers the advantaged group's slope closes the gap by harming the advantaged group.

### 1.3 The trap is metastable, not absorbing [RUN]
Theorem 2 needs ε ≤ ρ(τ − b) almost surely. With shocks bounded at that level, the escape rate is 0.0 ✔. With Gaussian shocks, starting at π₀ = 0.45 below τ = 0.5, the share that ever crosses τ within 500 steps is:

| σ | Share that ever crosses τ |
|---|---|
| 0.02 | 0.0% |
| 0.05 | 1.3% |
| 0.10 | **99.6%** |

At σ = 0.10, 76.5% of applicants are above τ at the end. "Absorbing" in the abstract is false for any unbounded shock.

**Fix:** state Theorem 2′, a mean escape time ≥ C·exp(c(τ − π₀)²/σ²), and drop "absorbing" from the abstract.

### 1.4 Stochastic dominance fails under group-specific volatility [RUN]
With equal noise (σ = 0.1), FOSD holds ✔. Give group 1 higher income volatility (σ₁ = 0.30), which is the empirically relevant case for informal workers. Then F₀(x) > F₁(x) at some x, with a maximum violation of 0.069 in the CDF. Group 1 has **more** mass at π = 1 (10.6% vs 3.6%).

Theorem 3's ordering depends entirely on the common-noise coupling.

**Fix:** state the assumption in the theorem, or prove ordering in the mean only for heteroskedastic noise.

### 1.5 The proof of Theorem 3 needs tightening, but less than the earlier critique claimed [READ]
- The proof uses q′ and c_g without defining them. They should be q and ρb + αa_g.
- The coupling bound in expectation is fine in the interior. Projection is 1-Lipschitz, so |Π(x) − Π(y)| ≤ |x − y| and the bound E|Δπ| ≤ q|Δπ| **does** hold globally. That is enough for a Wasserstein contraction W₁(μP, νP) ≤ q·W₁(μ, ν), and Banach's fixed-point theorem then gives existence, uniqueness and geometric W₁ convergence. **You do not need minorization, Krylov–Bogolyubov or a drift function.** Delete those and give the three-line W₁ proof.
- The earlier critique's point B.4, that projection breaks the Feller property, is wrong: Π is continuous. Its point 7.5, that "Theorems 1–3" skips the trap, is also wrong: the counters run monotone = 1, trap = 2, ergodic = 3.
- One real missing condition: a₀ + β ≤ 1, so that p_g stays a probability.

### 1.6 q < 1 needs a reason [READ]
q ≥ 1 whenever αβ ≥ ρ, for example α = β = 0.6 with ρ = 0.3. That is not exotic for a lender whose approvals generate a lot of data. Discuss the explosive regime, or argue from data why αβ < ρ.

---

## 2. Empirics

### 2.1 Your synthetic data contradicts "equal latent default rates" [RUN]
The generator comment says the true default rate is "NOT correlated with gender". Its output: default rate is 16.6% for men and 19.5% for women. Across 20 seeds, the female-minus-male default gap is **+2.7 pp, 95% CI [2.2, 3.2]**. Default depends on `utility_payment_reg`, which is drawn around `digital_density`, which is lower for women.

The notebook still prints "despite EQUAL actual default rates". Fig. 1(d)'s caption repeats the claim.

**Fix:** generate `utility_payment_reg` from true capacity, not from density. Or drop the claim.

### 2.2 The 0.40 threshold hides everything [RUN]
At the notebook's cutoff, the baseline rejects **1.5%** of applicants (20-seed mean). Every model therefore "passes" ERI-1, and the rejection gaps are around 1 pp. Real lenders reject far more.

At a 20% rejection rate (20 seeds):

| Model | AUC (mean, 95% CI) | Gender rejection gap F − M |
|---|---|---|
| Baseline | 0.586 [0.580, 0.593] | 7.4 pp [5.7, 9.1] |
| QRGF (feature deletion) | 0.582 [0.577, 0.587] | **8.2 pp [6.5, 9.9]** |
| EO post-processing (ThresholdOptimizer) | n/a | 1.3 pp [0.8, 1.8] |

QRGF beats baseline AUC in only **8 of 20** seeds. At a realistic operating point, the "QRGF reduces the gap by 80%" result is not just unreplicated: the sign reverses. Equalized Odds does what it promises.

**Fix:** report every metric at several rejection rates (10/20/30%) with seed CIs. Choose thresholds on training data.

### 2.3 "Decision-level AUC 0.687" compares apples with oranges [RUN]
The EO number is an AUC computed on 0/1 decisions, or on the randomised classifier's PMF. The baseline's 0.774 is an AUC on continuous scores. A thresholded classifier always loses AUC. In the synthetic run, the **baseline itself** drops from 0.586 to 0.539 when scored on its own 20%-rejection decisions. The "EO destroys accuracy" headline is mostly this artefact.

**Fix:** compare like with like. Use decision-level metrics for all models (accuracy, expected loss, approval rate), or score-level AUC for all of them.

### 2.4 "QRGF architecture" in code is feature deletion, not AD-1 to AD-3 [RUN]
The code drops `digital_density`, `care_txn_count`, `net_monthly_balance` and the Tier-C features. No density normalisation, regularity feature, zero-vs-missing separation or care annotation is implemented. The text describes an architecture the code never builds.

**Fix:** implement AD-1 to AD-3 (`taiwan_audit.py` has a first pass at AD-2 and AD-3). Add an ablation: base → +AD-3 → +AD-2 → +AD-1.

### 2.5 SHAP instability is produced by the configuration [RUN]
The seed loop turns on `subsample=0.8, colsample_bytree=0.8`; the code comment says "seed only matters when the model samples". The CV divides by |mean φ|, which is near zero for weak features, so per-applicant CV blows up mechanically. With subsampling off, XGBoost is deterministic and every CV is 0.

The 40–55% figure is therefore a property of your chosen randomness and metric, not of "standard credit-default architectures". Synthetic results: 12 of 13 features exceed 25%, and mid-rank CVs range from 31.5% to 76.2%.

**Fix:**
- Report instability across the variation that actually matters: bootstrap resamples of the training data, and retraining on new data.
- Use a scale-free measure: rank stability (Kendall τ of the top-k) or CV of mean |φ|.
- Drop the attribution to Gramegna & Giudici (2021). That paper evaluates the discriminative power of SHAP and LIME on Italian SME data. As far as I can see it reports no seed-CV result, so "CV > 40% across seeds for 5th–15th ranked features" needs a correct source or your own number.

### 2.6 ERI-1 raised a false alarm and then missed the drift [RUN]
Drift is injected from week 25. ERI-1 first breaches at week **12**, which is sampling noise from 300-applicant batches. In weeks 35–39, while the drift keeps growing, ERI-1 reads 1.3 to 3.7 pp, **under** the 5 pp threshold. The kill-switch fired when nothing had changed and stayed quiet when something had.

ERI-4 "firing at period 0" is also tautological. The baseline uses `digital_density` as a direct input, and the injected drift *is* a change in density. ERI-4 is computed as raw corr(d, −score), not "controlling for realized default" as Table 3 defines it.

**Fix:**
- Use CUSUM or a sequential test with a stated false-alarm rate.
- Report the detection delay and false alarms per 40 weeks over many runs.
- Compute ERI-4 as defined (partial correlation; implemented in `taiwan_audit.py`).

### 2.7 ERI-2's threshold sits below every value you measure [READ]
The ERI-2 threshold is 25%, while your own measurements are 37–55%. That would freeze every model at every monthly refresh, including QRGF. Either the threshold or the metric is wrong.

### 2.8 Smaller items [READ]
- **"−2.9 pp".** The synthetic generator prints a default gap of "+2.9 points". The paper reports a Taiwan rejection gap of −2.9 pp. Show the Taiwan computation, so readers can rule out a transcription error.
- **"1.4 billion unbanked".** Findex 2021 gives 1.4 billion. The current World Bank Findex 2025 gives **1.3 billion**. Update both the number and the citation.
- **"13 percentage points".** Check this figure from Björkegren, Blumenstock & Knight against their published version. The work has been revised, now titled "Manipulation-Robust Prediction" with a 2026 appendix. Cite the version you quote.
- **Dzreke 2025.** I could not find this audit (10 algorithms, 1,200 synthetic profiles, 37%) by web search. The whole motivation rests on it. Give the DOI and check that the 37% is the measure you describe.
- **Header URL.** The header's repo URL ends in "...". Remove "notebook" vs "code/" inconsistencies.

---

## 3. Framework (QRGF)

1. **The framework uses the metrics it criticises.** ERI-1 is demographic parity on rejections, and CFAP picks between EO and PP. Say plainly that metrics are used as *monitors*, not as *constraints*, and justify demographic parity as a canary. Better: make ERI-1 track whichever criterion CFAP selected.
2. **Intersectionality.** Separate gender and geography checks can both pass while rural women fail (fairness gerrymandering, Kearns et al. 2018). Have ERI-3 cover intersections, with a multiple-testing correction.
3. **Unjustified constants: γ = 0.15, 5 pp, 25%, |ρ| > 0.30, 40%, the 5% base-rate switch, α = 0.01.** Give a sensitivity table for each, or derive it. For example, set the ERI-1 threshold from the sampling SE at your batch size: SE of a difference ≈ 2.5 pp at n = 300, so 5 pp is only 2σ and will false-alarm, as §2.6 shows.
4. **Tensions between pillars.** P5 (federated) makes P4 (central ERI computation) and P1 (traceability) harder. Specify secure aggregation for the ERIs.
5. **"Substrate, not weights".** Eq. (12) constrains the weights. Restate the claim as "the feedback loop and measurement layer vs. the post-training decision rule". That is the distinction your dynamics actually support: intervening on κ leaves (a_g, β) unchanged, while intervening on measurement changes them.
6. **Missing governance pieces:** liability allocation, who resources human review during a kill-switch event, the risk of regulatory capture of the model-risk committee, and African data-protection law. POPIA s.71, Kenya DPA s.35 and Nigeria NDPA s.37 each regulate automated decisions directly; the paper cites GDPR/LGPD instead.

---

## 4. Prose (checked against the attached Wikipedia "Signs of AI writing" list)

Detection is unreliable, and none of this proves anything. But editors now screen for these patterns, and a 2026 NMI/JBE reviewer will notice them. Counts in the body text:

| Pattern | Count |
|---|---|
| Negative parallelism (", not X", "rather than", "not X but Y") | about 25 |
| "stably unjust" slogan | 4 |
| "matters" | 4 |
| Disclaimers of the "should be read as X rather than Y" kind (WP:AIDISCLAIMER, mid-2026 type) | several |
| Em dashes | 0 (also a 2026 tell) |

Examples:
- "an architecture problem, not a metric-optimization problem"
- "feasibility, not universality"
- "not a disclosure but a refusal"
- "a maturity ladder, not a cliff"
- "Everyone complains about bias in a trained model" (colloquial, out of register)

**Fix:**
- Keep one aphorism per section at most.
- Turn "X, not Y" into a plain statement of X with its evidence.
- Remove self-descriptions of candour ("three honest limits", "we are direct about").
- Make the disclosure the journal requires about AI assistance.

---

## 5. Minimum revision to reach "major revision"
1. Commit and run the real Taiwan pipeline, and report CIs at several operating points (0.1, 2.2–2.4).
2. Fix the provenance of Fig. 3 and the hard-coded audit (0.2, 0.3).
3. Correct the Stage-2 sign and add the bridging proposition (0.4, 0.5).
4. Replace the Theorem 3 proof with the W₁ contraction; restate Theorem 2 as metastable; generalise to β_g (1.2–1.5).
5. Re-measure SHAP instability with bootstrap resampling and rank metrics; fix the Gramegna attribution (2.5).
6. Calibrate the ERIs by false-alarm rate and detection delay (2.6, 3.3).

## Files in this repository
- `code/proofs_verification.py`: theorem checks plus the stress tests in §1. `results/proofs_results.json` holds its output.
- `code/taiwan_audit.py`: the audit the paper describes. It needs the UCI file (id 350), which could not be downloaded in the review environment. **It has not been run on real data.**
- `code/robustness_synthetic.py`: the 20-seed re-run of the authors' synthetic notebook. Output: `results/synthetic_robustness_*.csv`.
- `repo_rerun/`: the authors' companion notebook run as shipped, with stdout and figures.
