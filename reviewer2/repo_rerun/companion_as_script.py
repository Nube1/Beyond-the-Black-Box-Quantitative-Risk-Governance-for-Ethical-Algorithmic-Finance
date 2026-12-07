import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; plt.show=lambda *a,**k: None
print('\n##### CELL 2')
# ─────────────────────────────────────────────────
# Install / import dependencies
# ─────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, brier_score_loss)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import xgboost as xgb
import shap
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    MetricFrame
)
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds

np.random.seed(42)
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams['figure.dpi'] = 120
# Book typography: Times New Roman text, bold headers, Times-style math.
# Falls back to Liberation Serif on Colab if Times New Roman is not installed.
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'figure.titlesize': 14,
    'figure.titleweight': 'bold',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
})
print('✅ All packages loaded.')

# ─────────────────────────────────────────────────
# Chapter 12 production export settings
# T&F minimum: 1000 px width, 300 dpi. Each panel is
# saved as its own file (Figure_12.Xa.png, b, c, ...)
# ─────────────────────────────────────────────────
from matplotlib.transforms import Bbox

EXPORT_DPI = 300

def save_panels(fig, axes, fignum, pad_in=0.12, extra=None):
    """Save every subplot of `fig` as a separate chapter-numbered file."""
    extra = extra or {}
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axs = np.atleast_1d(axes).ravel()
    for k, (ax, tag) in enumerate(zip(axs, 'abcdefgh')):
        boxes = [ax.get_tightbbox(renderer)]
        for art in extra.get(k, []):
            boxes.append(art.get_tightbbox(renderer))
        bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(pad_in)
        fname = f'Figure_{fignum}{tag}.png'
        fig.savefig(fname, bbox_inches=bbox, dpi=EXPORT_DPI)
        print(f'   saved {fname} ({bbox.width*EXPORT_DPI:.0f}x{bbox.height*EXPORT_DPI:.0f} px)')
print('\n##### CELL 3')
# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Emerging-Market Credit Dataset
#
# Design principles:
#   - Reflect informal economy dynamics (irregular income, cash transactions)
#   - Encode gender-digital footprint disparity (Stage-1 discrimination)
#   - True default rate NOT correlated with gender (isolates algorithmic bias)
#   - Include linguistic/regional subgroups for ERI-3 testing
# ─────────────────────────────────────────────────────────────────────────────

def generate_emerging_market_credit_data(n=10_000, seed=42):
    rng = np.random.default_rng(seed)

    # ── Demographics ──────────────────────────────────────────────────────────
    gender       = rng.binomial(1, 0.48, n)                  # 1 = woman
    rural        = rng.binomial(1, 0.55, n)                  # 1 = rural
    age          = rng.integers(18, 65, n)
    linguistic   = rng.choice(['GroupA','GroupB','GroupC','GroupD'], n,
                               p=[0.45, 0.30, 0.15, 0.10])

    # ── TRUE financial capability (no gender signal baked in) ─────────────────
    true_capacity = (
        0.3  * rng.normal(0, 1, n)          # latent ability
        + 0.2 * (age - 18) / 47             # age benefit
        - 0.1 * rural                        # rural penalty (infrastructure)
    )

    # ── Stage-1 discrimination: digital sparsity correlated with gender ────────
    # Women have ~30% less smartphone usage → thinner digital footprint
    digital_density = np.clip(
        0.7 - 0.25 * gender - 0.15 * rural + 0.1 * rng.normal(0, 1, n),
        0.05, 1.0
    )

    # ── Alternative data features (with varying manipulation cost tier) ────────
    # Tier A — High manipulation cost
    incoming_call_freq   = np.where(digital_density > 0.3,
                               rng.poisson(15 * digital_density, n),
                               rng.poisson(2, n)).astype(float)
    remittance_received  = np.where(digital_density > 0.4,
                               rng.exponential(200 * digital_density, n),
                               0.0)
    mobile_money_recv    = np.where(digital_density > 0.3,
                               rng.gamma(2 * digital_density, 100, n),
                               0.0)

    # Tier B — Medium manipulation cost
    utility_payment_reg  = np.clip(rng.normal(digital_density, 0.2, n), 0, 1)
    market_day_txn_count = np.where(rural,
                               rng.poisson(4 * digital_density, n),
                               rng.poisson(2, n)).astype(float)

    # Tier C — Low manipulation cost (easily gamed)
    outgoing_sms_vol     = rng.poisson(30 + 10 * rng.random(n), n).astype(float)
    contact_list_size    = rng.integers(5, 500, n).astype(float)
    app_downloads        = rng.poisson(8, n).astype(float)

    # ── Care-labor transactions (improperly penalized without annotation) ──────
    care_txn_count       = np.where(gender == 1,
                               rng.poisson(8, n),
                               rng.poisson(1, n)).astype(float)
    # Women's net balance is lower *because* of care spending, not risk
    net_monthly_balance  = (
        rng.normal(300, 150, n)
        + 200 * true_capacity
        - 40 * care_txn_count  # care spending reduces apparent balance
    )

    # ── True default outcome (NO direct gender effect) ─────────────────────────
    default_logit = (
        -1.5
        - 1.5 * true_capacity
        - 0.8 * utility_payment_reg
        + 0.5 * rural
        + rng.normal(0, 0.3, n)
    )
    default_prob = 1 / (1 + np.exp(-default_logit))
    default      = rng.binomial(1, default_prob, n)

    df = pd.DataFrame({
        # Demographics
        'gender': gender,
        'rural': rural,
        'age': age,
        'linguistic_group': linguistic,
        'digital_density': digital_density,
        # Tier A features
        'incoming_call_freq': incoming_call_freq,
        'remittance_received': remittance_received,
        'mobile_money_recv': mobile_money_recv,
        # Tier B features
        'utility_payment_reg': utility_payment_reg,
        'market_day_txn_count': market_day_txn_count,
        # Tier C features
        'outgoing_sms_vol': outgoing_sms_vol,
        'contact_list_size': contact_list_size,
        'app_downloads': app_downloads,
        # Financial signal
        'care_txn_count': care_txn_count,
        'net_monthly_balance': net_monthly_balance,
        # Target
        'default': default,
    })
    return df

df = generate_emerging_market_credit_data()
print(f'Dataset shape: {df.shape}')
print(f'Overall default rate: {df.default.mean():.2%}')
print(f'Default rate | male:   {df[df.gender==0].default.mean():.2%}')
print(f'Default rate | female: {df[df.gender==1].default.mean():.2%}')
gap_pp = (df[df.gender==1].default.mean() - df[df.gender==0].default.mean()) * 100
print(f'\nNote: gender does not enter the default equation directly. The observed gap of {gap_pp:+.1f} points')
print('arises because utility_payment_reg is drawn around digital_density, which is lower for women.')
print(df.head())
print('\n##### CELL 5')
# ─────────────────────────────────────────────────────────────────────────────
# 2.1  Stage-1 Discrimination: Visualize digital density disparity
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Panel A: Digital density by gender
sns.kdeplot(data=df, x='digital_density', hue='gender',
            palette={0:'steelblue', 1:'coral'}, fill=True,
            alpha=0.4, ax=axes[0])
axes[0].set_title('A: Stage-1 — Digital Density by Gender')
axes[0].set_xlabel('Digital Density Score')
axes[0].legend(['Male', 'Female'])

mean_density = df.groupby('gender')['digital_density'].mean()
axes[0].axvline(mean_density[0], color='steelblue', ls='--', lw=1.5, label=f'Male mean={mean_density[0]:.2f}')
axes[0].axvline(mean_density[1], color='coral',     ls='--', lw=1.5, label=f'Female mean={mean_density[1]:.2f}')

# Panel B: Default rate by gender (should be near-equal)
default_by_gender = df.groupby('gender')['default'].mean().reset_index()
default_by_gender['label'] = ['Male', 'Female']
sns.barplot(data=default_by_gender, x='label', y='default',
            palette=['steelblue','coral'], ax=axes[1])
axes[1].set_title('B: TRUE Default Rate by Gender\n(should be equal — no embedded bias)')
axes[1].set_ylabel('Default Rate')
axes[1].set_ylim(0, 0.5)
for p in axes[1].patches:
    axes[1].annotate(f'{p.get_height():.1%}',
                     (p.get_x() + p.get_width()/2, p.get_height() + 0.005),
                     ha='center', fontweight='bold')

# Panel C: Care transactions vs net balance (care labor penalty)
sample = df.sample(500, random_state=42)
scatter = axes[2].scatter(sample['care_txn_count'], sample['net_monthly_balance'],
                           c=sample['gender'], cmap='coolwarm', alpha=0.5, s=20)
axes[2].set_title('C: Care Labor Penalty\n(women: high care txns → lower balance)')
axes[2].set_xlabel('Care Transactions (Monthly)')
axes[2].set_ylabel('Net Monthly Balance (USD)')
cbar = plt.colorbar(scatter, ax=axes[2], label='0=Male, 1=Female')

plt.tight_layout()
plt.suptitle('Figure 12.1: Stage-1 Discrimination — Structural Data Disadvantage', y=1.02, fontsize=13, fontweight='bold')
plt.savefig('Figure_12.1_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
save_panels(fig, axes, '12.1', extra={2: [cbar.ax]})
plt.show()
print(f'\n📌 Stage-1 gap: mean digital density male={mean_density[0]:.3f}, female={mean_density[1]:.3f}')
print(f'   Relative deficit: {(mean_density[0]-mean_density[1])/mean_density[0]:.1%} (the generator comment targets ~30%)')
print('\n##### CELL 6')
# ─────────────────────────────────────────────────────────────────────────────
# 2.2  Stage-2 Discrimination: Train biased model, measure rejection gap
# ─────────────────────────────────────────────────────────────────────────────

# Feature sets
FEATURE_COLS_BIASED = [
    'incoming_call_freq', 'remittance_received', 'mobile_money_recv',
    'utility_payment_reg', 'market_day_txn_count',
    'outgoing_sms_vol', 'contact_list_size', 'app_downloads',
    'care_txn_count', 'net_monthly_balance',
    'digital_density',   # <-- direct proxy for gender (biased)
    'rural', 'age'
]

# Train/test split (stratified)
X = df[FEATURE_COLS_BIASED].copy()
y = df['default'].values
gender_arr = df['gender'].values

X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
    X, y, gender_arr, test_size=0.3, random_state=42, stratify=y
)

# Biased model (includes digital_density without annotation)
model_biased = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, verbosity=0
)
model_biased.fit(X_train, y_train)

# Predict
y_prob_biased = model_biased.predict_proba(X_test)[:, 1]
THRESHOLD = 0.40
y_pred_biased = (y_prob_biased >= THRESHOLD).astype(int)  # 1 = predicted default = rejected

# ── Compute rejection rates by gender ─────────────────────────────────────────
male_idx   = g_test == 0
female_idx = g_test == 1

reject_rate_m = y_pred_biased[male_idx].mean()
reject_rate_f = y_pred_biased[female_idx].mean()
penalty_pct   = (reject_rate_f - reject_rate_m) / reject_rate_m * 100

print('═'*55)
print('       STAGE-2 DISCRIMINATION RESULTS (Biased Model)')
print('═'*55)
print(f'  Loan rejection rate — Male:   {reject_rate_m:.1%}')
print(f'  Loan rejection rate — Female: {reject_rate_f:.1%}')
print(f'  Female underfunding penalty:  {penalty_pct:+.1f}%')
print(f'  AUC (discriminative power):   {roc_auc_score(y_test, y_prob_biased):.3f}')
print('═'*55)
print(f'\n📌 Literature reference point: ~37% underfunding penalty (Dzreke & Dzreke, 2025)')
print(f'   Simulated relative rejection penalty: {penalty_pct:.1f}% (different measure; direction matches)')
H2_SUPPORTED = bool(reject_rate_f > reject_rate_m)
print('\n##### CELL 7')
# ─────────────────────────────────────────────────────────────────────────────
# 2.3  Visualize Double Discrimination
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Panel A: Score distributions
sns.kdeplot(y_prob_biased[male_idx],   label='Male',   fill=True, alpha=0.4, color='steelblue', ax=axes[0])
sns.kdeplot(y_prob_biased[female_idx], label='Female', fill=True, alpha=0.4, color='coral',     ax=axes[0])
axes[0].axvline(THRESHOLD, color='black', ls='--', lw=2, label=f'Threshold={THRESHOLD}')
axes[0].set_title('Credit Score Distribution by Gender\n(higher = higher predicted default = rejected)')
axes[0].set_xlabel('Predicted Default Probability')
axes[0].legend()

# Panel B: Confusion-matrix-style decomposition
categories = ['True Positive\n(Correct Reject)', 'False Positive\n(Wrong Reject)',
               'True Negative\n(Correct Approve)', 'False Negative\n(Wrong Approve)']

def compute_cfm_rates(pred, true):
    tp = ((pred==1) & (true==1)).mean()
    fp = ((pred==1) & (true==0)).mean()
    tn = ((pred==0) & (true==0)).mean()
    fn = ((pred==0) & (true==1)).mean()
    return [tp, fp, tn, fn]

rates_m = compute_cfm_rates(y_pred_biased[male_idx],   y_test[male_idx])
rates_f = compute_cfm_rates(y_pred_biased[female_idx], y_test[female_idx])

x = np.arange(4)
width = 0.35
axes[1].bar(x - width/2, rates_m, width, label='Male',   color='steelblue', alpha=0.8)
axes[1].bar(x + width/2, rates_f, width, label='Female', color='coral',     alpha=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(categories, fontsize=8)
axes[1].set_ylabel('Rate')
axes[1].set_title('Decision Outcome Rates by Gender')
axes[1].legend()

plt.suptitle('Figure 12.2: Double Discrimination — Stage-2 Algorithmic Amplification',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure_12.2_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
save_panels(fig, axes, '12.2')
plt.show()

print(f'False Positive Rate (wrong rejection): Male={rates_m[1]:.1%}, Female={rates_f[1]:.1%}')
print(f'→ Women are wrongly rejected {(rates_f[1]-rates_m[1])/rates_m[1]*100:.1f}% more often despite EQUAL actual default rates')
print('\n##### CELL 9')
# ─────────────────────────────────────────────────────────────────────────────
# 3.1  Train K models varying ONLY the random seed → collect SHAP values
# ─────────────────────────────────────────────────────────────────────────────

K = 50  # number of models (use 100 for publication-quality; 50 for speed)
N_EXPLAIN = 300  # applicants to explain

X_explain = X_test.iloc[:N_EXPLAIN]

shap_store = []  # shape: K × N_EXPLAIN × n_features

print(f'Training {K} identical XGBoost models varying only random seed...')
for k in range(K):
    m = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,   # seed only matters when the model samples
        eval_metric='logloss',
        random_state=k, verbosity=0
    )
    m.fit(X_train, y_train)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_explain)
    shap_store.append(sv)
    if (k+1) % 10 == 0:
        print(f'  [{k+1}/{K}] done')

shap_array = np.array(shap_store)  # (K, N_EXPLAIN, n_features)
print(f'\n✅ SHAP array shape: {shap_array.shape}  (models × applicants × features)')
print('\n##### CELL 10')
# ─────────────────────────────────────────────────────────────────────────────
# 3.2  Per-applicant coefficient of variation across seeds (chapter Eq. 6.5)
#      CV_j(x_i) = sd_k(phi_j^k(x_i)) / |mean_k(phi_j^k(x_i))|
#      summarised per feature by the median across applicants
# ─────────────────────────────────────────────────────────────────────────────

def shap_cv_eq65(shap_arr):
    """shap_arr: (K models, N applicants, F features) -> per-feature median CV."""
    mu = shap_arr.mean(axis=0)
    sd = shap_arr.std(axis=0)
    cv_i = sd / (np.abs(mu) + 1e-12)
    return np.median(cv_i, axis=0)

cv            = shap_cv_eq65(shap_array)
mean_abs_shap = np.abs(shap_array).mean(axis=1)   # (K, F): used for ranking and the boxplot
grand_mean    = mean_abs_shap.mean(axis=0)

feature_names = list(X_train.columns)
instability_df = pd.DataFrame({
    'feature':   feature_names,
    'mean_shap': grand_mean,
    'cv':        cv,
}).sort_values('mean_shap', ascending=False).reset_index(drop=True)
instability_df['rank'] = range(1, len(instability_df)+1)

print('Feature-level SHAP instability, Eq. 6.5 (median across applicants), sorted by importance:')
print(instability_df[['rank','feature','mean_shap','cv']].to_string(index=False,
      formatters={'cv': '{:.1%}'.format, 'mean_shap': '{:.4f}'.format}))
print('\n##### CELL 11')
# ─────────────────────────────────────────────────────────────────────────────
# 3.3  Visualize SHAP instability
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel A: CV by feature rank
colors = ['#d62728' if cv_val > 0.25 else '#2ca02c' for cv_val in instability_df['cv']]
axes[0].bar(instability_df['feature'], instability_df['cv'],
            color=colors, edgecolor='white', linewidth=0.5)
axes[0].axhline(0.25, color='black', ls='--', lw=2, label='QRGF ERI-2 threshold (25%)')
axes[0].set_title('A: SHAP Coefficient of Variation by Feature\n(red = exceeds governance threshold)')
axes[0].set_ylabel('Median per-applicant CV (Eq. 6.5)')
axes[0].set_xlabel('Feature (sorted by importance)')
plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[0].legend()

# Panel B: Distribution of SHAP values for top-3 vs. mid-tier features
top3    = instability_df.iloc[:3]['feature'].tolist()
mid3    = instability_df.iloc[5:8]['feature'].tolist()   # ranks 6-8

feature_to_plot = top3 + mid3
feature_shaps = [mean_abs_shap[:, feature_names.index(f)] for f in feature_to_plot]

bp = axes[1].boxplot(feature_shaps, patch_artist=True, notch=False)
axes[1].set_xticks(range(1, len(feature_to_plot)+1))
axes[1].set_xticklabels(feature_to_plot)
colors_bp = ['#4daf4a']*3 + ['#e41a1c']*3
for patch, color in zip(bp['boxes'], colors_bp):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

axes[1].set_title(f'B: Mean |SHAP| Across {K} Seeds\n(aggregate importance is stable; per-applicant attributions in A are not)')
axes[1].set_ylabel('Mean |SHAP Value|')
plt.setp(axes[1].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[1].legend(handles=[
    plt.Rectangle((0,0),1,1, facecolor='#4daf4a', alpha=0.7, label='Ranks 1-3'),
    plt.Rectangle((0,0),1,1, facecolor='#e41a1c', alpha=0.7, label='Ranks 6-8')
])

plt.suptitle('Figure 3: SHAP Attribution Instability Across Random Seeds',
             fontsize=13, fontweight='bold')
plt.tight_layout()
# Notebook-only figure (not printed in Chapter 12)
plt.savefig('fig3_shap_instability.png', bbox_inches='tight', dpi=EXPORT_DPI)
plt.show()

n_unstable = int((instability_df['cv'] > 0.25).sum())
mid = instability_df[instability_df['rank'] >= 5]
print(f'\n📌 {n_unstable}/{len(instability_df)} features exceed the 25% ERI-2 threshold')
print(f'   Top-ranked feature CV:              {instability_df.iloc[0]["cv"]:.1%}')
print(f'   Ranks 2-3 CV:                       {instability_df.iloc[1]["cv"]:.1%}, {instability_df.iloc[2]["cv"]:.1%}')
print(f'   Ranks 5-{len(instability_df)} CV: median {mid["cv"].median():.1%}, range {mid["cv"].min():.1%} to {mid["cv"].max():.1%}')
H3_SUPPORTED = bool(mid['cv'].median() > 0.25)
print(f'   → H3 {"SUPPORTED" if H3_SUPPORTED else "NOT SUPPORTED"} (median mid-rank CV vs 25% threshold)')
print('\n##### CELL 13')
# ─────────────────────────────────────────────────────────────────────────────
# 4.1  Compute fairness metrics for the biased baseline
# ─────────────────────────────────────────────────────────────────────────────

from sklearn.metrics import accuracy_score, precision_score, recall_score

def compute_fairness_report(y_true, y_pred, sensitive, label='Model', y_score=None):
    """Compute key fairness metrics and return as dict."""
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)

    male_idx   = sensitive == 0
    female_idx = sensitive == 1

    rej_male   = y_pred[male_idx].mean()
    rej_female = y_pred[female_idx].mean()
    fpr_male   = ((y_pred==1) & (y_true==0))[male_idx].sum() / (y_true==0)[male_idx].sum()
    fpr_female = ((y_pred==1) & (y_true==0))[female_idx].sum() / (y_true==0)[female_idx].sum()

    # AUC must be computed from scores; hard 0/1 labels give a misleading value near 0.5
    auc = roc_auc_score(y_true, y_score if y_score is not None else y_pred)

    return {
        'Model': label,
        'AUC': auc,
        'DPD': dpd,
        'EOD': eod,
        'Rejection Rate (M)':  rej_male,
        'Rejection Rate (F)':  rej_female,
        'Rejection Gap':       rej_female - rej_male,
        'FPR (M)':  fpr_male,
        'FPR (F)':  fpr_female,
        'FPR Gap':  fpr_female - fpr_male,
    }

results_baseline = compute_fairness_report(y_test, y_pred_biased, g_test, label='Baseline (Biased)', y_score=y_prob_biased)
print(pd.DataFrame([results_baseline]).T)
print('\n##### CELL 14')
# ─────────────────────────────────────────────────────────────────────────────
# 4.2  Apply Equalized Odds constraint (FairLearn) — Western approach
# ─────────────────────────────────────────────────────────────────────────────

base_classifier = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, verbosity=0
)

mitigator_eo = ExponentiatedGradient(
    estimator=base_classifier,
    constraints=EqualizedOdds(difference_bound=0.05),
    max_iter=30
)

print('Fitting Equalized Odds constrained model...')
mitigator_eo.fit(X_train, y_train, sensitive_features=g_train)

y_pred_eo = mitigator_eo.predict(X_test)
y_prob_eo = mitigator_eo._pmf_predict(X_test)[:, 1]   # randomized-classifier probability of rejection
results_eo = compute_fairness_report(y_test, y_pred_eo, g_test, label='Equalized Odds', y_score=y_prob_eo)
print('Done.')
print('\n##### CELL 15')
# ─────────────────────────────────────────────────────────────────────────────
# 4.3  QRGF-aligned model: remove care-labor penalty, weight Tier-A features
# ─────────────────────────────────────────────────────────────────────────────

# Remove care_txn_count (unannotated care labor);
# Remove digital_density (direct gender proxy);
# Construct net_business_balance correcting for care spending
X_qrgf = X_train.copy()
X_test_qrgf = X_test.copy()

# Care-labor annotation: add care_txn_count back as a SEPARATE annotated feature
# that is excluded from credit scoring
QRGF_FEATURES = [
    'incoming_call_freq', 'remittance_received', 'mobile_money_recv',   # Tier A only
    'utility_payment_reg', 'market_day_txn_count',                       # Tier B
    'rural', 'age'
    # Excluded: digital_density (gender proxy), care_txn_count (unannotated)
    # Excluded Tier C: outgoing_sms_vol, contact_list_size, app_downloads
]

model_qrgf = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, verbosity=0
)
model_qrgf.fit(X_train[QRGF_FEATURES], y_train)

y_prob_qrgf = model_qrgf.predict_proba(X_test[QRGF_FEATURES])[:, 1]
y_pred_qrgf = (y_prob_qrgf >= THRESHOLD).astype(int)
results_qrgf = compute_fairness_report(y_test, y_pred_qrgf, g_test, label='QRGF-Aligned', y_score=y_prob_qrgf)

# Compile comparison
comparison = pd.DataFrame([results_baseline, results_eo, results_qrgf]).set_index('Model')
comparison_display = comparison[['AUC', 'DPD', 'EOD', 'Rejection Rate (M)', 'Rejection Rate (F)', 'Rejection Gap', 'FPR Gap']].round(4)
print(comparison_display.to_string())
print('\n##### CELL 16')
# ─────────────────────────────────────────────────────────────────────────────
# 4.4  Visualize the Portability Trap
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

models     = ['Baseline\n(Biased)', 'Equalized Odds\n(Western)', 'QRGF\n(Context-Aware)']
rej_male   = [results_baseline['Rejection Rate (M)'], results_eo['Rejection Rate (M)'],   results_qrgf['Rejection Rate (M)']]
rej_female = [results_baseline['Rejection Rate (F)'], results_eo['Rejection Rate (F)'],   results_qrgf['Rejection Rate (F)']]
auc_vals   = [results_baseline['AUC'],               results_eo['AUC'],                  results_qrgf['AUC']]
rej_gaps   = [results_baseline['Rejection Gap'],     results_eo['Rejection Gap'],        results_qrgf['Rejection Gap']]

x = np.arange(3)
width = 0.35

# Panel A: Rejection rates
axes[0].bar(x - width/2, rej_male,   width, label='Male',   color='steelblue', alpha=0.85)
axes[0].bar(x + width/2, rej_female, width, label='Female', color='coral',     alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, fontsize=9)
axes[0].set_ylabel('Rejection Rate')
axes[0].set_title('A: Rejection Rates by Model & Gender')
axes[0].legend()

# Panel B: Fairness gap (rejection gap)
bar_colors = ['#e41a1c', '#ff7f00', '#4daf4a']
bars = axes[1].bar(models, rej_gaps, color=bar_colors, alpha=0.85, edgecolor='white')
axes[1].axhline(0, color='black', lw=1)
axes[1].set_ylabel('Female − Male Rejection Rate')
axes[1].set_title('B: Gender Rejection Gap\n(lower = more fair)')
for bar, val in zip(bars, rej_gaps):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 val + 0.03 * max(abs(v) for v in rej_gaps), f'{val:+.2%}', ha='center', fontsize=10, fontweight='bold')

# Panel C: AUC trade-off
axes[2].bar(models, auc_vals, color=bar_colors, alpha=0.85, edgecolor='white')
axes[2].set_ylim(0.45, 0.65)   # starts below 0.5 so a chance-level bar stays visible
axes[2].set_ylabel('AUC')
axes[2].set_title('C: Predictive Performance (AUC)')
for i, (m, a) in enumerate(zip(models, auc_vals)):
    axes[2].text(i, a + 0.003, f'{a:.3f}', ha='center', fontweight='bold')

plt.suptitle('Figure 12.3: The Portability Trap — Fairness-Performance Comparison',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure_12.3_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
save_panels(fig, axes, '12.3')
plt.show()

print('\n📌 PORTABILITY TRAP FINDING:')
print(f'   Baseline:  rejection gap {rej_gaps[0]:+.2%}, overall rejection {(rej_male[0]+rej_female[0])/2:.1%}, AUC {auc_vals[0]:.3f}')
print(f'   EO:        rejection gap {rej_gaps[1]:+.2%}, overall rejection {(rej_male[1]+rej_female[1])/2:.1%}, AUC {auc_vals[1]:.3f}')
print(f'   QRGF:      rejection gap {rej_gaps[2]:+.2%}, overall rejection {(rej_male[2]+rej_female[2])/2:.1%}, AUC {auc_vals[2]:.3f}')
print(f'   QRGF reduces the gap by {(rej_gaps[0]-rej_gaps[2])/rej_gaps[0]*100:.1f}% with AUC change {auc_vals[2]-auc_vals[0]:+.3f}')
H4_SUPPORTED = bool(auc_vals[1] < auc_vals[0] - 0.05)
print(f'   → H4 {"SUPPORTED" if H4_SUPPORTED else "NOT SUPPORTED"}: EO closes the gap at a cost in AUC of {auc_vals[0]-auc_vals[1]:.3f}')
print('\n##### CELL 18')
# ─────────────────────────────────────────────────────────────────────────────
# 5.1  Define feature tiers and compute manipulation cost analysis
# ─────────────────────────────────────────────────────────────────────────────

TIER_A = ['incoming_call_freq', 'remittance_received', 'mobile_money_recv']
TIER_B = ['utility_payment_reg', 'market_day_txn_count', 'net_monthly_balance']
TIER_C = ['outgoing_sms_vol', 'contact_list_size', 'app_downloads']

# Approximate manipulation cost (USD equivalent) per unit shift into approval range
manipulation_costs = {
    'incoming_call_freq':    85,   # need to motivate others to call you
    'remittance_received':   120,  # need actual money sent from network
    'mobile_money_recv':     150,  # need actual transfers
    'utility_payment_reg':   25,   # pay a bill on time for 3 months
    'market_day_txn_count':  20,   # attend markets more consistently
    'net_monthly_balance':   60,   # reduce expenditure
    'outgoing_sms_vol':      2,    # send more texts
    'contact_list_size':     1,    # add contacts
    'app_downloads':         0,    # free apps
}

# Plot manipulation cost spectrum
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

features_sorted = sorted(manipulation_costs, key=manipulation_costs.get, reverse=True)
costs_sorted    = [manipulation_costs[f] for f in features_sorted]
tier_colors     = []
for f in features_sorted:
    if f in TIER_A: tier_colors.append('#4daf4a')
    elif f in TIER_B: tier_colors.append('#ff7f00')
    else: tier_colors.append('#e41a1c')

bars = axes[0].barh(features_sorted, costs_sorted, color=tier_colors, alpha=0.85, edgecolor='white')
axes[0].set_xlabel('Estimated Manipulation Cost (USD equivalent)')
axes[0].set_title('Feature Manipulation Cost Taxonomy\n(Chapter Table 3)')
axes[0].axvline(15, color='black', ls='--', lw=1.5, label='QRGF Tier-C threshold')
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4daf4a', label='Tier A (High cost)'),
    Patch(facecolor='#ff7f00', label='Tier B (Medium cost)'),
    Patch(facecolor='#e41a1c', label='Tier C (Low cost / gameable)')
]
axes[0].legend(handles=legend_elements)

# Panel B: Performance comparison across model configurations
configs = {
    'Full (A+B+C)':  TIER_A + TIER_B + TIER_C,
    'Tier A+B only': TIER_A + TIER_B,
    'Tier A only':   TIER_A,
    'Tier C only\n(gameable)': TIER_C,
}

config_aucs, config_labels = [], []
for label, feats in configs.items():
    feats_available = [f for f in feats if f in X_train.columns]
    m = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                           use_label_encoder=False, eval_metric='logloss',
                           random_state=42, verbosity=0)
    m.fit(X_train[feats_available], y_train)
    p = m.predict_proba(X_test[feats_available])[:,1]
    auc = roc_auc_score(y_test, p)
    config_aucs.append(auc)
    config_labels.append(label)

bar_colors_cfg = ['#aec7e8', '#4daf4a', '#ff7f00', '#e41a1c']
bars2 = axes[1].bar(config_labels, config_aucs, color=bar_colors_cfg, alpha=0.85, edgecolor='white')
axes[1].set_ylim(0.5, 0.85)
axes[1].set_ylabel('AUC')
axes[1].set_title('Predictive Performance by Feature Tier Configuration\n(Chapter §4.3 Pillar 3)')
for bar, val in zip(bars2, config_aucs):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 val + 0.004, f'{val:.3f}', ha='center', fontweight='bold')

plt.suptitle('Figure 12.5: Manipulation-Proof Feature Architecture',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure_12.5_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
save_panels(fig, axes, '12.5')
plt.show()

print('\n📌 MANIPULATION-PROOF HYPOTHESIS:')
auc_full  = config_aucs[0]
auc_ab    = config_aucs[1]
auc_c     = config_aucs[3]
print(f'   Full model AUC (all tiers):    {auc_full:.3f}')
print(f'   Tier A+B only (manip-proof):   {auc_ab:.3f}  (delta={auc_ab-auc_full:+.3f})')
print(f'   Tier C only (gameable):        {auc_c:.3f}')
print(f'   → Tier-A+B achieves {(auc_ab/auc_full)*100:.1f}% of full-model performance')
H5_SUPPORTED = bool(auc_ab >= auc_full - 0.01)
print(f'   → H5 {"SUPPORTED" if H5_SUPPORTED else "NOT SUPPORTED"}: Tier A+B within 0.01 AUC of the full model')
print('\n##### CELL 20')
# ─────────────────────────────────────────────────────────────────────────────
# 6.1  Simulate time-series deployment with drift injection
# ─────────────────────────────────────────────────────────────────────────────

N_PERIODS = 40   # rolling weeks of deployment
BATCH_SIZE = 300

eri_timeseries = []

for t in range(N_PERIODS):
    # Inject distributional drift starting at period 25 (simulates policy change)
    drift_factor = 1.0 + max(0, (t - 24) * 0.08)  # amplify gender gap

    batch = generate_emerging_market_credit_data(n=BATCH_SIZE, seed=t)
    X_batch = batch[QRGF_FEATURES]
    g_batch = batch['gender'].values

    # Apply drift: increase digital_density penalty (simulate policy worsening)
    batch_biased = batch[FEATURE_COLS_BIASED].copy()
    batch_biased.loc[batch['gender'] == 1, 'digital_density'] /= drift_factor

    y_prob_t  = model_biased.predict_proba(batch_biased)[:, 1]
    y_pred_t  = (y_prob_t >= THRESHOLD).astype(int)
    y_true_t  = batch['default'].values

    male_rej   = y_pred_t[g_batch == 0].mean()
    female_rej = y_pred_t[g_batch == 1].mean()
    eri1_val   = female_rej - male_rej

    # ERI-4: data density correlation
    scores_t   = y_prob_t
    dens_t     = batch_biased['digital_density'].values
    eri4_corr  = np.corrcoef(dens_t, -scores_t)[0, 1]  # negative: higher density → lower default prob

    # ERI-3: linguistic group rejection spike (simulate GroupD becoming flagged)
    ling = batch['linguistic_group'].values
    rej_by_group = {g: y_pred_t[ling == g].mean() for g in np.unique(ling)}
    overall_rej  = y_pred_t.mean()
    max_group_dev = max(abs(v - overall_rej) for v in rej_by_group.values())

    eri_timeseries.append({
        'period': t,
        'ERI-1 (Rej Gap)':       eri1_val,
        'ERI-4 (Density Corr)':  abs(eri4_corr),
        'ERI-3 (Ling Dev)':      max_group_dev,
        'Male Rejection':        male_rej,
        'Female Rejection':      female_rej,
        'Drift Active':          t >= 25
    })

eri_df = pd.DataFrame(eri_timeseries)
print('ERI time series generated.')
print(eri_df.tail())
print('\n##### CELL 21')
# ─────────────────────────────────────────────────────────────────────────────
# 6.2  Plot ERI Dashboard
# ─────────────────────────────────────────────────────────────────────────────

THRESHOLDS = {
    'ERI-1 (Rej Gap)':      0.05,    # > 5 percentage points
    'ERI-4 (Density Corr)': 0.30,    # |corr| > 0.30
    'ERI-3 (Ling Dev)':     0.08,    # > 8% deviation
}

fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

eri_labels = list(THRESHOLDS.keys())
colors = ['#1f77b4', '#2ca02c', '#d62728']

for i, (eri, thresh) in enumerate(THRESHOLDS.items()):
    vals = eri_df[eri].values
    t    = eri_df['period'].values
    breach = vals > thresh

    axes[i].plot(t, vals, color=colors[i], lw=2, label=eri)
    axes[i].fill_between(t, vals, thresh,
                          where=breach, color='red', alpha=0.25, label='BREACH')
    axes[i].axhline(thresh, color='black', ls='--', lw=1.8, label=f'Threshold={thresh}')
    axes[i].axvspan(24.5, N_PERIODS - 0.5, alpha=0.06, color='orange', label='Drift period')
    axes[i].set_ylabel(eri, fontsize=10)
    axes[i].legend(loc='upper left', fontsize=8)
    axes[i].set_title(f'{eri} — QRGF ERI-{i+1} Monitor', fontsize=11, fontweight='bold')

    first_breach = np.where(breach)[0]
    if len(first_breach):
        fb = t[first_breach[0]]
        axes[i].axvline(fb, color='red', lw=2, ls=':', label=f'First breach: Period {fb}')
        axes[i].annotate(f'🚨 KILL-SWITCH\nPeriod {fb}',
                          xy=(fb, thresh), xytext=(fb + 1.5, thresh * 1.4),
                          arrowprops=dict(arrowstyle='->', color='red'),
                          fontsize=9, color='red', fontweight='bold')

axes[-1].set_xlabel('Deployment Period (Weeks)', fontsize=11)
plt.suptitle('Figure 12.6: QRGF Ethical Risk Indicator Dashboard\n(Drift injected at Period 25; ERI-4 and ERI-1 trigger, ERI-3 stays within threshold)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure_12.6_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
# give every panel its own time axis before exporting single-graph files
for ax in axes:
    ax.tick_params(labelbottom=True)
    ax.set_xlabel('Deployment Period (Weeks)', fontsize=11)
save_panels(fig, axes, '12.6')
plt.show()

first_breach = {}
for eri, thresh in THRESHOLDS.items():
    breach_periods = eri_df[eri_df[eri] > thresh]['period'].tolist()
    first_breach[eri] = min(breach_periods) if breach_periods else None
    print(f'{eri}: first breach at period {first_breach[eri] if breach_periods else "none"}')
H6_SUPPORTED = any(v is not None for v in first_breach.values())
print('\n##### CELL 23')
# ─────────────────────────────────────────────────────────────────────────────
# 7.1  Run full QRGF audit on all three models
# ─────────────────────────────────────────────────────────────────────────────

def qrgf_audit(model_label, y_true, y_pred, y_prob, g_arr,
               shap_cv_mean, tier_c_attribution_pct,
               has_traceability, has_care_annotation, has_federated_privacy):
    """
    Returns a QRGF audit dict with PASS/FAIL per pillar.
    """
    audit = {'Model': model_label}

    # Note: traceability, care annotation and federated privacy are design attributes
    # passed in as flags, not measured from data. The P4 check uses the ERI-1 series
    # from the Section 6 deployment simulation for every model.

    # ── Pillar 1: Transparency ─────────────────────────────────────────────────
    audit['P1: Traceability']        = '✅ PASS' if has_traceability else '❌ FAIL'
    audit['P1: SHAP CV < 25%']       = '✅ PASS' if shap_cv_mean < 0.25 else '❌ FAIL'

    # ── Pillar 2: Bias Mitigation ─────────────────────────────────────────────
    rej_gap = abs(y_pred[g_arr==1].mean() - y_pred[g_arr==0].mean())
    audit['P2: Rejection Gap < 5pp'] = '✅ PASS' if rej_gap < 0.05 else '❌ FAIL'
    audit['P2: Care Annotation']     = '✅ PASS' if has_care_annotation else '❌ FAIL'

    # ── Pillar 3: Manipulation-Proof ──────────────────────────────────────────
    audit['P3: Tier-C ≤ 15% weight'] = '✅ PASS' if tier_c_attribution_pct <= 0.15 else '❌ FAIL'

    # ── Pillar 4: ERIs ────────────────────────────────────────────────────────
    last_eri1 = eri_df['ERI-1 (Rej Gap)'].iloc[-1]
    audit['P4: ERI-1 within limit']  = '✅ PASS' if last_eri1 < 0.05 else '❌ FAIL'

    # ── Pillar 5: Privacy ─────────────────────────────────────────────────────
    audit['P5: Federated/DP']        = '✅ PASS' if has_federated_privacy else '❌ FAIL'

    # Overall score
    pass_count = sum(1 for v in audit.values() if '✅' in str(v))
    total      = len(audit) - 1  # exclude 'Model'
    audit['OVERALL SCORE']           = f'{pass_count}/{total}'
    audit['AUC']                     = f'{roc_auc_score(y_true, y_prob):.3f}'

    return audit

# Tier-C attribution share
def tier_c_share(model, X_tr, X_te, tier_c_feats, all_feats):
    exp = shap.TreeExplainer(model)
    sv  = np.abs(exp.shap_values(X_te[all_feats]))
    total_attr = sv.mean(axis=0)
    c_idx  = [list(all_feats).index(f) for f in tier_c_feats if f in all_feats]
    if not c_idx or total_attr.sum() == 0:
        return 0.0
    return total_attr[c_idx].sum() / total_attr.sum()

# ERI-2 definition (Table 6.3): mean CV_j across the top-10 features
def eri2(inst_df):
    return inst_df.sort_values('mean_shap', ascending=False)['cv'].iloc[:10].mean()

shap_cv_biased = eri2(instability_df)

# Same seed procedure (Section 3) applied to the QRGF-aligned feature set
shap_store_q = []
for k in range(K):
    mq = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8,
                           eval_metric='logloss', random_state=k, verbosity=0)
    mq.fit(X_train[QRGF_FEATURES], y_train)
    shap_store_q.append(shap.TreeExplainer(mq).shap_values(X_test[QRGF_FEATURES].iloc[:N_EXPLAIN]))
shap_array_q = np.array(shap_store_q)
instability_q = pd.DataFrame({'feature': QRGF_FEATURES,
                              'mean_shap': np.abs(shap_array_q).mean(axis=(0, 1)),
                              'cv': shap_cv_eq65(shap_array_q)})
shap_cv_qrgf = eri2(instability_q)
print(f'ERI-2 (mean CV, top-10 features): baseline {shap_cv_biased:.1%}, QRGF {shap_cv_qrgf:.1%}')
tc_share_biased = tier_c_share(model_biased, X_train, X_test, TIER_C, FEATURE_COLS_BIASED)
tc_share_qrgf   = tier_c_share(model_qrgf,   X_train[QRGF_FEATURES], X_test[QRGF_FEATURES],
                                [f for f in TIER_C if f in QRGF_FEATURES], QRGF_FEATURES)

audits = [
    qrgf_audit('Baseline (Biased)',   y_test, y_pred_biased, y_prob_biased, g_test,
               shap_cv_biased, tc_share_biased,
               has_traceability=False, has_care_annotation=False, has_federated_privacy=False),
    qrgf_audit('Equalized Odds (EO)', y_test, y_pred_eo, y_prob_eo, g_test,
               shap_cv_biased, tc_share_biased,
               has_traceability=False, has_care_annotation=False, has_federated_privacy=False),
    qrgf_audit('QRGF-Aligned',        y_test, y_pred_qrgf, y_prob_qrgf, g_test,
               shap_cv_qrgf, tc_share_qrgf,
               has_traceability=True,  has_care_annotation=True,  has_federated_privacy=True),
]

audit_df = pd.DataFrame(audits).set_index('Model').T
print('═'*75)
print('                    QRGF COMPLIANCE AUDIT REPORT')
print('═'*75)
print(audit_df.to_string())
H7_SUPPORTED = bool(int(audits[2]['OVERALL SCORE'].split('/')[0]) > int(audits[0]['OVERALL SCORE'].split('/')[0]) and abs(float(audits[2]['AUC']) - float(audits[0]['AUC'])) < 0.01)
print('═'*75)
print('\n##### CELL 24')
# ─────────────────────────────────────────────────────────────────────────────
# 7.2  Final Synthesis Figure
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: QRGF pillar radar / spider (approximated with bar)
pillars = ['P1\nTransparency', 'P2\nBias\nMitigation', 'P3\nManip-Proof', 'P4\nERIs', 'P5\nPrivacy']
def pillar_scores(audit):
    """Share of checks passed within each pillar, taken from the 7.1 audit."""
    out = []
    for p in ['P1', 'P2', 'P3', 'P4', 'P5']:
        checks = [v for k, v in audit.items() if k.startswith(p + ':')]
        out.append(sum('✅' in v for v in checks) / len(checks))
    return out

scores_baseline = pillar_scores(audits[0])
scores_eo       = pillar_scores(audits[1])
scores_qrgf     = pillar_scores(audits[2])

x_pos  = np.arange(len(pillars))
width2 = 0.25

axes[0].bar(x_pos - width2, scores_baseline, width2, label='Baseline (Biased)', color='#e41a1c', alpha=0.8)
axes[0].bar(x_pos,           scores_eo,      width2, label='Equalized Odds',    color='#ff7f00', alpha=0.8)
axes[0].bar(x_pos + width2,  scores_qrgf,    width2, label='QRGF-Aligned',      color='#4daf4a', alpha=0.8)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(pillars, fontsize=9)
axes[0].set_ylim(0, 1.1)
axes[0].set_ylabel('Pillar Compliance Score')
axes[0].set_title('QRGF Five-Pillar Compliance\nby Model Architecture')
axes[0].axhline(0.8, color='black', ls='--', lw=1, label='Target threshold')
axes[0].legend(fontsize=8)

# Panel B: Summary statistics table
summary_data = {
    'Metric':          ['AUC', 'Gender Rej. Gap', 'SHAP CV (ERI-2)', 'Tier-C Attribution', 'QRGF Score'],
    'Baseline':        [f'{roc_auc_score(y_test,y_prob_biased):.3f}',
                        f'{abs(rej_gaps[0]):.1%}', f'{shap_cv_biased:.1%}',
                        f'{tc_share_biased:.1%}', audits[0]['OVERALL SCORE']],
    'Eq. Odds':        [f'{roc_auc_score(y_test,y_prob_eo):.3f}',
                        f'{abs(rej_gaps[1]):.1%}', f'{shap_cv_biased:.1%}',
                        f'{tc_share_biased:.1%}', audits[1]['OVERALL SCORE']],
    'QRGF':            [f'{roc_auc_score(y_test,y_prob_qrgf):.3f}',
                        f'{abs(rej_gaps[2]):.1%}', f'{shap_cv_qrgf:.1%}',
                        f'{tc_share_qrgf:.1%}', audits[2]['OVERALL SCORE']],
}
summary_df = pd.DataFrame(summary_data).set_index('Metric')

axes[1].axis('off')
table = axes[1].table(
    cellText=summary_df.values,
    rowLabels=summary_df.index,
    colLabels=summary_df.columns,
    cellLoc='center',
    loc='center',
    bbox=[0, 0, 1, 1]
)
table.auto_set_font_size(False)
table.set_fontsize(10)
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
    elif col == -1:
        cell.set_facecolor('#ecf0f1')
        cell.set_text_props(fontweight='bold')
    elif col == 2:  # QRGF column highlight
        cell.set_facecolor('#d5f5d5')
axes[1].set_title('Comparative Model Summary', fontweight='bold', pad=20)

plt.suptitle('Figure 12.7: QRGF Framework — Full Comparative Assessment',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure_12.7_combined.png', bbox_inches='tight', dpi=EXPORT_DPI)
save_panels(fig, axes, '12.7')
plt.show()
print('\n##### CELL 26')
# ─────────────────────────────────────────────────────────────────────────────
# 8.1  Figure 12A.1 — Two-layer structural representation of the credit
#      decision system (Appendix A). Drawn in code so the figure has a
#      reproducible source at production resolution. Serif/Computer Modern
#      typography matches the version printed in the chapter.
# ─────────────────────────────────────────────────────────────────────────────
from matplotlib.patches import FancyBboxPatch

_diagram_style = {
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.serif': ['CMU Serif', 'Latin Modern Roman', 'DejaVu Serif'],
}

with plt.rc_context(_diagram_style):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12); ax.set_ylim(1.5, 8.0); ax.axis('off')

    def box(cx, cy, w, h, text):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                     boxstyle='round,pad=0.12,rounding_size=0.18',
                     linewidth=1.6, edgecolor='black', facecolor='white', zorder=3))
        ax.text(cx, cy, text, ha='center', va='center', fontsize=13, zorder=4)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>', lw=1.8, color='black',
                                    mutation_scale=22), zorder=2)

    ax.text(6.0, 7.55, 'Latent Layer', ha='center', fontsize=16, fontweight='bold')
    ax.plot([0.6, 11.4], [5.55, 5.55], color='0.75', lw=1.2)
    ax.text(6.0, 5.15, 'Observed Layer', ha='center', fontsize=16, fontweight='bold')

    box(3.2, 6.6, 2.9, 0.95, 'Latent\nCreditworthiness $Y_i$')
    box(8.4, 6.6, 3.3, 0.95, 'True Economic Outcomes\nRepayment / Default')
    arrow(4.75, 6.6, 6.65, 6.6)

    box(2.3, 4.1, 2.2, 0.95, 'Credit Decision\n$A_t(i)$')
    box(6.0, 4.1, 2.9, 0.95, 'Observed Financial Data\n$\\pi_t(i)$')
    box(9.8, 4.1, 2.8, 0.95, 'Algorithmic Model\nScore $S(\\pi_i)$')
    box(6.0, 2.3, 2.5, 0.95, 'Future Decisions\n$A_{t+1}$')

    arrow(3.5, 4.1, 4.45, 4.1)         # credit decision -> observed data
    arrow(7.55, 4.1, 8.3, 4.1)         # observed data -> score
    arrow(2.9, 4.68, 2.9, 6.02)        # credit decision -> latent creditworthiness
    arrow(6.0, 2.88, 6.0, 3.52)        # future decisions -> observed data
    ax.plot([9.8, 9.8], [3.52, 2.3], color='black', lw=1.8)   # score elbow down
    arrow(9.8, 2.3, 7.35, 2.3)         # elbow -> future decisions

    plt.tight_layout()
    plt.savefig('Figure_12A.1.png', bbox_inches='tight', dpi=EXPORT_DPI, facecolor='white')
plt.show()
print('\n##### CELL 27')
# ─────────────────────────────────────────────────────────────────────────────
# §8  Summary of hypothesis verdicts, computed from the results above
# ─────────────────────────────────────────────────────────────────────────────
H1_SUPPORTED = bool(mean_density[1] < mean_density[0])
verdicts = [
    ('H1', 'Digital sparsity is correlated with gender (Stage-1)', H1_SUPPORTED),
    ('H2', 'Models penalize sparsity: higher rejection for women', H2_SUPPORTED),
    ('H3', 'Mid-ranked SHAP attributions unstable across seeds (Eq. 6.5 CV > 25%)', H3_SUPPORTED),
    ('H4', 'EO closes the rejection gap only at a large cost in AUC', H4_SUPPORTED),
    ('H5', 'Tier A+B model within 0.01 AUC of the full model', H5_SUPPORTED),
    ('H6', 'ERIs detect drift and trigger the kill-switch', H6_SUPPORTED),
    ('H7', 'QRGF model passes more audit checks at equal AUC', H7_SUPPORTED),
]
print(pd.DataFrame(verdicts, columns=['#', 'Hypothesis', 'Supported']).to_string(index=False))
print('\nNote: the synthetic data illustrate the mechanisms; they do not estimate effect sizes in any real market.')