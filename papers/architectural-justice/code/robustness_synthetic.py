"""robustness_synthetic.py -- re-runs the authors' synthetic audit over 20 data seeds,
at the notebook's 0.40 cutoff AND at a realistic 20% rejection rate, with EO implemented as
post-hoc group thresholds (fairlearn ThresholdOptimizer), as the paper describes.
Needs the authors' generate_emerging_market_credit_data() (copied verbatim below from the
companion notebook, cell 3)."""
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


import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator, ClassifierMixin
from fairlearn.postprocessing import ThresholdOptimizer
gen=generate_emerging_market_credit_data
BIASED=['incoming_call_freq', 'remittance_received', 'mobile_money_recv', 'utility_payment_reg', 'market_day_txn_count', 'outgoing_sms_vol', 'contact_list_size', 'app_downloads', 'care_txn_count', 'net_monthly_balance', 'digital_density', 'rural', 'age']
QRGF=['incoming_call_freq', 'remittance_received', 'mobile_money_recv', 'utility_payment_reg', 'market_day_txn_count', 'rural', 'age']

class F64(BaseEstimator, ClassifierMixin):
    def __init__(self,m=None): self.m=m
    def fit(self,X,y): self.classes_=np.array([0,1]); return self
    def predict_proba(self,X): return self.m.predict_proba(X).astype(np.float64)
def fit(X,y,s):
    m=xgb.XGBClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,eval_metric='logloss',random_state=s,verbosity=0); return m.fit(X,y)
rows=[]
for s in range(20):
    df=gen(n=10000,seed=100+s)
    tr,te=train_test_split(df,test_size=0.3,random_state=s,stratify=df.default)
    Xtr=tr[BIASED].to_numpy(float); Xte=te[BIASED].to_numpy(float)
    mb=fit(Xtr,tr.default.values,s); mq=fit(tr[QRGF].to_numpy(float),tr.default.values,s)
    pb=mb.predict_proba(Xte)[:,1]; pq=mq.predict_proba(te[QRGF].to_numpy(float))[:,1]
    g=te.gender.values; y=te.default.values
    tb=np.quantile(mb.predict_proba(Xtr)[:,1],0.8); tq=np.quantile(mq.predict_proba(tr[QRGF].to_numpy(float))[:,1],0.8)
    rb=(pb>=tb); rq=(pq>=tq); r40=(pb>=0.40)
    to=ThresholdOptimizer(estimator=F64(mb).fit(Xtr,None),constraints='equalized_odds',prefit=True,predict_method='predict_proba')
    to.fit(Xtr,tr.default.values,sensitive_features=tr.gender.values)
    reo=to.predict(Xte,sensitive_features=g,random_state=s).astype(bool)
    gap=lambda r: r[g==1].mean()-r[g==0].mean()
    rows.append(dict(seed=s,default_gap_F_minus_M=y[g==1].mean()-y[g==0].mean(),
        auc_base=roc_auc_score(y,pb),auc_qrgf=roc_auc_score(y,pq),
        dec_auc_base20=roc_auc_score(y,rb),dec_auc_eo=roc_auc_score(y,reo),
        rej_rate_at_0p40=r40.mean(),rej_rate_eo=reo.mean(),gap_base_0p40=gap(r40),
        gap_base20=gap(rb),gap_qrgf20=gap(rq),gap_eo=gap(reo)))
R=pd.DataFrame(rows); R.to_csv('synthetic_robustness_20seeds.csv',index=False)
S=R.drop(columns='seed').agg(['mean','std']).T
S['ci95_lo']=S['mean']-1.96*S['std']/np.sqrt(len(R)); S['ci95_hi']=S['mean']+1.96*S['std']/np.sqrt(len(R))
S.to_csv('synthetic_robustness_summary.csv'); print(S.round(4))
