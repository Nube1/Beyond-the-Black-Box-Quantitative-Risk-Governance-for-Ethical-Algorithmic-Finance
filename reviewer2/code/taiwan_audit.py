
"""taiwan_audit.py -- the audit the paper DESCRIBES (Sec. 7) but the repository does not contain.
Usage:  python taiwan_audit.py "default of credit card clients.xls"   (UCI id 350)
Reports every number with 10 seeds x 5-fold CV, 95% CIs and paired differences, so that
'AUC 0.780 vs 0.774 vs 0.687' and 'rejection gap -2.9 pp' can be confirmed or refuted."""
import sys, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator, ClassifierMixin
from fairlearn.postprocessing import ThresholdOptimizer
from scipy import stats

def load(path):
    df = pd.read_excel(path, header=1) if path.endswith(('.xls','.xlsx')) else pd.read_csv(path)
    df = df.rename(columns={'default payment next month':'Y','PAY_0':'PAY_1'})
    if 'Y' not in df: df = df.rename(columns={df.columns[-1]:'Y'})
    return df

BILL=[f'BILL_AMT{i}' for i in range(1,7)]; PAYA=[f'PAY_AMT{i}' for i in range(1,7)]; PAYS=[f'PAY_{i}' for i in range(1,7)]
SELF_REPORTED=['EDUCATION','MARRIAGE','AGE']      # paper's 'Tier-C self-reported' (authors must state which)

def features(df):
    act = (df[BILL].ne(0) | df[PAYA].ne(0))
    d = act.sum(1).rename('density')                  # months with non-zero activity (paper's d_i)
    base = df[['LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE']+PAYS+BILL+PAYA].copy()
    q = df[['LIMIT_BAL']+PAYS].copy()                 # QRGF: AD-1..3 as described
    nz = df[PAYA].where(df[PAYA].ne(0))               # AD-3 zero vs missing: NaN when no activity
    q['pay_mean_active'] = nz.mean(1)                 # density-normalised amount
    q['pay_cv_active']   = nz.std(1)/nz.mean(1)       # regularity feature
    q['bill_mean_active']= df[BILL].where(df[BILL].ne(0)).mean(1)
    q['util_active']     = q['bill_mean_active']/df['LIMIT_BAL']
    q['frac_on_time']    = (df[PAYS]<=0).sum(1)/6
    return base, q, d

class F64(BaseEstimator, ClassifierMixin):
    def __init__(self,m=None): self.m=m
    def fit(self,X,y): self.classes_=np.array([0,1]); return self
    def predict_proba(self,X): return self.m.predict_proba(X).astype(np.float64)

def mdl(s): return xgb.XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,
                                     colsample_bytree=0.8,eval_metric='logloss',random_state=s,verbosity=0)

def run(df, seeds=10, reject_rate=0.22):
    B,Q,d = features(df); y=df['Y'].values; g=(df['SEX']==2).astype(int).values  # 1=female
    rows=[]
    for s in range(seeds):
        for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s).split(B,y)):
            mb=mdl(s).fit(B.iloc[tr],y[tr]); mq=mdl(s).fit(Q.iloc[tr],y[tr])
            pb=mb.predict_proba(B.iloc[te])[:,1]; pq=mq.predict_proba(Q.iloc[te])[:,1]
            tb=np.quantile(mb.predict_proba(B.iloc[tr])[:,1],1-reject_rate)
            tq=np.quantile(mq.predict_proba(Q.iloc[tr])[:,1],1-reject_rate)
            rb,rq=pb>=tb,pq>=tq
            to=ThresholdOptimizer(estimator=F64(mb).fit(None,None),constraints='equalized_odds',prefit=True,predict_method='predict_proba')
            to.fit(B.iloc[tr].to_numpy(float),y[tr],sensitive_features=g[tr])
            reo=to.predict(B.iloc[te].to_numpy(float),sensitive_features=g[te],random_state=s).astype(bool)
            gt=g[te]; gap=lambda r: 100*(r[gt==1].mean()-r[gt==0].mean())
            # ERI-4 as DEFINED in Table 3: corr(d, s) controlling for realized default
            dd=d.values[te]; yy=y[te]
            res=lambda v: v-np.poly1d(np.polyfit(yy,v,1))(yy)
            eri4=np.corrcoef(res(dd.astype(float)),res(pb))[0,1]
            rows.append(dict(seed=s,fold=k,auc_base=roc_auc_score(y[te],pb),auc_qrgf=roc_auc_score(y[te],pq),
                 decauc_base=roc_auc_score(y[te],rb),decauc_qrgf=roc_auc_score(y[te],rq),decauc_eo=roc_auc_score(y[te],reo),
                 gap_base_pp=gap(rb),gap_qrgf_pp=gap(rq),gap_eo_pp=gap(reo),eri4_base=eri4))
    R=pd.DataFrame(rows)
    S=R.drop(columns=['seed','fold']).agg(['mean','std']).T
    n=seeds  # seed-level averaging for CIs (folds are not independent)
    M=R.groupby('seed').mean()
    S['ci95_lo']=[M[c].mean()-1.96*M[c].std()/np.sqrt(n) for c in S.index]
    S['ci95_hi']=[M[c].mean()+1.96*M[c].std()/np.sqrt(n) for c in S.index]
    diff=M.auc_qrgf-M.auc_base
    print(S.round(4)); print('paired AUC(QRGF-base) mean %.4f, Wilcoxon p=%.3g'%(diff.mean(),stats.wilcoxon(diff).pvalue))
    print('Base-rate default F-M (pp): %.2f'%(100*(y[g==1].mean()-y[g==0].mean())))
    return R,S

if __name__=='__main__':
    R,S=run(load(sys.argv[1])); R.to_csv('taiwan_audit_folds.csv',index=False); S.to_csv('taiwan_audit_summary.csv')
