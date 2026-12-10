
"""proofs_verification.py -- numerical checks AND stress tests of Theorems 1-4
of 'Architectural Justice' (eqs. 1-3). Numerical verification: every check the paper
claims, plus the cases the paper does not examine."""
import numpy as np

def simulate(a, beta, rho, alpha, b, sigma, T, N, pi0, rng, rule="bernoulli",
             tau=None, noise="gauss", common=None):
    pi = np.full(N, pi0, float); path=[pi.mean()]
    for t in range(T):
        if rule=="bernoulli":
            p = np.clip(a + beta*pi, 0, 1)
            U = rng.random(N) if common is None else common[0][t]
            A = (U < p).astype(float)
        else:
            A = (pi >= tau).astype(float)
        if noise=="gauss":
            e = sigma*rng.standard_normal(N) if common is None else sigma*common[1][t]
        elif noise=="bounded":
            e = rng.uniform(-sigma, sigma, N)
        pi = np.clip((1-rho)*pi + rho*b + alpha*A + e, 0, 1)
        path.append(pi.mean())
    return np.array(path), pi

def run_all(seed=0):
    rng=np.random.default_rng(seed); out={}
    rho,alpha,beta,b=0.3,0.2,0.5,0.2; a0,a1=0.35,0.15
    q=1-rho+alpha*beta; dstar=alpha*(a0-a1)/(1-q)
    out["q"]=q; out["Delta_star_theory"]=dstar
    # T1 closed form vs Monte Carlo (small noise, interior)
    T,N=60,200000
    m0,_=simulate(a0,beta,rho,alpha,b,0.02,T,N,0.3,rng)
    m1,_=simulate(a1,beta,rho,alpha,b,0.02,T,N,0.3,rng)
    D=m0-m1; t=np.arange(T+1)
    Dcf=q**t*0+alpha*(a0-a1)*(1-q**t)/(1-q)
    out["T1_max_abs_err_closed_form"]=float(np.max(np.abs(D-Dcf)))
    out["T1_Delta_T_MC"]=float(D[-1])
    # T1 with realistic noise: projection bites, closed form fails
    m0n,_=simulate(a0,beta,rho,alpha,b,0.15,T,N,0.3,rng)
    m1n,_=simulate(a1,beta,rho,alpha,b,0.15,T,N,0.3,rng)
    out["T1_sigma0.15_Delta_T_MC"]=float((m0n-m1n)[-1])
    out["T1_sigma0.15_rel_err_vs_Delta_star"]=float(((m0n-m1n)[-1]-dstar)/dstar)
    # Group-specific slope beta_g (closed form ill-posed)
    b0,b1=0.5,0.3
    m0g,_=simulate(a0,b0,rho,alpha,b,0.02,200,N,0.3,rng)
    m1g,_=simulate(a1,b1,rho,alpha,b,0.02,200,N,0.3,rng)
    mstar=lambda a,bb:(rho*b+alpha*a)/(rho-alpha*bb)
    out["beta_g_Delta_MC"]=float((m0g-m1g)[-1])
    out["beta_g_Delta_true_steady"]=float(mstar(a0,b0)-mstar(a1,b1))
    out["beta_g_Delta_paper_formula"]=dstar
    # T2 trap: bounded shocks (holds) vs Gaussian (escape)
    tau=0.5; bound=rho*(tau-b)
    _,pb=simulate(None,None,rho,alpha,b,bound*0.999,500,50000,0.45,rng,rule="thr",tau=tau,noise="bounded")
    out["T2_bounded_escape_frac"]=float((pb>=tau).mean())
    for s in [0.02,0.05,0.1]:
        rng2=np.random.default_rng(1); pi=np.full(50000,0.45); esc=np.zeros(50000,bool)
        for _ in range(500):
            A=(pi>=tau).astype(float)
            pi=np.clip((1-rho)*pi+rho*b+alpha*A+s*rng2.standard_normal(50000),0,1)
            esc|=pi>=tau
        out[f"T2_gauss_sigma{s}_ever_escaped_500steps"]=float(esc.mean())
        out[f"T2_gauss_sigma{s}_above_tau_at_end"]=float((pi>=tau).mean())
    # T4 stochastic dominance, common vs independent noise, & group-specific noise variance
    T=300; N=100000
    _,p0=simulate(a0,beta,rho,alpha,b,0.1,T,N,0.3,rng)
    _,p1=simulate(a1,beta,rho,alpha,b,0.1,T,N,0.3,rng)
    grid=np.linspace(0,1,101)
    F0=np.array([(p0<=x).mean() for x in grid]); F1=np.array([(p1<=x).mean() for x in grid])
    out["T4_FOSD_holds_equal_noise"]=bool(np.all(F0<=F1+1e-3))
    # women: higher income volatility
    _,p1v=simulate(a1,beta,rho,alpha,b,0.30,T,N,0.3,rng)
    F1v=np.array([(p1v<=x).mean() for x in grid])
    viol=F0-F1v
    out["T4_FOSD_holds_sigma1=0.30"]=bool(np.all(viol<=1e-3))
    out["T4_max_CDF_violation_sigma1=0.30"]=float(viol.max())
    out["T4_mass_at_1_group0"]=float((p0>=1).mean()); out["T4_mass_at_1_group1_highvol"]=float((p1v>=1).mean())
    # Stability condition: is q<1 restrictive? q>=1 when alpha*beta>=rho
    out["q_if_alpha=0.6_beta=0.6_rho=0.3"]=1-0.3+0.36
    return out

if __name__=="__main__":
    import json; print(json.dumps(run_all(),indent=1))
