# Architectural Justice

Replication materials for *Architectural Justice: A Design-First Framework for Ethical Algorithmic Finance in Emerging Markets*. The study asks how credit access can affect the information available for later lending decisions. It combines a bounded feedback model, simulations and retrospective audits of four credit datasets.

## Model definitions

Let $G=g$ denote group membership, $\pi_t\in[0,1]$ the stock of decision-relevant information, and $A_t$ the indicator of credit access. With a baseline information level $b$ (a mean-reversion level, not a guaranteed minimum), depreciation $0<\rho<1$, information gain $\alpha>0$ and a fresh mean-zero shock, the update is

$$\pi_{t+1}=\min(1,\max(0,(1-\rho)\pi_t+\rho b+\alpha A_t+\epsilon_{t+1})).$$

Under affine access, $\Pr(A_t=1\mid \pi_t,G=g)=a_g+\beta_g\pi_t$, with probabilities in $[0,1]$. With a common slope, inactive projection, and $q=1-\rho+\alpha\beta<1$, the long-run difference in group means (group 0 minus group 1) is $\alpha(a_0-a_1)/(1-q)$. The threshold simulation uses a distinct rule, $A_t=1$ when $\pi_t\ge\tau$. Simulations illustrate parameter choices. The retrospective datasets do not identify these dynamic parameters.

## Credit audits

The reported rejection gap is the protected group's simulated rejection rate minus the comparison group's rate. Among historically approved Brazilian customers, removing sex shifted the gap from −6.2 to +5.5 percentage points at the primary audit threshold. The paired change was +11.7 points (95% interval 11.3 to 12.2), holding fitted decisions fixed. Withholding records from a fixed model and refitting a model without those fields measure different quantities.

| Material | Location |
|---|---|
| Model simulations and numerical checks | [Dynamics](code/fig_dynamics.py), [threshold and boundary experiments](code/theory_checks.py) |
| Shared cross-validation and decision rules | [Audit engine](code/audit_core.py) |
| Brazilian record-masking experiment | [Overlap and transitions](code/mask_support.py), [aggregate results](results/mask_support.json) |
| Equalized Odds before and after seed voting | [Seed-level comparison](code/eo_seeds.py), [aggregate results](results/eo_seeds.json) |
| Four-dataset comparisons and sensitivity analyses | [Analysis scripts](code/), [aggregate outputs](results/) |
| Five research figures | [Figures](paper/figures/paper1/) |

## Data and reproduction

Use Python 3.13, Git and Bash. From the repository root:

```bash
cd papers/architectural-justice
python3.13 -m venv .venv
source .venv/bin/activate
bash REPRODUCE.sh
```

The script installs the pinned dependencies and retrieves the Brazilian PAKDD 2010 modelling data, Taiwan credit-card data and US Give Me Some Credit data from revision `dd454322df86d98ff97d6035357aa9a5c450c783` of the [credit data archive](https://github.com/JLZml/credit-scoring-data-sets). The German credit input comes from [scorecardpy 0.1.9.7](https://pypi.org/project/scorecardpy/0.1.9.7/). Dataset-specific inclusion rules and feature construction appear in [the loaders](code/run_audits.py).

Local runs generate intermediate out-of-fold predictions in the results directory. The published JSON files contain aggregate estimates. To check the archived estimates without refitting models, run `python code/verify_claims.py` with pandas installed.
