# Architectural Justice: Reviewer 2 reproduction package

An adversarial reproduction of *Architectural Justice: A Design-First Framework for Ethical Algorithmic Finance in Emerging Markets*, against its companion repository
`Nube1/Beyond-the-Black-Box-Quantitative-Risk-Governance-for-Ethical-Algorithmic-Finance`.

Start with **REVIEW.md**: the referee report, with a fix for every point.

| Path | What it is |
|---|---|
| `REVIEW.md` | Reviewer 2 report: showstoppers, theory, empirics, framework, prose |
| `code/proofs_verification.py` | Checks Theorems 1-3 plus stress tests (noise, beta_g, unbounded shocks, heteroskedastic noise) |
| `code/robustness_synthetic.py` | The authors' synthetic audit over 20 seeds, at realistic rejection rates |
| `code/taiwan_audit.py` | The UCI Taiwan audit the paper describes (not yet run on real data) |
| `results/` | Outputs of the scripts above |
| `repo_rerun/` | The authors' companion notebook run as shipped: stdout and figures |

```
pip install -r requirements.txt
python code/proofs_verification.py
python code/robustness_synthetic.py
python code/taiwan_audit.py "default of credit card clients.xls"   # download from UCI (dataset id 350)
```
