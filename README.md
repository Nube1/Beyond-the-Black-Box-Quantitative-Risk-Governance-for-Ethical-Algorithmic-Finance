# Beyond the Black Box

Research software for the chapter *Beyond the Black Box: A Quantitative Risk Governance Framework for Ethical Algorithmic Finance in Emerging Markets*, by Ronald Mahomane, Johnny Mahlangu, Farai Manwa and Samuel Nuugulu. The chapter is chapter 6 of *Sustainable Digital Futures: Transforming Business Through Ethics and Innovation*, edited by Anuj Kumar, Sonal Trivedi, Miguel Sahagun and Ahmed A. Elngar (CRC Press, forthcoming 2027; ISBN 978-1-041-32903-9).

The chapter explores how lenders can evaluate credit decisions when applicants have different financial records. Its companion notebook uses synthetic data to examine file sparsity, explanation stability, fairness criteria, feature manipulation and monitoring. The related *Architectural Justice* study provides a dynamic model and retrospective audits of four public credit datasets.

| To explore | Start here |
|---|---|
| Chapter examples and synthetic experiments | [Companion notebook](Beyond_the_Black_Box_companion.ipynb) · [Run in Colab](https://colab.research.google.com/github/Nube1/Beyond-the-Black-Box-Quantitative-Risk-Governance-for-Ethical-Algorithmic-Finance/blob/main/Beyond_the_Black_Box_companion.ipynb) |
| Model definitions, dataset provenance and audit design | [Architectural Justice replication guide](papers/architectural-justice/README.md) |
| Published aggregate estimates and figures | [Results](papers/architectural-justice/results/) · [Figures](papers/architectural-justice/paper/figures/paper1/) |

## Verify the reported results

From a fresh checkout, create a Python 3.13 environment and run the aggregate checks. This reads the archived JSON results and writes a local report at `papers/architectural-justice/results/claims_check.md`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install pandas
make check
```

To refit the models from the source datasets, run `make reproduce` in the same environment. The reproduction script installs the research dependencies. The [replication guide](papers/architectural-justice/README.md) describes the data revisions and the distinction between simulated decisions and observed repayment outcomes.

## Cite this work

Use GitHub’s **Cite this repository** control for the software citation. Record the commit SHA alongside results that depend on a particular version. [Citation metadata](CITATION.cff)
