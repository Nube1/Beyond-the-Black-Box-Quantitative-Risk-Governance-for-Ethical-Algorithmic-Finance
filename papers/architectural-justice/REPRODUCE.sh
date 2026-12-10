#!/usr/bin/env bash
# Rebuilds every computed number, table and figure of the manuscript from public data.
# Run from the top folder of this code supplement. Total time on two CPU cores: about 1.5 hours.
# Run the steps one at a time: refitting scripts run several times slower in parallel.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt

# Data, pinned: JLZml/Credit-Scoring-Data-Sets at commit dd454322df86d98ff97d6035357aa9a5c450c783
# (Brazil PAKDD 2010, Taiwan UCI 350, Give Me Some Credit); German credit from scorecardpy 0.1.9.7 on PyPI.
if [ ! -d data ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/JLZml/credit-scoring-data-sets data
  git -C data checkout dd454322df86d98ff97d6035357aa9a5c450c783
fi
git -C data checkout --detach dd454322df86d98ff97d6035357aa9a5c450c783
DATA=data
mkdir -p results paper

python code/proofs_verification.py          # Section 3 numerical checks
python code/fig_dynamics.py                 # model-illustration figure (Figure 1)
python code/theory_checks.py                # appendix illustrations
python code/robustness_synthetic.py         # synthetic-data table (20 seeds)
python code/run_audits.py --data-dir $DATA --fetch   # four-dataset audit: Table "Four credit markets", Figure 4
python code/threshold_robustness.py         # rejection gaps at 10-40% rejection
python code/make_figures.py                 # Figures 2-5 and the ERI monitoring simulation
python code/records_default.py              # bad rate by number of footprint records (Figure 2b)
python code/paired_change.py                # paired change in the Brazilian gap
python code/brazil_ablation.py --data-dir $DATA       # single feature-group removals (Finding 4)
python code/brazil_shapley.py --data-dir $DATA        # four-group Shapley decomposition
python code/brazil_remaining.py --data-dir $DATA      # what carries the remaining Brazilian penalty
python code/brazil_shapley5.py --data-dir $DATA       # five-group Shapley with payment day; proxy checks
python code/taiwan_ablation.py --data-dir $DATA       # Taiwan feature-group removals
python code/score_sensitivity.py --data-dir $DATA     # Definition 2: fixed-model score sensitivity (Brazil)
python code/mask_support.py --data-dir "$DATA"       # empirical overlap and directional transitions
python code/missing_split.py --data-dir $DATA         # zero-versus-missing ablation alone
python code/repair_and_eo.py --data-dir $DATA         # repair bundle, missingness, Equalized Odds cost table
python code/eo_rates.py                     # group error-rate differences; common-budget comparison
python code/eo_seeds.py --data-dir $DATA     # Equalized Odds before and after seed voting
python code/write_defaults.py               # placeholders for any value not computed
python code/verify_claims.py                # checks each statement about results against results/
