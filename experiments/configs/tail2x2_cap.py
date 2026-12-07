"""Capped LASSO weights on the 2x2 tail data (docs/fedgm_tail2x2.md, follow-up fixed 2026-12-06 before the run).

G29: under Pareto tails FedLW's weights concentrate (79% on one covariate) and the full search beats it by
z -4.7 / -8.6. Question: do zero-round fixes to the weights close the gap, or is the search itself needed?

Same datasets and dataset seeds as tail2x2.py (same_seed: one seed per dataset, so FedLW here equals FedLW
there and every arm pairs with the earlier full-search rows). Arms (no search unless stated; outcome LASSO,
4 matches with replacement, binned_t correction, ATT):
  FedLW               LASSO-slope weights (reference; must reproduce tail2x2's FedLW)
  FedLWcap20 / 25     the same weights with no covariate above 20% / 25% of the total
  FedMaha             equal weights on the selected covariates
  FedGrid             w = lambda^gamma, gamma in 0..2 (51 values), the best by the balance objective
                      (one round of 51 evaluations; G17)
Reading rule: paired z against FedLW and against the full search (tx_cold FedGM-BA@binned_t), per cell.
A zero-round arm "closes the gap" in a cell if its RMSE recovers >= 75% of (FedLW - full search) and it is not
worse than the full search at z > 2; it must also not be worse than FedLW (z > 2) in the lognormal cells.
"""

from experiments.configs.prog_e2e_common import FIX, GAMMA_GRID, same_seed
from experiments.configs.tail2x2 import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm_select

CONFIGS = [multi("tx_cap", same_seed(fedgm_select.estimate_multi),
                 ["FedLW", "FedLWcap20", "FedLWcap25", "FedMaha", "FedGrid"],
                 select="outcome", rule="1se", prognostic=False, empty="all", ba_models=("binned_t",),
                 target="ATT", lasso_weights=True, lw_caps=(0.20, 0.25), gamma_grid=GAMMA_GRID, **FIX)]
