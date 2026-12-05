"""docs/fedgm_selection.md, Part III (ihdp): covariate selection by an outcome LASSO
among the controls vs among the treated (free under the single-arm assumption), equal
weights; reps 0-99.

    python experiments/run.py experiments/configs/fedgm_seltreated_ihdp.py --reps 0-99 \
        --jobs 2 --out results/fedgm_seltreated_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import seltreated_configs

CONFIGS = seltreated_configs()
