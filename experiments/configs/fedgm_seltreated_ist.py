"""docs/fedgm_selection.md, Part III (ist): covariate selection by an outcome LASSO
among the controls vs among the treated (free under the single-arm assumption), equal
weights; reps 350-449.

    python experiments/run.py experiments/configs/fedgm_seltreated_ist.py --reps 350-449 \
        --jobs 2 --out results/fedgm_seltreated_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import seltreated_configs

CONFIGS = seltreated_configs()
