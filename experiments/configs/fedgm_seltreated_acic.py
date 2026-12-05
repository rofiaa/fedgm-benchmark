"""docs/fedgm_selection.md, Part III (acic): covariate selection by an outcome LASSO
among the controls vs among the treated (free under the single-arm assumption), equal
weights; reps 30-49.

    python experiments/run.py experiments/configs/fedgm_seltreated_acic.py --reps 30-49 \
        --jobs 2 --out results/fedgm_seltreated_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import seltreated_configs

CONFIGS = seltreated_configs()
