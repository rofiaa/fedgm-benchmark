"""docs/fedgm_objective.md, Part III (ihdp): treated-SD denominator (fgms_td), paired with
fgms_sel in results/prog_e2e_ihdp_search; reps 0-99.

    python experiments/run.py experiments/configs/fedgm_treated_sd_ihdp.py --reps 0-99 \
        --jobs 7 --out results/fedgm_treated_sd_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import treated_sd_configs

CONFIGS = treated_sd_configs()
