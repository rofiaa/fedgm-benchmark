"""docs/fedgm_objective.md, Part III (acic): treated-SD denominator (fgms_td), paired with
fgms_sel in results/prog_e2e_acic_search; reps 30-49.

    python experiments/run.py experiments/configs/fedgm_treated_sd_acic.py --reps 30-49 \
        --jobs 7 --out results/fedgm_treated_sd_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import treated_sd_configs

CONFIGS = treated_sd_configs()
