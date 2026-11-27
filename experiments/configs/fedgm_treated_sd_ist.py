"""docs/fedgm_objective.md, Part III (ist): treated-SD denominator (fgms_td), paired with
fgms_sel in results/prog_e2e_ist_search; reps 350-449.

    python experiments/run.py experiments/configs/fedgm_treated_sd_ist.py --reps 350-449 \
        --jobs 7 --out results/fedgm_treated_sd_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import treated_sd_configs

CONFIGS = treated_sd_configs()
