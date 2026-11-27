"""docs/fedgm_replacement.md (ist, local run): the three replacement arms plus the baseline
fgms_sel, all on one machine (the GA search is not bit-identical across machines, so the
Narval baseline cannot be paired with local arms); reps 350-449.

    python experiments/run.py experiments/configs/fedgm_replacement_ist_local.py \
        --reps 350-449 --jobs 7 --out results/fedgm_replacement_ist_local
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import replacement_configs, search_configs

CONFIGS = [c for c in search_configs() if c.config_id == "fgms_sel"] + replacement_configs()
