"""docs/fedgm_replacement.md (ist): 1 or 4 matches, with or without replacement, in the
phase-2 search pipeline; reps 350-449.

    python experiments/run.py experiments/configs/fedgm_replacement_ist.py --reps 350-449 \
        --jobs 7 --out results/fedgm_replacement_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import replacement_configs

CONFIGS = replacement_configs()
