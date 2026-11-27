"""docs/fedgm_replacement.md (ihdp): 1 or 4 matches, with or without replacement, in the
phase-2 search pipeline; reps 0-99.

    python experiments/run.py experiments/configs/fedgm_replacement_ihdp.py --reps 0-99 \
        --jobs 7 --out results/fedgm_replacement_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import replacement_configs

CONFIGS = replacement_configs()
