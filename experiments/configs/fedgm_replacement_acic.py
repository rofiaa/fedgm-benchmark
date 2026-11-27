"""docs/fedgm_replacement.md (acic): 1 or 4 matches, with or without replacement, in the
phase-2 search pipeline; reps 30-49.

    python experiments/run.py experiments/configs/fedgm_replacement_acic.py --reps 30-49 \
        --jobs 7 --out results/fedgm_replacement_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import replacement_configs

CONFIGS = replacement_configs()
