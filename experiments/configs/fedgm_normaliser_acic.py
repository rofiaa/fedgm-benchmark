"""docs/fedgm_normaliser.md (acic): the four normalisers in the phase-2 search pipeline;
reps 30-49.

    python experiments/run.py experiments/configs/fedgm_normaliser_acic.py --reps 30-49 \
        --jobs 7 --out results/fedgm_normaliser_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import normaliser_configs

CONFIGS = normaliser_configs()
