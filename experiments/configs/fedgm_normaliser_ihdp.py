"""docs/fedgm_normaliser.md (ihdp): the four normalisers in the phase-2 search pipeline;
reps 0-99.

    python experiments/run.py experiments/configs/fedgm_normaliser_ihdp.py --reps 0-99 \
        --jobs 7 --out results/fedgm_normaliser_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import normaliser_configs

CONFIGS = normaliser_configs()
