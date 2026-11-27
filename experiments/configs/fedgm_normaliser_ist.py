"""docs/fedgm_normaliser.md (ist): the four normalisers in the phase-2 search pipeline;
reps 350-449.

    python experiments/run.py experiments/configs/fedgm_normaliser_ist.py --reps 350-449 \
        --jobs 7 --out results/fedgm_normaliser_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import normaliser_configs

CONFIGS = normaliser_configs()
