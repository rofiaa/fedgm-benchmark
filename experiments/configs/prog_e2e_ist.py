"""docs/prognostic_privacy.md phase 2, ist, fast arms (FedDSM; Fed-GenMatch w = 1); reps 350-449.

    python experiments/run.py experiments/configs/prog_e2e_ist.py --reps 350-449 \
        --jobs 7 --out results/prog_e2e_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import fast_configs

CONFIGS = fast_configs()
