"""docs/prognostic_privacy.md phase 2, ihdp, fast arms (FedDSM; Fed-GenMatch w = 1); reps 0-99.

    python experiments/run.py experiments/configs/prog_e2e_ihdp.py --reps 0-99 \
        --jobs 7 --out results/prog_e2e_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401  (X1..X25 incl. site dummies)
from experiments.configs.prog_e2e_common import fast_configs

CONFIGS = fast_configs()
