"""docs/prognostic_privacy.md phase 2, acic, fast arms (FedDSM; Fed-GenMatch w = 1); reps 30-49.

    python experiments/run.py experiments/configs/prog_e2e_acic.py --reps 30-49 \
        --jobs 7 --out results/prog_e2e_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import fast_configs

CONFIGS = fast_configs()
