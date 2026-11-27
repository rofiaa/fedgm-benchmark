"""docs/prognostic_privacy.md phase 2, ihdp, search arms (Fed-GenMatch GA); reps 0-99.

    python experiments/run.py experiments/configs/prog_e2e_ihdp_search.py --reps 0-99 \
        --jobs 7 --out results/prog_e2e_ihdp_search
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401  (X1..X25 incl. site dummies)
from experiments.configs.prog_e2e_common import search_configs

CONFIGS = search_configs()
