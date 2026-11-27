"""docs/prognostic_privacy.md phase 2, acic, search arms (Fed-GenMatch GA); reps 30-49.

    python experiments/run.py experiments/configs/prog_e2e_acic_search.py --reps 30-49 \
        --jobs 7 --out results/prog_e2e_acic_search
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import search_configs

CONFIGS = search_configs()
