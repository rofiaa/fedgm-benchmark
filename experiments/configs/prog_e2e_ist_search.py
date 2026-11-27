"""docs/prognostic_privacy.md phase 2, ist, search arms (Fed-GenMatch GA); reps 350-449.

    python experiments/run.py experiments/configs/prog_e2e_ist_search.py --reps 350-449 \
        --jobs 7 --out results/prog_e2e_ist_search
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import search_configs

CONFIGS = search_configs()
