"""docs/fedgm_capped_search.md (ist): the phase-2 search arm with the GA capped at
1, 2, 5, 10, 20 generations; reps 350-449; local (baseline: results/fedgm_replacement_ist_local, fgms_sel, also local).

    python experiments/run.py experiments/configs/fedgm_capped_ist.py --reps 350-449 \
        --jobs 7 --out results/fedgm_capped_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import capped_configs

CONFIGS = capped_configs()
