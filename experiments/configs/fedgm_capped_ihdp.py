"""docs/fedgm_capped_search.md (ihdp): the phase-2 search arm with the GA capped at
1, 2, 5, 10, 20 generations; reps 0-99; local (baseline: results/fedgm_normaliser_ihdp, nm_pdiag, also local).

    python experiments/run.py experiments/configs/fedgm_capped_ihdp.py --reps 0-99 \
        --jobs 7 --out results/fedgm_capped_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import capped_configs

CONFIGS = capped_configs()
