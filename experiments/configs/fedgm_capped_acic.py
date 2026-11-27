"""docs/fedgm_capped_search.md (acic): the phase-2 search arm with the GA capped at
1, 2, 5, 10, 20 generations; reps 30-49; Narval (baseline: results/prog_e2e_acic_search, fgms_sel, also Narval).

    python experiments/run.py experiments/configs/fedgm_capped_acic.py --reps 30-49 \
        --jobs 7 --out results/fedgm_capped_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import capped_configs

CONFIGS = capped_configs()
