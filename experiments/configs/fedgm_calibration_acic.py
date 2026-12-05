"""docs/fedgm_calibration.md (acic): entropy balancing alone and as a calibration of
Fed-GenMatch's matched controls (no search), reps 30-49.

    python experiments/run.py experiments/configs/fedgm_calibration_acic.py --reps 30-49 \
        --jobs 4 --out results/fedgm_calibration_acic
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import calibration_configs

CONFIGS = calibration_configs()
