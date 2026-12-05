"""docs/fedgm_calibration.md (ihdp): entropy balancing alone and as a calibration of
Fed-GenMatch's matched controls (no search), reps 0-99.

    python experiments/run.py experiments/configs/fedgm_calibration_ihdp.py --reps 0-99 \
        --jobs 4 --out results/fedgm_calibration_ihdp
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import calibration_configs

CONFIGS = calibration_configs()
