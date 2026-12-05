"""docs/fedgm_calibration.md (ist): entropy balancing alone and as a calibration of
Fed-GenMatch's matched controls (no search), reps 350-449.

    python experiments/run.py experiments/configs/fedgm_calibration_ist.py --reps 350-449 \
        --jobs 4 --out results/fedgm_calibration_ist
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import calibration_configs

CONFIGS = calibration_configs()
