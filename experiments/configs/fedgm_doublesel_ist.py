"""docs/fedgm_selection.md, Part IV (ist): outcome LASSO vs double selection vs
outcome-adaptive LASSO, equal weights, current pipeline."""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import doublesel_configs

CONFIGS = doublesel_configs()
