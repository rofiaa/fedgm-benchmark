"""docs/fedgm_selection.md, Part V (acic): outcome LASSO (1-SE) vs its union with raw |SMD| > 0.5 vs the
minimum-loss LASSO; equal weights, current pipeline."""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import union_configs

CONFIGS = union_configs()
