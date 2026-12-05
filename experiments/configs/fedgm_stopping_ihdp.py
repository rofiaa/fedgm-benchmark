"""docs/fedgm_stopping.md (ihdp): stopping rules for the genetic search. Narval."""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import stopping_configs

CONFIGS = stopping_configs()
