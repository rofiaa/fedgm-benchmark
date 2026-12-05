"""docs/fedgm_heavytail.md: the long-tailed simulation of N20, same datasets. Narval."""

from experiments.configs.heavytail_common import proposal_and_ours, references
from experiments.configs.longtail import BASE_SEED, SCENARIOS  # noqa: F401

CONFIGS = proposal_and_ours() + references()
