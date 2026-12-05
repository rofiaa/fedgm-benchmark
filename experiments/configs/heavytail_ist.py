"""docs/fedgm_heavytail.md (ist): the proposal and ours on a previous benchmark. Narval."""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.heavytail_common import proposal_and_ours

CONFIGS = proposal_and_ours()
