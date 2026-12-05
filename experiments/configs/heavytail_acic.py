"""docs/fedgm_heavytail.md (acic): the proposal and ours on a previous benchmark. Narval."""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.heavytail_common import proposal_and_ours

CONFIGS = proposal_and_ours()
