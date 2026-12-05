"""docs/fedgm_heavytail.md: ACIC covariates with 4 tail levels, reps 0-99. Narval."""

from functools import partial

import numpy as np

from experiments.configs.heavytail_common import proposal_and_ours, references
from experiments.harness import Scenario
from src.dgps import heavytail

BASE_SEED = 20261204
SCENARIOS = [Scenario(name=n, truth=lambda n, seed: (np.nan, np.nan), by_rep=True,
                      generate=partial(heavytail.generate, alpha=a))
             for n, a in (("tail_1.5", 1.5), ("tail_2", 2.0), ("tail_3", 3.0), ("normal", None))]
CONFIGS = proposal_and_ours() + references()
