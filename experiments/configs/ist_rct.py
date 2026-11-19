"""IST real-treatment check, ATE (src/dgps/ist.load_rct; design in docs/ist_design.md,
"Real-treatment check"): the real randomised aspirin arm and real 6-month death, made
observational by randomised-trial subsampling. The truth is the trial's own estimate on
the 14,231 patients (SE 0.7 pp), shared by every replication, so this checks for gross
bias; it cannot rank methods whose errors differ by less than that SE.

    python experiments/run.py experiments/configs/ist_rct.py --reps 0-99 --jobs 1 \
        --out results/ist_rct --configs feddsm_x feddsm_site fed_fedavg fed_nn \
        meta_logistic pooled_logistic flex_ref
GenMatch (gm_xps) runs on Narval.
"""

from functools import partial

import numpy as np

from experiments.configs.ist import configs
from experiments.harness import Scenario
from src.dgps import ist

BASE_SEED = 20261118
TARGET = "ATE"


def scenarios(target):
    return [Scenario(name="rct_osrct", generate=partial(ist.load_rct, target=target),
                     truth=lambda n, seed: (np.nan, np.nan), by_rep=True)]


SCENARIOS = scenarios(TARGET)
CONFIGS = configs(TARGET)
