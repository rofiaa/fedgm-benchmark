"""Fed-GenMatch with replacement / a reuse cap (docs/fedgm_protocol_options.md, experiment 1).

The draft's design (treated_raw normaliser, GA defaults) with each control used at most c
times (c = 2, 4) or with replacement (c unlimited: each site can match locally, option O1).
Same datasets and seeds as results/fedgm_ablation, whose fedgm_treated_raw arm is c = 1
(without replacement); rows pair by (scenario, rep).

    python experiments/run.py experiments/configs/fedgm_reuse.py --reps 0-99 --jobs 4 \
        --out results/fedgm_reuse
"""

from experiments.configs.fedgm_ablation import BASE_SEED, SCENARIOS, TARGET  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm

CONFIGS = [multi(f"fedgm_treated_raw_reuse{name}", fedgm.estimate_multi,
                 list(fedgm.ESTIMANDS), sigma="treated_raw", target=TARGET, reuse=c)
           for name, c in (("inf", None), ("2", 2), ("4", 4))]
