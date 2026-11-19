"""Bret Nestor's Fed-GenMatch on a multi-site benchmark: Khellaf et al. DGPs A and B (no / poor / good local overlap), ATT.

Under the protocol assumption that treated patients' covariates may be transmitted, the
draft's design runs on any dataset (the protocol is lossless, so it runs centrally; H is
ignored). Same datasets as the other methods (same scenario names and BASE_SEED), so rows
pair by (scenario, rep). The draft's normaliser (treated covariance) and GA defaults.
1:1 matching without replacement needs at least as many controls as treated; datasets
where it does not hold fail with that error and are reported as infeasible.

    python experiments/run.py experiments/configs/fedgm_authors_att.py --reps 0-29 --jobs 7 \
        --out results/fedgm_authors_att
"""

from experiments.configs.feddsm_authors_att import BASE_SEED, SCENARIOS  # noqa: F401  (same data as results/feddsm_authors_att)
from experiments.harness import multi
from src.estimators import fedgm

CONFIGS = [multi("fedgm_treated_raw", fedgm.estimate_multi, list(fedgm.ESTIMANDS),
                 sigma="treated_raw", target="ATT")]
