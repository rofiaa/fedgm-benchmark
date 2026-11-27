"""Objective ablation, Part I (docs/fedgm_objective.md): does the draft's eq. 11
denominator inflate the matched controls' variances? Bret Nestor's design as in N15/G4
(S_t normaliser, 1:1 without replacement, all X), one change: the SMD denominator.

The config ids, datasets and BASE_SEED are those of results/fedgm_ablation
(fedgm_treated_raw, feddsm_x) and results/fedgm_select_fix (fgs_den_all), so every
match is reproduced exactly; the rerun only adds the diag_* extras (checked by
experiments/compare_fedgm_objective.py against the stored estimates).

    python experiments/run.py experiments/configs/fedgm_objective.py --reps 0-99 \
        --jobs 7 --out results/fedgm_objective
"""

from experiments.configs.fedgm_ablation import BASE_SEED, SCENARIOS, TARGET  # noqa: F401
from experiments.harness import multi
from src.estimators import feddsm, fedgm

EST = list(fedgm.ESTIMANDS)                     # FedGM (search) and FedMaha (w = 1)

CONFIGS = [
    multi("fedgm_treated_raw", fedgm.estimate_multi, EST, sigma="treated_raw",
          target=TARGET),                                        # A: draft, eq. 11
    multi("fgs_den_all", fedgm.estimate_multi, EST, sigma="treated_raw",
          smd_den="pooled", target=TARGET),                      # B: fixed denominator
    multi("feddsm_x", feddsm.estimate_multi, list(feddsm.ESTIMANDS), target=TARGET,
          ps="x"),                                               # reference
]
