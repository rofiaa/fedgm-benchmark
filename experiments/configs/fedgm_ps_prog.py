"""Fed-GenMatch with a propensity score and a prognostic score among the matching
variables: which PS model and which prognostic model (docs/fedgm_ps_prog.md, fixed
2026-11-21 before the run).

Fresh IST single-arm datasets (reps 100-299; G3/G4 used 0-99), with T0 (days to death or
censoring, controls only) for the Cox score. The draft and FedDSM run on the same
datasets, so every comparison is paired.

    python experiments/run.py experiments/configs/fedgm_ps_prog.py --reps 100-199 --jobs 6 \
        --out results/fedgm_ps_prog
"""

from functools import partial

import numpy as np

from experiments.configs.fedgm_ablation import BASE_SEED, TARGET  # noqa: F401
from experiments.harness import Scenario, multi
from src.dgps import ist
from src.estimators import feddsm, fedgm, fedgm_select


def _scenario(name, n_treated=None):
    return Scenario(name=name, by_rep=True, truth=lambda n, seed: (np.nan, np.nan),
                    generate=partial(ist.load, scenario="single_arm", target=TARGET,
                                     n_treated=n_treated, with_time=True))


SCENARIOS = [_scenario("single_arm"), _scenario("single_arm_nt50", n_treated=50)]

FIX = dict(sigma="pooled_diag", smd_den="pooled")   # G4's corrections, in every arm

ARMS = {  # config_id: (select, match_x, prog_model, ps)
    # all 31 covariates + m̂0 + PS; centre = FedDSM's two scores (quad, logistic)
    "fpp_x_quad_none": ("none", True, "quad", "none"),        # G3/G4's chosen arm
    "fpp_x_quad_logit": ("none", True, "quad", "logistic"),   # centre
    "fpp_x_quad_rqda": ("none", True, "quad", "rqda"),
    "fpp_x_quad_oal": ("none", True, "quad", "oal"),
    "fpp_x_lasso_logit": ("none", True, "lasso_logistic", "logistic"),
    "fpp_x_cox_logit": ("none", True, "cox_lasso", "logistic"),
    "fpp_oalx_quad_logit": ("oal", True, "quad", "logistic"),  # OAL-selected covariates
    # the two scores only (no covariates): FedDSM's inputs, Fed-GenMatch's matching
    "fpp_s_quad_logit": ("none", False, "quad", "logistic"),
    "fpp_s_quad_rqda": ("none", False, "quad", "rqda"),
    "fpp_s_quad_oal": ("none", False, "quad", "oal"),
    "fpp_s_lasso_logit": ("none", False, "lasso_logistic", "logistic"),
    "fpp_s_cox_logit": ("none", False, "cox_lasso", "logistic"),
}

CONFIGS = [multi(name, fedgm_select.estimate_multi, list(fedgm.ESTIMANDS), select=s,
                 match_x=mx, prog_model=pm, ps=ps, prognostic=True, target=TARGET, **FIX)
           for name, (s, mx, pm, ps) in ARMS.items()] + [
    multi("fedgm_treated_raw", fedgm.estimate_multi, list(fedgm.ESTIMANDS),
          sigma="treated_raw", target=TARGET),                                  # the draft
    multi("feddsm_x", feddsm.estimate_multi, list(feddsm.ESTIMANDS), target=TARGET, ps="x"),
]
