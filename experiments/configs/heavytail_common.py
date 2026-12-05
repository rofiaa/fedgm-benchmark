"""Arms of docs/fedgm_heavytail.md. One seed per dataset (same_seed), so every arm pairs."""

import time

import numpy as np

from experiments.configs.prog_e2e_common import FIX, same_seed
from experiments.harness import multi
from src.estimators import feddsm, fedgm_select, pooled_ps
from src.estimators.balance import max_abs_smd
from src.estimators.prognostic_private import control_score_private

SEL = dict(select="outcome", rule="1se", prognostic=False, empty="all", target="ATT")
BA = ("binned_t", "huber_ridge")
# the proposal's stopping rule: first generation improving by less than 0.01 / sqrt(n_t)
PROPOSED = dict(pop_size=50, wait_generations=1, tol_kappa=0.01 / np.sqrt(1.25))


def reg_multi(df, estimands, seed=None, **_):
    """The outcome model alone: mean over the treated of Y - m0 (binned_t, all covariates)."""
    t0 = time.perf_counter()
    cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    W, Y = df.W.to_numpy(int), df.Y.to_numpy(float)
    fold = int(np.random.SeedSequence(seed).generate_state(3)[1])
    m0, _ = control_score_private(df[cols].to_numpy(float), Y, W, df.H.to_numpy(int), fold,
                                  "binned_t", level="L1")
    return {"Reg": dict(tau=float((Y - m0)[W == 1].mean()), se=float("nan"), se_method="none",
                        max_smd=max_abs_smd(df[cols], W, np.ones(len(df))),
                        runtime=time.perf_counter() - t0)}


def proposal_and_ours():
    f = same_seed(fedgm_select.estimate_multi)
    prop = dict(SEL, ba_models=BA, objective="w1_binned", warm_start=True, warm_power=0.5, se=True,
                ga_params=PROPOSED, **dict(FIX, sigma="identity"))
    return [multi("ht_ns", f, ["FedGM"], x_transform="ns", **prop),
            multi("ht_iqr", f, ["FedGM"], x_transform="iqr", **prop),
            multi("ht_cur", f, ["FedGM", "FedLW", "FedMaha"], ba_models=BA, objective="w1_binned",
                  warm_start=True, lasso_weights=True, se=True,
                  ga_params=dict(wait_generations=2, tol_kappa=0.25), **SEL, **FIX),
            multi("ht_reg", same_seed(reg_multi), ["Reg"])]


def references():
    """New data only: the current full search and the comparators."""
    return [multi("ht_full", same_seed(fedgm_select.estimate_multi), ["FedGM"],
                  ba_models=("binned_t",), se=True, **SEL, **FIX),
            multi("ht_dsm", same_seed(feddsm.estimate_multi), ["FedDSM"], target="ATT", ps="x",
                  score="binned_t"),
            multi("ht_ps", pooled_ps.estimate_multi, ["ATT-IPW-Hajek_pooled", "ATT-AIPW"])]
