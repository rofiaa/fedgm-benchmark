"""docs/fedgm_tail2x2.md: tail type x outcome shape on ACIC covariates, reps 0-99. Narval.

Arms (one seed per dataset, ATT, 4 matches with replacement, binned_t correction):
  tx_cold  full search (FedGM), no search (FedLW) and every stopping rule read off the same search
  tx_warm  warm-started search with the stopping rules (the candidate: Stop_k0.25_w2)
  tx_diag  the outcome model alone ("Reg") plus the outcome-fit check and LASSO retention:
           r2_lin = 1 - min CV MSE of the linear LASSO of Y on X among controls / Var(Y_c);
           r2_binned = the same for the cross-fitted binned_t score; dr2 = r2_binned - r2_lin;
           sel_<X> = 1 if the 1-SE outcome LASSO keeps tail covariate X.
"""

import time
from dataclasses import replace
from functools import partial

import numpy as np

from experiments.configs.prog_e2e_common import FIX, same_seed, stopping_configs
from experiments.harness import Scenario, multi
from src.dgps import heavytail
from src.estimators.balance import max_abs_smd
from src.estimators.prognostic import lasso_select
from src.estimators.prognostic_private import control_score_private

BASE_SEED = 20261205
SCENARIOS = [Scenario(name=f"{t}_{s}", truth=lambda n, seed: (np.nan, np.nan), by_rep=True,
                      generate=partial(heavytail.generate_2x2, tails=t, shape=s))
             for t in heavytail.TAILS_2X2 for s in heavytail.SHAPES_2X2]


def diag_multi(df, estimands, seed=None, **_):
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import KFold
    t0 = time.perf_counter()
    cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, W, Y = df[cols].to_numpy(float), df.W.to_numpy(int), df.Y.to_numpy(float)
    s_fold, s_cv = (int(v) for v in np.random.SeedSequence(seed).generate_state(3)[1:])
    m0, _ = control_score_private(X, Y, W, df.H.to_numpy(int), s_fold, "binned_t", level="L1")
    c = W == 0
    Xc, Yc = X[c], Y[c]
    sd = Xc.std(0)
    Zc = (Xc[:, sd > 0] - Xc[:, sd > 0].mean(0)) / sd[sd > 0]
    fit = LassoCV(cv=KFold(5, shuffle=True, random_state=s_cv % 2**31), n_alphas=50,
                  max_iter=20000).fit(Zc, Yc)
    r2_lin = 1 - fit.mse_path_.mean(1).min() / Yc.var()
    r2_bin = 1 - np.mean((Yc - m0[c]) ** 2) / Yc.var()
    kept = set(lasso_select(Xc, Yc, "linear", seed=s_cv % 2**31, rule="1se"))
    sel = {f"sel_{v}": float(cols.index(v) in kept) for v in heavytail.TAIL}
    return {"Reg": dict(tau=float((Y - m0)[W == 1].mean()), se=float("nan"), se_method="none",
                        max_smd=max_abs_smd(df[cols], W, np.ones(len(df))),
                        runtime=time.perf_counter() - t0, r2_lin=float(r2_lin),
                        r2_binned=float(r2_bin), dr2=float(r2_bin - r2_lin), **sel)}


cold, warm = stopping_configs()
CONFIGS = [replace(cold, config_id="tx_cold"), replace(warm, config_id="tx_warm"),
           multi("tx_diag", same_seed(diag_multi), ["Reg"])]
