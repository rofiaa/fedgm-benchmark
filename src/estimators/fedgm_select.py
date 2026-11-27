"""Fed-GenMatch with covariate selection and a prognostic score (Prof. Chen's suggestion,
2026-11-20; design fixed in docs/fedgm_selection.md before the run).

Before the weight search, choose what to match on:
  select = "none"     all covariates (the draft's design)
           "outcome"  covariates with a non-zero coefficient in a cross-validated linear
                      LASSO of Y on X among the controls (outcome side only)
           "double"   union of the outcome LASSO and a cross-validated L1-logistic
                      LASSO of W on X (double selection: confounders that predict
                      treatment strongly but the outcome weakly are kept)
  rule = "min" | "1se"  the CV penalty: minimum CV loss, or the sparser one-SE rule
           "oal"      covariates with a non-zero coefficient in the outcome-adaptive
                      LASSO PS (Shortreed & Ertefaie 2017; src/estimators/propensity):
                      confounders and outcome predictors kept, treatment-only
                      covariates penalized out (added 2026-11-21, docs/fedgm_ps_prog.md)
  prognostic = True   add m̂0, FedDSM's cross-fitted quadratic prognostic score
                      (src/estimators/prognostic.control_score), as one more matching
                      variable with its own weight in the search.
  ps = "none"         no PS among the matching variables (G3/G4 runs)
       "logistic"     add logit ê from FedDSM's PS (linear logistic on all covariates,
                      distributed Newton, ê clipped to [1e-8, 1 − 1e-8])
       "rqda"         add logit ê from regularized QDA on the matching covariates
       "oal"          add logit ê from the outcome-adaptive LASSO
  prog_model = "quad"           m̂0 = FedDSM's least-squares score (default; G3/G4 runs)
               "quad_ridge" / "binned_t"  prognostic_private at L1 (secure aggregation,
                                minimum cell size; docs/prognostic_privacy.md); also used
                                for the bias adjustment, even with prognostic=False
               "lasso_logistic" L1-logistic of death on the same basis (log-odds scale)
               "cox_lasso"      L1 Cox on the same basis, time = df["T0"] (IST's TD,
                                ist.load(with_time=True)), event = Y (log-hazard scale)
               All cross-fitted over the same site-wise folds (prognostic.py).
  match_x = False     match on the scores only (m̂0 and/or the PS), no covariates
  ba_models           extra outcome-scale scores (e.g. ("quad", "binned_t")): for each
                      base estimand requested (FedGM / FedMaha) and model k, the estimand
                      "<base>-BA@k" adjusts the *same* matches with that score, computed
                      from the match counts (unit_weights), so one search serves all.
  empty = "nan"       a selection that keeps no covariate gives NaN ("nothing selected")
          "all"       ... falls back to all covariates (G7; extra selection_empty=True)
  estimands may include fedgm.BA_ESTIMANDS ("FedGM-BA", "FedMaha-BA"): the same matches,
  bias-adjusted by FedDSM's least-squares m̂0 (whatever prog_model is matched on).
  m (matches per treated) and reuse (None = with replacement) pass through to fedgm.
Then fedgm.estimate_multi runs unchanged on those variables (draft normaliser S_t of the
matching variables, max |SMD| objective over them, GA). max_smd is over all covariates.

Run centrally. Federation: the outcome LASSO and m̂0 need summed X'X/X'Y-type statistics
(securely aggregated: findings_feddsm D2/D3); the treatment LASSO needs a distributed
L1-logistic fit; neither is implemented as a protocol yet.

Seeds: one `seed` split by np.random.SeedSequence into (GA, prognostic folds, LASSO CV).
The PS fits and the outcome-adaptive LASSO are deterministic.

Cost extras (for the runtime assessment): t_select, t_prognostic, t_ps (s), and
presearch_rounds, the federated rounds before the search: pooled SD 1 (with
smd_den="pooled" or sigma="pooled_diag"), m̂0 1, logistic PS = Newton iterations,
RQDA 1, outcome-adaptive LASSO 1 (outcome OLS) + function evaluations over its grid +
one weighted-mean round per grid point, penalized prognostic scores their function
evaluations (CV included). The search adds n_evals rounds. These are counts for a
naive protocol, an upper bound, not a designed one.
"""

import time

import numpy as np
import pandas as pd

from src.estimators import fedgm
from src.estimators.prognostic import (PROG_MODELS, control_score, lasso_select,
                                       penalized_control_score)
from src.estimators.prognostic_private import PRIVATE_MODELS, control_score_private
from src.estimators.propensity import (clipped_logit, fed_logistic_newton,
                                       OAL_EXPONENTS, outcome_adaptive_lasso, rqda_logit)

SELECTIONS = ("none", "outcome", "double", "oal")
PS_MODELS = ("none", "logistic", "rqda", "oal")


def estimate_multi(df, estimands=fedgm.ESTIMANDS, select="double", prognostic=True,
                   rule="min", seed=None, target="ATT", ps="none", match_x=True,
                   prog_model="quad", empty="nan", ba_models=(), **fedgm_cfg):
    """{estimand: result} as fedgm.estimate_multi, plus extras: select, prognostic,
    rule, ps, match_x, selected (covariate names), n_selected, n_selected_outcome,
    n_selected_treatment, prognostic_basis, selection_runtime (all pre-search work),
    t_select, t_prognostic, t_ps, presearch_rounds, and per PS model ps_iterations,
    rqda_shrinkage_t / _c, oal_exponent, oal_wamd, oal_fevals."""
    if select not in SELECTIONS:
        raise ValueError(f"select must be one of {SELECTIONS}")
    if empty not in ("nan", "all"):
        raise ValueError("empty must be 'nan' or 'all'")
    if ps not in PS_MODELS:
        raise ValueError(f"ps must be one of {PS_MODELS}")
    if prog_model not in PROG_MODELS + PRIVATE_MODELS:
        raise ValueError(f"prog_model must be one of {PROG_MODELS + PRIVATE_MODELS}")
    t0 = time.perf_counter()
    s_ga, s_fold, s_cv = np.random.SeedSequence(seed).generate_state(3)
    x_cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X = df[x_cols].to_numpy(float)
    W, Y = df["W"].to_numpy(int), df["Y"].to_numpy(float)
    H = df["H"].to_numpy(int) if "H" in df else np.zeros(len(df), int)

    sel_y = sel_w = np.arange(len(x_cols))
    more, rounds = {}, 0
    if fedgm_cfg.get("smd_den") == "pooled" or fedgm_cfg.get("sigma") == "pooled_diag":
        rounds += 1
    if "oal" in (select, ps):
        oal = outcome_adaptive_lasso(X, W, Y, target=target)
        more.update(oal_exponent=oal["exponent"], oal_wamd=oal["wamd"],
                    oal_fevals=oal["fevals"], oal_n_selected=len(oal["selected"]))
        rounds += 1 + oal["fevals"] + len(OAL_EXPONENTS)
    if select == "oal":
        sel_y, sel_w = oal["selected"], np.array([], int)
    elif select in ("outcome", "double"):
        sel_y = lasso_select(X[W == 0], Y[W == 0], "linear", seed=int(s_cv) % 2**31,
                             rule=rule)
        sel_w = (lasso_select(X, W, "logistic", seed=int(s_cv) % 2**31,
                              rule=rule)
                 if select == "double" else np.array([], int))
    chosen = sorted(set(sel_y) | set(sel_w))
    more["selection_empty"] = select != "none" and not chosen
    if more["selection_empty"] and empty == "all":   # G7: fall back to all covariates
        chosen = list(range(len(x_cols)))
    t_select = time.perf_counter() - t0
    Z = pd.DataFrame(X[:, chosen], columns=[x_cols[j] for j in chosen], index=df.index)
    if not match_x:
        Z = Z.iloc[:, :0]
    n_basis, t1 = None, time.perf_counter()
    if prognostic and prog_model == "quad":
        m0, n_basis = control_score(X, Y, W, H, seed=int(s_fold))
        rounds += 1
    elif prog_model in PRIVATE_MODELS and (prognostic or any(
            e in fedgm.BA_ESTIMANDS for e in estimands)):
        m0, info = control_score_private(X, Y, W, H, int(s_fold), prog_model, level="L1")
        n_basis = info["p"]
        more.update(prog_lambda=info["lam"])
        rounds += 1
    elif prognostic:
        T = df["T0"].to_numpy(float) if prog_model == "cox_lasso" else None
        m0, info = penalized_control_score(X, Y, W, H, seed=int(s_fold), model=prog_model, T=T)
        n_basis = info["basis"]
        more.update(prog_lambda=info["lam"], prog_n_nonzero=info["n_nonzero"],
                    prog_fevals=info["fevals"])
        rounds += info["fevals"]
    want_ba = any(e in fedgm.BA_ESTIMANDS for e in estimands)
    if want_ba:
        # BA needs outcome-scale predictions: always FedDSM's least-squares m̂0 (the
        # matching score itself when prog_model="quad"; otherwise fitted for BA only)
        if (prognostic and prog_model == "quad") or prog_model in PRIVATE_MODELS:
            m_ba = m0                # outcome-scale scores serve the adjustment directly
        else:
            m_ba, _ = control_score(X, Y, W, H, seed=int(s_fold))
            rounds += 1
        fedgm_cfg = dict(fedgm_cfg, bias_adjust=m_ba)
        rounds += 1                  # the residual sum over the matched controls
    if prognostic:
        Z["m0"] = m0
    t_prog, t2 = time.perf_counter() - t1, time.perf_counter()
    if ps == "logistic":
        lp, more["ps_iterations"] = fed_logistic_newton(X, W, H)
        rounds += more["ps_iterations"]
    elif ps == "rqda":
        lp, sh = (rqda_logit(X[:, chosen], W) if chosen else
                  (np.full(len(W), np.log(W.mean() / (1 - W.mean()))),
                   dict(shrinkage_t=np.nan, shrinkage_c=np.nan)))
        more.update(rqda_shrinkage_t=sh["shrinkage_t"], rqda_shrinkage_c=sh["shrinkage_c"])
        rounds += 1
    elif ps == "oal":
        lp = oal["logit"]
    if ps != "none":
        Z["ps_logit"] = clipped_logit(lp)
    t_ps = time.perf_counter() - t2
    extras = dict(select=select, prognostic=prognostic, prog_model=prog_model, rule=rule,
                  ps=ps, match_x=match_x,
                  t_select=t_select, t_prognostic=t_prog, t_ps=t_ps,
                  presearch_rounds=rounds, **more,
                  selected=[x_cols[j] for j in chosen] if match_x else [],
                  n_selected=len(chosen) if match_x else 0,
                  n_selected_outcome=len(sel_y) if select != "none" else None,
                  n_selected_treatment=len(sel_w) if select == "double" else None,
                  prognostic_basis=n_basis, selection_runtime=time.perf_counter() - t0)
    if Z.shape[1] == 0:
        return {e: dict(tau=float("nan"), se=float("nan"), se_method="none",
                        max_smd=float("nan"), runtime=time.perf_counter() - t0,
                        undefined_reason="nothing selected", **extras) for e in estimands}
    for k in ba_models:
        if k != "quad" and k not in PRIVATE_MODELS:
            raise ValueError("ba_models must be 'quad' or private (outcome-scale) models")
    extra_ba = {}
    for k in ba_models:
        t3 = time.perf_counter()
        extra_ba[k] = (control_score(X, Y, W, H, seed=int(s_fold))[0] if k == "quad" else
                       control_score_private(X, Y, W, H, int(s_fold), k, level="L1")[0])
        more[f"t_ba_{k}"] = time.perf_counter() - t3
    out = fedgm.estimate_multi(df, estimands, seed=int(s_ga), target=target,
                               match_on=Z, **fedgm_cfg)
    for base in [e for e in estimands if e in fedgm.ESTIMANDS]:
        uw = out[base]["unit_weights"].to_numpy()
        for k, mk in extra_ba.items():       # τ̂ − [mean_t m̂0 − Σ_c K_c m̂0_c / Σ_c K_c]
            c = W == 0
            adj = mk[W == 1].mean() - np.sum(uw[c] * mk[c]) / np.sum(uw[c])
            out[f"{base}-BA@{k}"] = dict(out[base], tau=out[base]["tau"] - float(adj),
                                         bias_adjusted=True, ba_model=k)
    for r in out.values():
        r["runtime"] += extras["selection_runtime"]
        r.update(extras)
    return out
