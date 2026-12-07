"""Fed-GenMatch with covariate selection and a prognostic score (Prof. Chen's suggestion,
2026-11-20; design fixed in docs/fedgm_selection.md before the run).

Before the weight search, choose what to match on:
  select = "none"     all covariates (the draft's design)
           "outcome"  covariates with a non-zero coefficient in a cross-validated linear
                      LASSO of Y on X among the controls (outcome side only)
           "outcome_treated"  the same LASSO among the treated (Y(1) on X): free under
                      the single-arm assumption (treated rows shareable), no control
                      release (added 2026-11-27, docs/fedgm_selection.md, Part III)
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
  calibrate, eb = ("sel", "all")  entropy balancing to the treated means of the selected /
                      all covariates: of the matched controls ("<base>-EB@s", a calibration
                      of the matches) or of all controls ("EB@s", no matching), each also
                      bias-adjusted per ba_models score (docs/fedgm_calibration.md,
                      `_entropy_rows`; added 2026-12-01).
  objective           the search's balance objective (fedgm.OBJECTIVES); "wsmd" weights each
                      matching covariate's |Δmean| by its outcome slope from the selection
                      LASSO (docs/fedgm_objective_swap.md, added 2026-12-02).
  lasso_weights=True  adds the no-search estimand "FedLW": distance weights (b_j s_j)^2,
                      b = the LASSO slopes, s = pooled SDs (equal weights after the all-X
                      fallback). Both need select="outcome" and matching on X only.
  lw_caps=(c, ...)    with lasso_weights: also "FedLWcap<100c>", FedLW's weights with no
                      covariate above a share c of the total (excess spread over the others in
                      proportion; equal weights if fewer than 1/c covariates); added 2026-12-06.
  Fewer search rounds (docs/fedgm_fewer_rounds.md, added 2026-12-03), with
  λ = (b_j s_j)^2 divided by its geometric mean (λ = 1 after the all-X fallback):
  warm_start=True     the "FedGM" GA starts around log10 λ (fedgm ga_init)
  gamma_grid=[...]    adds "FedGrid": w = λ^γ for each γ, the best by the global objective
  site_search=True    adds "FedSite": cold-start GA at each control site, best proposal
                      by the global objective (needs no slopes)
  Heavy-tailed covariates (docs/fedgm_heavytail.md, added 2026-12-04):
  x_transform = "ns" | "iqr"  every step uses covariates scaled by the treated distribution:
                      normal scores, or (x - median) / IQR; binary columns unchanged
  warm_power          the warm start is λ^warm_power (0.5 = |b_j s_j|, as proposed there)
  ba_models may include "huber_ridge" (src/estimators/huber_score.py)
  se=True             adds se_prop, se_pop, se_cond to the "-BA@k" rows (match_se)
  smd_union=c         adds to the selection every covariate whose raw |SMD| (pooled SD of the
                      unmatched sample) exceeds c: no extra round (the pooled SD's sums give the
                      control means). Extras union_added (names), n_union_added. Not defined with the
                      LASSO-slope options (an added covariate has no slope). Added 2026-12-06,
                      docs/fedgm_selection.md Part V.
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
from src.estimators.balance import match_diagnostics, max_abs_smd
from src.estimators.entropy_balance import eb_weights
from src.estimators.huber_score import huber_score
from src.estimators.match_se import att_standard_errors
from src.estimators.prognostic import (PROG_MODELS, control_score, lasso_select,
                                       penalized_control_score)
from src.estimators.prognostic_private import PRIVATE_MODELS, control_score_private
from src.estimators.propensity import (clipped_logit, fed_logistic_newton,
                                       OAL_EXPONENTS, outcome_adaptive_lasso, rqda_logit)

SELECTIONS = ("none", "outcome", "double", "oal", "outcome_treated")
PS_MODELS = ("none", "logistic", "rqda", "oal")
EB_COVARIATES = ("sel", "all")


def cap_shares(w, cap):
    """Weights rescaled to sum 1 with no entry above `cap`: capped entries set to cap, the rest
    of the mass spread over the others in proportion to w (water-filling). Equal weights if
    fewer than 1/cap entries are positive."""
    w = np.asarray(w, float)
    pos = w > 0
    if pos.sum() * cap <= 1:
        return pos / max(pos.sum(), 1)
    s = w / w.sum()
    capped = np.zeros(len(w), bool)
    while (s > cap + 1e-12).any():
        capped |= s > cap + 1e-12
        free = ~capped
        s = np.where(capped, cap, w * (1 - cap * capped.sum()) / w[free].sum())
    return s


def treated_scaling(X, W, kind):
    """Columns scaled by the treated distribution (shareable); binary columns unchanged."""
    from scipy.stats import norm
    out, t = X.copy(), W == 1
    n = int(t.sum())
    for j in range(X.shape[1]):
        x = X[:, j]
        if len(np.unique(x)) <= 2:
            continue
        s = np.sort(x[t])
        if kind == "ns":
            u = (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / (2 * n)
            out[:, j] = norm.ppf(np.clip(u, 1 / (2 * n), 1 - 1 / (2 * n)))
        elif kind == "iqr":
            q1, q2, q3 = np.quantile(s, [0.25, 0.5, 0.75])
            width = q3 - q1 if q3 > q1 else (s.std() or 1.0)
            out[:, j] = (x - q2) / width
        else:
            raise ValueError("x_transform must be 'ns' or 'iqr'")
    return out


def _entropy_rows(df, X, W, Y, x_cols, chosen, out, extra_ba, calibrate, eb, bases):
    """Entropy-balancing estimands (docs/fedgm_calibration.md, added 2026-12-01).

    calibrate "sel"/"all": for each base matching estimand B, the matched controls (base
      weights = match multiplicities) entropy-balanced to the treated means of the
      selected / all covariates -> "B-EB@s", and "B-EB-BA@s@k" per ba_models score k;
    eb "sel"/"all": all controls (uniform base) entropy-balanced the same way, no
      matching -> "EB@s", "EB-BA@s@k".
    τ̂ = mean_t(Y − m̂0) − Σ_c w_c (Y_c − m̂0_c), Σ_c w_c = 1 (without m̂0 for the plain
    estimands). Rows inherit the base row's extras (selection, runtime of matching for
    calibration) and add eb_converged, eb_feasible, eb_iterations, eb_max_imbalance,
    eb_n_cols, ctrl_n_eff (1 / Σ w_c²)."""
    c, t = W == 0, W == 1
    cols = {"sel": list(chosen), "all": list(range(X.shape[1]))}
    xt = X[t].mean(0)
    rows = {}

    def emit(name, base_row, w_c, info, runtime):
        uw = np.zeros(len(W))
        uw[t] = 1.0
        uw[c] = w_c * t.sum()
        common = dict(se=float("nan"), se_method="none",
                      max_smd=max_abs_smd(df[x_cols], W, uw), runtime=runtime,
                      eb_converged=info["converged"], eb_feasible=info["feasible"],
                      eb_iterations=info["iterations"], eb_max_imbalance=info["max_imbalance"],
                      eb_n_cols=info["n_cols"], ctrl_n_eff=info["n_eff"],
                      unit_weights=pd.Series(uw, index=df.index, name="w_eb"),
                      **match_diagnostics(df[x_cols], W, uw))
        rows[name] = dict(base_row, tau=float(Y[t].mean() - w_c @ Y[c]),
                          bias_adjusted=False, **common)
        for k, mk in extra_ba.items():
            tau = float((Y[t] - mk[t]).mean() - w_c @ (Y[c] - mk[c]))
            rows[name.replace("-EB", "-EB-BA") + f"@{k}" if "-EB" in name else
                 f"EB-BA@{name.split('@')[1]}@{k}"] = dict(base_row, tau=tau, bias_adjusted=True,
                                                           ba_model=k, **common)

    for s in calibrate:
        for b in bases:
            t1 = time.perf_counter()
            q = out[b]["unit_weights"].to_numpy()[c]
            w_c, info = eb_weights(X[c][:, cols[s]], xt[cols[s]], base=q)
            emit(f"{b}-EB@{s}", out[b], w_c, info,
                 out[b]["runtime"] + time.perf_counter() - t1)
    for s in eb:
        t1 = time.perf_counter()
        w_c, info = eb_weights(X[c][:, cols[s]], xt[cols[s]])
        base_row = {k: v for k, v in out[bases[0]].items()
                    if k not in ("fedgm_w", "objective", "max_smd_bret", "n_distinct_controls",
                                 "generations", "n_evals")} if bases else {}
        emit(f"EB@{s}", base_row, w_c, info, time.perf_counter() - t1)
    return rows


def estimate_multi(df, estimands=fedgm.ESTIMANDS, select="double", prognostic=True,
                   rule="min", seed=None, target="ATT", ps="none", match_x=True,
                   prog_model="quad", empty="nan", ba_models=(), calibrate=(), eb=(),
                   objective="max_smd", lasso_weights=False, warm_start=False,
                   gamma_grid=None, site_search=False, x_transform=None, warm_power=1.0, lw_caps=(),
                   se=False, smd_union=None, **fedgm_cfg):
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
    if set(calibrate) - set(EB_COVARIATES) or set(eb) - set(EB_COVARIATES):
        raise ValueError(f"calibrate and eb take entries of {EB_COVARIATES}")
    need_slopes = objective == "wsmd" or lasso_weights or warm_start or gamma_grid is not None
    if need_slopes and (select != "outcome" or prognostic or ps != "none" or not match_x):
        raise ValueError("objective='wsmd' and lasso_weights need select='outcome' and "
                         "match on the selected covariates only")
    t0 = time.perf_counter()
    s_ga, s_fold, s_cv = np.random.SeedSequence(seed).generate_state(3)
    x_cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X = df[x_cols].to_numpy(float)
    W, Y = df["W"].to_numpy(int), df["Y"].to_numpy(float)
    H = df["H"].to_numpy(int) if "H" in df else np.zeros(len(df), int)
    if x_transform:
        X = treated_scaling(X, W, x_transform)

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
    elif select == "outcome_treated":
        sel_y = lasso_select(X[W == 1], Y[W == 1], "linear", seed=int(s_cv) % 2**31,
                             rule=rule)
        sel_w = np.array([], int)
    elif select in ("outcome", "double"):
        sel_y = lasso_select(X[W == 0], Y[W == 0], "linear", seed=int(s_cv) % 2**31,
                             rule=rule, return_slopes=need_slopes)
        if need_slopes:
            sel_y, slopes = sel_y
        sel_w = (lasso_select(X, W, "logistic", seed=int(s_cv) % 2**31,
                              rule=rule)
                 if select == "double" else np.array([], int))
    chosen = sorted(set(sel_y) | set(sel_w))
    if smd_union is not None:
        if need_slopes:
            raise ValueError("smd_union is not defined with LASSO-slope weights or objectives")
        if select == "none":
            raise ValueError("smd_union needs a selection")
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.abs(X[W == 1].mean(0) - X[W == 0].mean(0)) / fedgm.pooled_sd(X[W == 1], X[W == 0])
        add = [j for j in np.flatnonzero(np.nan_to_num(raw) > smd_union) if j not in chosen]
        chosen = sorted(set(chosen) | set(add))
        more.update(union_added=[x_cols[j] for j in add], n_union_added=len(add))
    more["selection_empty"] = select != "none" and not chosen
    if more["selection_empty"] and empty == "all":   # G7: fall back to all covariates
        chosen = list(range(len(x_cols)))
    t_select = time.perf_counter() - t0
    if need_slopes:      # docs/fedgm_objective_swap.md: outcome slopes of the matching variables
        s_pool = fedgm.pooled_sd(X[W == 1][:, chosen], X[W == 0][:, chosen])
        if more["selection_empty"]:          # all-X fallback: sum |SMD|, equal weights
            b = 1.0 / np.where(s_pool > 1e-12, s_pool, np.inf)
            lw = np.ones(len(chosen))
        else:
            b = slopes[chosen]
            lw = (b * s_pool) ** 2
        if objective == "wsmd":
            fedgm_cfg = dict(fedgm_cfg, objective_weights=b)
        if lasso_weights:
            fedgm_cfg = dict(fedgm_cfg, fixed_weights={
                "FedLW": lw, **{f"FedLWcap{round(100 * c)}": cap_shares(lw, c) for c in lw_caps}})
        pos = lw[lw > 0]
        lam = lw / (np.exp(np.mean(np.log(pos))) if len(pos) else 1.0)
        if warm_start:
            fedgm_cfg = dict(fedgm_cfg, ga_init=lam ** warm_power)
        if gamma_grid is not None:
            fedgm_cfg = dict(fedgm_cfg, candidates={
                "FedGrid": [lam ** float(g) for g in gamma_grid]})
    if site_search:
        fedgm_cfg = dict(fedgm_cfg, site_search="FedSite")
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
        if k not in ("quad", "huber_ridge") and k not in PRIVATE_MODELS:
            raise ValueError("ba_models must be 'quad' or private (outcome-scale) models")
    extra_ba = {}
    for k in ba_models:
        t3 = time.perf_counter()
        extra_ba[k] = (control_score(X, Y, W, H, seed=int(s_fold))[0] if k == "quad" else
                       huber_score(X, Y, W, H, int(s_fold)) if k == "huber_ridge" else
                       control_score_private(X, Y, W, H, int(s_fold), k, level="L1")[0])
        more[f"t_ba_{k}"] = time.perf_counter() - t3
    out = fedgm.estimate_multi(df, estimands, seed=int(s_ga), target=target,
                               match_on=Z, objective=objective, **fedgm_cfg)
    for base in [e for e in estimands
                 if e in fedgm.ESTIMANDS or e in ("FedLW", "FedGrid", "FedSite")
                 or e in (fedgm_cfg.get("fixed_weights") or {})
                 or e in (fedgm_cfg.get("stop_rules") or {})]:
        uw = out[base]["unit_weights"].to_numpy()
        for k, mk in extra_ba.items():       # τ̂ − [mean_t m̂0 − Σ_c K_c m̂0_c / Σ_c K_c]
            c = W == 0
            adj = mk[W == 1].mean() - np.sum(uw[c] * mk[c]) / np.sum(uw[c])
            out[f"{base}-BA@{k}"] = dict(out[base], tau=out[base]["tau"] - float(adj),
                                         bias_adjusted=True, ba_model=k)
            if se:
                t, M_ = W == 1, fedgm_cfg.get("m", 1)
                Zm = Z.to_numpy(float)
                S, _ = fedgm.normaliser(Zm[t], Zm[~t], fedgm_cfg.get("sigma", "treated_raw"))
                w = np.array(list(out[base]["fedgm_w"].values()))
                idx = fedgm.assign(fedgm.distances(Zm[t] @ S, Zm[~t] @ S, w), M_,
                                   fedgm_cfg.get("reuse", 1))
                r, V = Y - mk, Zm @ S * np.sqrt(w)
                out[f"{base}-BA@{k}"].update(att_standard_errors(V[t], V[~t], idx, r[t], r[~t],
                                                                 Y[~t]))
    if calibrate or eb:
        out.update(_entropy_rows(df, X, W, Y, x_cols, chosen, out, extra_ba, calibrate, eb,
                                 [e for e in estimands if e in fedgm.ESTIMANDS]))
    for r in out.values():
        r["runtime"] += extras["selection_runtime"]
        r.update(extras)
    return out
