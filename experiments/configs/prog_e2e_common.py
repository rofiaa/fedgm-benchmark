"""Phase 2 of docs/prognostic_privacy.md: the chosen prognostic scores end to end
in FedDSM and Fed-GenMatch (ATT). Design and reading rule fixed 2026-11-23 before the
run (docs/prognostic_privacy.md, "Phase 2").

Scores: "quad" (FedDSM's default, the floor), quad_ridge@L1, binned_t@L1 (the phase-1
choice), and for FedDSM also N13's binned score (leaky reference).
- FedDSM: one config per score (the score is a matching variable). All share one seed
  per dataset (`same_seed`), so the folds, and everything but the score, are identical.
- Fed-GenMatch: 4 matches with replacement, G4's corrections, covariates = strict outcome
  LASSO (1-SE) with the all-X fallback ("sel") or all X ("all"). The score enters only
  through the bias adjustment, so one set of matches serves all three scores
  (estimators "<base>-BA@<score>", fedgm_select's ba_models). Fast configs: w = 1
  (FedMaha). Search config: the GA (FedGM), on Narval.
"""

import zlib

import numpy as np

from experiments.harness import multi
from src.estimators import feddsm, fedgm_select

FIX = dict(sigma="pooled_diag", smd_den="pooled", m=4, reuse=None)
BA_MODELS = ("quad", "quad_ridge", "binned_t")
DSM_SCORES = {"quad": "ols", "qr": "quad_ridge", "bt": "binned_t", "bx": "binned"}


def _dataset_seed(df):
    return zlib.crc32(np.ascontiguousarray(df[["W", "Y"]].to_numpy(float)).tobytes())


def same_seed(f):
    """Ignore the per-config seed: one seed per dataset, shared by every score."""
    def run(df, estimands, seed=None, **kw):
        return f(df, estimands, seed=_dataset_seed(df), **kw)
    return run


def fast_configs():
    out = [multi(f"dsm_{k}", same_seed(feddsm.estimate_multi), ["FedDSM", "FedDSM-noBA"],
                 target="ATT", ps="x", score=v) for k, v in DSM_SCORES.items()]
    out += [multi(f"fgm_{cov}", same_seed(fedgm_select.estimate_multi), ["FedMaha"],
                  select=sel, rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **FIX)
            for cov, sel in (("sel", "outcome"), ("all", "none"))]
    return out


def search_configs():
    """fgms_sel: the phase-2 search arm (B', fixed denominator). Added 2026-11-24 for
    docs/fedgm_objective.md, Part II, before submission:
    - FedMaha in every search arm (w = 1 on the same selection; no effect on FedGM, tested);
    - fgms_sel_dm (A'): the same arm with the draft's eq. 11 denominator, the only
      difference (same dataset seed, so the same selection and GA start);
    - dsm_bt: FedDSM-bt again with the diag_* extras (same seed as the fast run)."""
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all",
               ba_models=BA_MODELS, target="ATT", **FIX)
    return [multi("fgms_sel", same_seed(fedgm_select.estimate_multi), ["FedGM", "FedMaha"],
                  **sel),
            multi("fgms_sel_dm", same_seed(fedgm_select.estimate_multi), ["FedGM", "FedMaha"],
                  **dict(sel, smd_den="matched")),
            multi("dsm_bt", same_seed(feddsm.estimate_multi), ["FedDSM", "FedDSM-noBA"],
                  target="ATT", ps="x", score="binned_t")]


def treated_sd_configs():
    """docs/fedgm_objective.md, Part III: fgms_sel with the treated-SD denominator, the
    only difference (same dataset seed: same selection and GA start)."""
    return [multi("fgms_td", same_seed(fedgm_select.estimate_multi), ["FedGM"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **dict(FIX, smd_den="treated"))]


NORMALISERS = {"nm_pdiag": "pooled_diag", "nm_traw": "treated_raw",
               "nm_tshrunk": "treated_shrunk", "nm_pwithin": "pooled_within"}


REPLACEMENT = {"rp_m1_wr": dict(m=1, reuse=None), "rp_m1_wor": dict(m=1, reuse=1),
               "rp_m4_wor": dict(m=4, reuse=1)}


def replacement_configs():
    """docs/fedgm_replacement.md: fgms_sel with m in {1, 4} x with / without replacement,
    the only differences (same dataset seed). fgms_sel itself (m = 4, with replacement) is
    the baseline, read from results/prog_e2e_<fam>_search. Without replacement is the
    draft's global assignment (fedgm.assign, reuse=1); infeasible datasets give error rows."""
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedGM", "FedMaha"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **dict(FIX, **mr))
            for name, mr in REPLACEMENT.items()]


CAPS = (1, 2, 5, 10, 20)


def capped_configs():
    """docs/fedgm_capped_search.md: fgms_sel with the GA stopped after G generations, the
    only difference (same dataset seed). The GA draws its random numbers in the same order
    every generation, so cap G returns the uncapped search's best weights at generation G:
    each cap pairs exactly with the full search run on the same machine."""
    return [multi(f"cap_g{g:02d}", same_seed(fedgm_select.estimate_multi), ["FedGM"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", ga_params=dict(max_generations=g),
                  **FIX)
            for g in CAPS]


def seltreated_configs():
    """docs/fedgm_selection.md, Part III: equal weights (FedMaha), selection by the outcome
    LASSO among the controls (sel_c = fgm_sel) or among the treated (sel_t), the only
    difference (same dataset seed)."""
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedMaha"],
                  select=sel, rule=rule, prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **FIX)
            for name, sel, rule in (("sel_c", "outcome", "1se"),
                                    ("sel_t", "outcome_treated", "1se"),
                                    ("sel_t_min", "outcome_treated", "min"))]


def normaliser_configs():
    """docs/fedgm_normaliser.md: fgms_sel with each normaliser, the only difference
    (same dataset seed). nm_pdiag is fgms_sel itself (reproduction check)."""
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedGM", "FedMaha"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **dict(FIX, sigma=sigma))
            for name, sigma in NORMALISERS.items()]


def calibration_configs():
    """docs/fedgm_calibration.md: the no-search pipeline (sel_c = fgm_sel) with entropy
    balancing, alone and as a calibration of the matched controls, all from one call per
    dataset (same dataset seed), so every arm pairs exactly with FedMaha-BA@binned_t."""
    return [multi("cal", same_seed(fedgm_select.estimate_multi), ["FedMaha"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=("binned_t",), target="ATT", calibrate=("sel", "all"),
                  eb=("sel", "all"), **FIX)]


OBJECTIVE_ARMS = {"ob_max": "max_smd", "ob_mean": "mean_smd", "ob_wsmd": "wsmd",
                  "ob_w1": "w1_binned", "ob_mmd": "mmd_rff"}


def objswap_configs():
    """docs/fedgm_objective_swap.md: fgms_sel with each search objective, the only
    difference (same dataset seed, same selection and GA stream). ob_max (the current
    objective) also gives FedMaha and the no-search FedLW (LASSO-slope distance weights)."""
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all",
               ba_models=("binned_t",), target="ATT", **FIX)
    return [multi(name, same_seed(fedgm_select.estimate_multi),
                  ["FedGM", "FedMaha", "FedLW"] if name == "ob_max" else ["FedGM"],
                  objective=obj, lasso_weights=name == "ob_max", **sel)
            for name, obj in OBJECTIVE_ARMS.items()]


GAMMA_GRID = tuple(np.round(np.linspace(0.0, 2.0, 51), 10))


def fewer_rounds_configs():
    """docs/fedgm_fewer_rounds.md: fgms_sel with the search replaced, objective max |SMD|.
    "fr": A = warm-started GA (FedGM), B = one-round γ grid (FedGrid), C = local search per
    control site, best proposal chosen globally (FedSite), and FedLW (pairing check with
    ob_max). "fr_w1": A with the binned W1 objective. Reference: ob_max in
    results/fedgm_objswap_<fam> (same machine)."""
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all",
               ba_models=("binned_t",), target="ATT", **FIX)
    return [multi("fr", same_seed(fedgm_select.estimate_multi),
                  ["FedGM", "FedGrid", "FedSite", "FedLW"], lasso_weights=True,
                  warm_start=True, gamma_grid=GAMMA_GRID, site_search=True, **sel),
            multi("fr_w1", same_seed(fedgm_select.estimate_multi), ["FedGM"],
                  objective="w1_binned", warm_start=True, **sel)]


def doublesel_configs():
    """docs/fedgm_selection.md, Part IV: equal weights (FedMaha), covariates selected by the
    outcome LASSO among controls (ds_out, current), by double selection (ds_double: union
    with an L1-logistic LASSO of W on X) or by the outcome-adaptive LASSO (ds_oal); the only
    difference (same dataset seed)."""
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedMaha"],
                  select=sel, rule="1se", prognostic=False, empty="all",
                  ba_models=("binned_t",), target="ATT", **FIX)
            for name, sel in (("ds_out", "outcome"), ("ds_double", "double"),
                              ("ds_oal", "oal"))]


def union_configs():
    """docs/fedgm_selection.md, Part V: equal weights (FedMaha), the current 1-SE outcome LASSO (un_out),
    its union with every covariate of raw |SMD| > 0.5 (un_smd05), and the minimum-loss LASSO (un_min); the
    only difference (same dataset seed)."""
    base = dict(select="outcome", prognostic=False, empty="all", ba_models=("binned_t",), target="ATT", **FIX)
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedMaha"], **base, **kw)
            for name, kw in (("un_out", dict(rule="1se")), ("un_smd05", dict(rule="1se", smd_union=0.5)),
                             ("un_min", dict(rule="min")))]


STOP_RULES = {**{f"Stop_k{k}_w{w}": ("tol", k, w) for k in (0.05, 0.1, 0.25, 0.5) for w in (2, 3, 4)},
              **{f"Stop_match_w{w}": ("match", 0.01, w) for w in (2, 3, 4)}}


def stopping_configs():
    """docs/fedgm_stopping.md: fgms_sel's full search, cold (sr_cold) and warm-started
    (sr_warm), with every stopping rule read off the same logged search."""
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all",
               ba_models=("binned_t",), target="ATT", stop_rules=STOP_RULES, **FIX)
    return [multi("sr_cold", same_seed(fedgm_select.estimate_multi),
                  ["FedGM", "FedLW", *STOP_RULES], lasso_weights=True, **sel),
            multi("sr_warm", same_seed(fedgm_select.estimate_multi),
                  ["FedGM", *STOP_RULES], warm_start=True, **sel)]
