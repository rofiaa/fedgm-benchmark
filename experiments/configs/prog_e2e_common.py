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


def normaliser_configs():
    """docs/fedgm_normaliser.md: fgms_sel with each normaliser, the only difference
    (same dataset seed). nm_pdiag is fgms_sel itself (reproduction check)."""
    return [multi(name, same_seed(fedgm_select.estimate_multi), ["FedGM", "FedMaha"],
                  select="outcome", rule="1se", prognostic=False, empty="all",
                  ba_models=BA_MODELS, target="ATT", **dict(FIX, sigma=sigma))
            for name, sigma in NORMALISERS.items()]
