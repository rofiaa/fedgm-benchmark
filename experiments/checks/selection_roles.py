"""Does the outcome LASSO keep the covariates it should? (design fixed 2026-12-04, before the run)

Known roles, 40 covariates, 4 per role: strong confounders (affect treatment and outcome),
weak confounders (strong on treatment, weak on outcome), outcome-only, instruments
(treatment-only); the other 24 are noise. Normal covariates, AR(1) correlation rho in {0, 0.5}
(roles interleaved, so neighbours have different roles), linear outcome, n_c = 2,000 controls,
about 235 or 50 treated.

Selections: ours (outcome LASSO among controls, 1-SE), its minimum-loss variant, double
selection, outcome-adaptive LASSO. References: all covariates; the true set (every covariate
that affects the outcome). RMSE of the no-search estimate (equal weights, 4 matches, binned_t
correction) and without the correction.

Reading: "appropriate" = keeps >= 95% of strong confounders and outcome-only covariates and
<= 10% of instruments and noise. Weak confounders are reported; expected to be missed.

Stress test (post-hoc, after the first results): 600 controls, and confounders whose outcome effect is
curved (0.35 (x^2 - 1) instead of 0.5 x), which a linear LASSO cannot see; rho = 0.5.

    python -m experiments.checks.selection_roles          # -> results/checks/selection_roles.csv
    python -m experiments.checks.selection_roles stress   # -> results/checks/selection_roles_stress.csv
    python -m experiments.checks.selection_roles union    # -> results/checks/selection_roles_union.csv

union (docs/fedgm_selection.md Part V, fixed 2026-12-06 before the run): the main design with arms ours, min
loss and ours ∪ raw |SMD| > 0.5; instrument retention of the union.
"""

import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import expit

from src.dgps.longtail import _intercept
from src.estimators import fedgm_select

ROLES = ("strong confounder", "weak confounder", "outcome only", "instrument", "noise")
P, NC = 40, 2000
KW = dict(prognostic=False, empty="all", sigma="pooled_diag", smd_den="pooled", m=4, reuse=None,
          ba_models=("binned_t",), target="ATT")
ARMS = {"ours: outcome LASSO (1-SE)": dict(select="outcome", rule="1se"),
        "outcome LASSO (min loss)": dict(select="outcome", rule="min"),
        "double selection": dict(select="double", rule="1se"),
        "outcome-adaptive LASSO": dict(select="oal"),
        "all covariates": dict(select="none")}


def roles():
    r = np.array(["noise"] * P, object)
    r[:20:5], r[1:20:5], r[2:20:5], r[3:20:5] = ROLES[:4]
    return r


def generate(seed, n_t, rho, nc=NC, curved=False):
    rng, r = np.random.default_rng([seed, n_t, int(10 * rho), 20261204]), roles()
    n = nc + n_t
    L = np.linalg.cholesky(rho ** np.abs(np.subtract.outer(range(P), range(P))))
    X = rng.standard_normal((n, P)) @ L.T
    s = 0.4 * X[:, np.isin(r, ["strong confounder", "weak confounder", "instrument"])].sum(1)
    W = (rng.random(n) < expit(_intercept(s, n_t / n) + s)).astype(int)
    S = X[:, r == "strong confounder"]
    Y = ((0.35 * (S ** 2 - 1) if curved else 0.5 * S).sum(1) + 0.5 * X[:, r == "outcome only"].sum(1)
         + 0.1 * X[:, r == "weak confounder"].sum(1) + W + rng.standard_normal(n))
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(P)])
    df["H"], df["W"], df["Y"] = rng.integers(0, 4, n), W, Y
    return df


UNION_ARMS = {"ours: outcome LASSO (1-SE)": dict(select="outcome", rule="1se"),
              "outcome LASSO (min loss)": dict(select="outcome", rule="min"),
              "ours ∪ |SMD| > 0.5": dict(select="outcome", rule="1se", smd_union=0.5)}


def one(job):
    warnings.filterwarnings("ignore")
    rho, n_t, seed, nc, curved, *mode = job
    df, r, rows = generate(seed, n_t, rho, nc, curved), roles(), []
    true = [j for j in range(P) if r[j] not in ("instrument", "noise")]
    arms = UNION_ARMS if mode == ["union"] else {**ARMS, "true set (reference)": dict(select="outcome", rule="1se")}
    for arm, cfg in arms.items():
        orig = fedgm_select.lasso_select
        if arm.startswith("true"):
            fedgm_select.lasso_select = lambda *a, **k: np.array(true)
        try:
            o = fedgm_select.estimate_multi(df, ["FedMaha"], seed=seed, **cfg, **KW)
        finally:
            fedgm_select.lasso_select = orig
        kept = {int(c[1:]) - 1 for c in o["FedMaha"]["selected"]}
        rows.append(dict(rho=rho, n_t=n_t, nc=nc, curved=curved, seed=seed, arm=arm, fallback=bool(o["FedMaha"]["selection_empty"]),
                         err=o["FedMaha-BA@binned_t"]["tau"] - 1, err_noba=o["FedMaha"]["tau"] - 1,
                         **{k: np.mean([j in kept for j in range(P) if r[j] == k]) for k in ROLES}))
    return rows


if __name__ == "__main__":
    mode = sys.argv[1] if sys.argv[1:] else ""
    stress, union = mode == "stress", mode == "union"
    jobs = ([(0.5, 235, s, *v) for v in ((600, False), (NC, True)) for s in range(100)] if stress else
            [(rho, nt, s, NC, False, *(["union"] if union else [])) for rho in (0.0, 0.5) for nt in (235, 50)
             for s in range(100)])
    with Pool(7) as pool:
        d = pd.DataFrame([x for r in pool.imap_unordered(one, jobs, chunksize=2) for x in r])
    d.to_csv("results/checks/selection_roles%s.csv" % (f"_{mode}" if mode else ""), index=False)
    g = d.groupby(["nc", "curved", "rho", "n_t", "arm"], sort=False)
    t = g[list(ROLES) + ["fallback"]].mean().round(2)
    t["RMSE"], t["RMSE no corr"] = g.err.apply(lambda v: np.sqrt(np.mean(v ** 2))).round(3), \
        g.err_noba.apply(lambda v: np.sqrt(np.mean(v ** 2))).round(3)
    with pd.option_context("display.width", 250):
        print(t.to_string())
