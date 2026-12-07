"""Standard errors for m-nearest-neighbour matching with replacement (ATT), with an outcome
model subtracted from every outcome (docs/fedgm_tails_se.md). They treat the matches, the
selected covariates and the outcome model as fixed."""

import numpy as np
from scipy.spatial import cKDTree


def nn_variance(Z, y, L=4):
    """L/(L+1) (y_i - mean of its L nearest other units in Z)^2: the Abadie-Imbens estimate of
    the conditional outcome variance."""
    L = min(L, len(y) - 1)
    _, j = cKDTree(Z).query(Z, k=L + 1)
    nb = np.empty((len(y), L), int)
    for i, row in enumerate(j):
        nb[i] = [k for k in row if k != i][:L]
    return L / (L + 1) * (y - y[nb].mean(1)) ** 2


def att_standard_errors(Zt, Zc, idx, rt, rc, yc=None):
    """SEs of mean_t(r_t - mean of its matches' r_c). idx: (n_t, m) matched control rows; r:
    outcomes minus the outcome model; yc: raw control outcomes for "prop" (default r).

    prop  as proposed: heterogeneity term + sum_c (K/m)^2 s2(x_c), s2 from yc
    pop   K (K - 1) / m^2 in the control term, s2 from r (population ATT)
    cond  sum_t s2_1(x_t) + sum_c (K/m)^2 s2_0(x_c): the treated patients at hand

    Also var_cond_t / var_cond_c: the treated and control parts of se_cond^2 (added
    2026-12-06 for the single-arm meta-analysis, docs/lalonde_case.md)."""
    n, m = idx.shape
    K = np.bincount(idx.ravel(), minlength=len(Zc))
    ti = rt - rc[idx].mean(1)
    het = np.sum((ti - ti.mean()) ** 2)
    v0 = nn_variance(Zc, rc)
    v0y = v0 if yc is None else nn_variance(Zc, yc)
    vt, vc = nn_variance(Zt, rt).sum(), np.sum((K / m) ** 2 * v0)
    var = {"prop": het + np.sum((K / m) ** 2 * v0y),
           "pop": het + np.sum(K * (K - 1) / m ** 2 * v0),
           "cond": vt + vc}
    return {**{f"se_{k}": float(np.sqrt(v)) / n for k, v in var.items()},
            "var_cond_t": float(vt) / n ** 2, "var_cond_c": float(vc) / n ** 2}
