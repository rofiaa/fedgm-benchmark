"""ACIC covariates with a controlled tail heaviness (docs/fedgm_heavytail.md).

The 4,802 patients' 79 ACIC covariates are real. Five continuous ones (TAIL) are replaced by
monotone functions of their ranks: Lomax(alpha) (infinite variance for alpha <= 2), or a
standard normal (alpha=None). Treatment, outcomes, sites and the true effect are functions of
the ranks and of the untouched covariates, so for one seed they are identical at every alpha.

Single-arm ATT layout: treated at site 0, controls at sites 1..4 with different tail mixes.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.dgps import acic2016
from src.dgps.longtail import _intercept

TAIL = ("X5", "X33", "X34", "X41", "X3")
SHARE, GAMMA = 0.10, 0.8
B = np.array([1.0, 0.8, 0.6, 0.4, 0.2])          # treatment
A = np.array([1.0, 0.8, 0.6, 0.4, 0.2])          # outcome


def generate(seed, alpha=None):
    X = acic2016.covariates()[0].copy()
    n, rng = len(X), np.random.default_rng([int(seed), 20261204])
    U = np.column_stack([(rankdata(X[c].to_numpy() + 1e-9 * rng.random(n)) - 0.5) / n
                         for c in TAIL])
    E, Z = -np.log1p(-U), norm.ppf(U)            # Exp(1) and N(0, 1) scores of the ranks
    s = np.log1p(E) @ B
    s = GAMMA * (s - s.mean()) / s.std()
    W = (rng.random(n) < 1 / (1 + np.exp(-(_intercept(s, SHARE) + s)))).astype(int)
    binary = [c for c in X if X[c].nunique() == 2][:5]
    mu0 = (np.log1p(E) @ A + 2 * E[:, 0] / (1 + E[:, 0]) + 0.5 * Z[:, 0] * Z[:, 1]
           + 0.5 * X[binary].to_numpy() @ np.ones(len(binary)))
    tau = 1 + 0.5 * Z[:, 0]
    Y = mu0 + W * tau + rng.standard_normal(n)
    k = np.arange(1, 5)
    p = np.exp(1.2 * (U[:, [0]] - 0.5) * (k - 2.5))
    p /= p.sum(1, keepdims=True)
    site = 1 + (rng.random(n)[:, None] > np.cumsum(p, 1)).sum(1).clip(max=3)
    X[list(TAIL)] = Z if alpha is None else np.expm1(E / alpha)
    df = pd.DataFrame(X.to_numpy(float), columns=X.columns)
    df["H"], df["W"], df["Y"] = np.where(W == 1, 0, site), W, Y
    df.attrs["tau_true"] = float(tau[W == 1].mean())
    return df


TAILS_2X2, SHAPES_2X2 = ("lognormal", "pareto"), ("loglinear", "saturating")


def generate_2x2(seed, tails, shape):
    """docs/fedgm_tail2x2.md: tail type x outcome shape on the ACIC covariates (added 2026-12-05).

    Same ranks, treatment, sites and effect as `generate` (so W, H and tau_true are identical in all
    four cells for one seed). The five TAIL covariates are observed as exp(Z) (lognormal) or
    expm1(E / 1.5) (Pareto, tail index 1.5); the outcome depends on the observed values through
    f(x) = log1p(x) (loglinear: keeps rising) or x / (x + median x) (saturating: flat in the tail),
    each standardized over the 4,802 patients, with weights A."""
    if tails not in TAILS_2X2 or shape not in SHAPES_2X2:
        raise ValueError((tails, shape))
    X = acic2016.covariates()[0].copy()
    n, rng = len(X), np.random.default_rng([int(seed), 20261204])
    U = np.column_stack([(rankdata(X[c].to_numpy() + 1e-9 * rng.random(n)) - 0.5) / n
                         for c in TAIL])
    E, Z = -np.log1p(-U), norm.ppf(U)
    s = np.log1p(E) @ B
    s = GAMMA * (s - s.mean()) / s.std()
    W = (rng.random(n) < 1 / (1 + np.exp(-(_intercept(s, SHARE) + s)))).astype(int)
    binary = [c for c in X if X[c].nunique() == 2][:5]
    Xt = np.exp(Z) if tails == "lognormal" else np.expm1(E / 1.5)
    f = np.log1p(Xt) if shape == "loglinear" else Xt / (Xt + np.median(Xt, 0))
    f = (f - f.mean(0)) / f.std(0)
    mu0 = f @ A + 0.5 * Z[:, 0] * Z[:, 1] + 0.5 * X[binary].to_numpy() @ np.ones(len(binary))
    tau = 1 + 0.5 * Z[:, 0]
    Y = mu0 + W * tau + rng.standard_normal(n)
    k = np.arange(1, 5)
    p = np.exp(1.2 * (U[:, [0]] - 0.5) * (k - 2.5))
    p /= p.sum(1, keepdims=True)
    site = 1 + (rng.random(n)[:, None] > np.cumsum(p, 1)).sum(1).clip(max=3)
    X[list(TAIL)] = Xt
    df = pd.DataFrame(X.to_numpy(float), columns=X.columns)
    df["H"], df["W"], df["Y"] = np.where(W == 1, 0, site), W, Y
    df.attrs["tau_true"] = float(tau[W == 1].mean())
    return df
