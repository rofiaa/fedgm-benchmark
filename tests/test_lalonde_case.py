"""Federated pieces of the LaLonde case study (docs/lalonde_case.md) against their central versions."""

import numpy as np
from sklearn.model_selection import KFold

from experiments.checks.lalonde_case import _merge_top, gls_pool, lasso_from_sums
from src.estimators import fedgm
from src.estimators.prognostic import lasso_select


def test_lasso_from_site_sums_matches_central():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6)) * [1, 2, 0.5, 1, 3, 1] + [0, 1, 0, 5, 0, 0]
    y = 1000 * (2 * X[:, 0] - X[:, 3]) + 500 * rng.normal(size=600)
    H = rng.integers(1, 4, 600)
    fold = np.empty(600, int)
    for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=3).split(X)):
        fold[te] = f
    ch_c, sl_c = lasso_select(X, y, "linear", 3, rule="1se", return_slopes=True)
    ch_f, sl_f = lasso_from_sums(X, y, H, fold, "1se")
    assert set(ch_c) == set(ch_f)
    assert np.allclose(sl_c, sl_f, rtol=1e-2, atol=1.0)


def test_site_merge_equals_central_nearest():
    rng = np.random.default_rng(1)
    Tt, Tc = rng.normal(size=(30, 3)), rng.normal(size=(400, 3))
    lab = rng.integers(0, 4, 400)
    sites = [np.flatnonzero(lab == k) for k in range(4)]
    w = np.array([1.0, 3.0, 0.2])
    central = fedgm.assign(fedgm.distances(Tt, Tc, w), 4, None)
    assert np.array_equal(np.sort(central, 1), np.sort(_merge_top(Tt, Tc, w, sites, 4), 1))


def test_gls_pool_with_shared_part():
    tau = np.array([1.0, 2.0, 3.0])
    est, se, Q, p = gls_pool(tau, 0.5 + np.diag([1.0, 1.0, 1.0]))
    assert np.isclose(est, 2.0) and np.isclose(se ** 2, 0.5 + 1 / 3)
