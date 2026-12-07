"""Group LASSO (src/estimators/group_lasso.py)."""

import numpy as np
from sklearn.linear_model import Lasso

from src.estimators.group_lasso import _orthonormalise, _path, group_lasso_select


def test_singleton_groups_equal_the_lasso():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 8))
    y = X[:, 0] - 0.5 * X[:, 3] + rng.standard_normal(500)
    Xc, yc = X - X.mean(0), y - y.mean()
    Z = Xc / Xc.std(0)
    Q = _orthonormalise(Z, np.arange(8), np.arange(8))
    b = np.concatenate(_path(Q, yc, [0.05], tol=1e-10)[-1])
    ref = Lasso(alpha=0.05, fit_intercept=False, tol=1e-12).fit(Z, yc).coef_
    assert np.allclose(np.abs(b), np.abs(ref), atol=1e-8)


def test_selects_the_signal_groups():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((1500, 30))
    y = X[:, 0] + X[:, 4] ** 2 + 0.5 * X[:, 7] + rng.standard_normal(1500)
    F = np.column_stack([X, X ** 2])
    groups = np.r_[np.arange(30), np.arange(30)] // 3            # 10 groups of 6 columns
    assert set(group_lasso_select(F, y, groups, seed=2)) == {0, 1, 2}
