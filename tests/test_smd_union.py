"""fedgm_select's smd_union (docs/fedgm_selection.md Part V): a covariate that differs strongly between the arms
but does not predict the outcome is added to the outcome LASSO's selection; nothing else changes."""

import numpy as np
import pandas as pd
import pytest

from src.estimators import fedgm_select

KW = dict(select="outcome", rule="1se", prognostic=False, empty="all", target="ATT", sigma="pooled_diag",
          smd_den="pooled", m=4, reuse=None)


def _frame(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    W = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.5 * X[:, 2])))).astype(int)   # X3: treatment only
    Y = 2 * X[:, 0] + X[:, 1] + W + rng.normal(size=n)
    df = pd.DataFrame(X, columns=["X1", "X2", "X3", "X4"])
    df["H"], df["W"], df["Y"] = rng.integers(1, 4, n), W, Y
    return df


def test_union_adds_the_imbalanced_covariate_only():
    df = _frame()
    base = fedgm_select.estimate_multi(df, ["FedMaha"], seed=1, **KW)["FedMaha"]
    uni = fedgm_select.estimate_multi(df, ["FedMaha"], seed=1, smd_union=0.5, **KW)["FedMaha"]
    assert "X3" not in base["selected"]
    assert uni["union_added"] == ["X3"] and set(uni["selected"]) == set(base["selected"]) | {"X3"}


def test_union_refuses_slope_weights():
    with pytest.raises(ValueError):
        fedgm_select.estimate_multi(_frame(), ["FedLW"], seed=1, smd_union=0.5, lasso_weights=True, **KW)
