"""Entropy balancing (src/estimators/entropy_balance.py) and its Fed-GenMatch arms
(fedgm_select calibrate / eb; docs/fedgm_calibration.md)."""

import numpy as np
import pandas as pd

from src.estimators import fedgm_select
from src.estimators.common import check_result
from src.estimators.entropy_balance import eb_weights


def test_weights_balance_the_target_exactly():
    rng = np.random.default_rng(0)
    Xc = rng.normal(size=(500, 4))
    Xc[:, 3] = rng.binomial(1, 0.3, 500)
    target = np.array([0.3, -0.2, 0.1, 0.4])
    w, info = eb_weights(Xc, target)
    assert info["converged"] and info["feasible"]
    assert np.isclose(w.sum(), 1) and np.all(w >= 0)
    assert np.allclose(w @ Xc, target, atol=1e-5)
    assert 1 < info["n_eff"] < 500


def test_base_weights_are_kept_when_already_balanced():
    rng = np.random.default_rng(1)
    Xc = rng.normal(size=(200, 3))
    q = rng.integers(0, 4, 200).astype(float)
    w, info = eb_weights(Xc, (q / q.sum()) @ Xc, base=q)
    assert info["converged"] and info["iterations"] == 0
    assert np.allclose(w, q / q.sum())
    assert np.all(w[q == 0] == 0)


def test_infeasible_targets_are_flagged():
    rng = np.random.default_rng(2)
    Xc = rng.uniform(0, 1, size=(100, 2))
    _, info = eb_weights(Xc, np.array([2.0, 0.5]))          # outside the convex hull
    assert not info["converged"]
    Xc[:, 1] = 1.0                                          # constant column, other target
    _, info = eb_weights(Xc, np.array([0.5, 0.0]))
    assert not info["feasible"] and info["n_cols"] == 1


def _frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[:, 4] = rng.binomial(1, 0.4, n)
    W = rng.binomial(1, 1 / (1 + np.exp(-(X[:, 0] - 1.0))))
    Y = 2 * X[:, 1] + X[:, 0] + X[:, 0] ** 2 + rng.normal(size=n)
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(5)])
    df["H"], df["W"], df["Y"] = rng.integers(0, 3, n), W, Y
    return df


def test_entropy_arms_pair_with_the_matching_reference():
    df = _frame()
    cfg = dict(select="outcome", rule="1se", prognostic=False, empty="all", m=4, reuse=None,
               sigma="pooled_diag", smd_den="pooled", ba_models=("binned_t",), seed=7)
    ref = fedgm_select.estimate_multi(df, ["FedMaha"], **cfg)
    out = fedgm_select.estimate_multi(df, ["FedMaha"], calibrate=("sel", "all"),
                                      eb=("sel", "all"), **cfg)
    # the reference rows are untouched by the extra arms
    for e in ("FedMaha", "FedMaha-BA@binned_t"):
        assert out[e]["tau"] == ref[e]["tau"]
    names = ["FedMaha-EB@sel", "FedMaha-EB-BA@sel@binned_t", "FedMaha-EB@all",
             "FedMaha-EB-BA@all@binned_t", "EB@sel", "EB-BA@sel@binned_t", "EB@all",
             "EB-BA@all@binned_t"]
    for e in names:
        check_result(out[e])
        assert np.isfinite(out[e]["tau"]) and out[e]["eb_converged"]
    W = df.W.to_numpy()
    X = df[[f"X{j}" for j in range(1, 6)]].to_numpy()
    for e in ("EB@all", "FedMaha-EB@all"):
        w = out[e]["unit_weights"].to_numpy()
        assert np.allclose(np.average(X[W == 0], axis=0, weights=w[W == 0]),
                           X[W == 1].mean(0), atol=1e-4)
    # calibration only reweights matched controls
    wm = ref["FedMaha"]["unit_weights"].to_numpy()
    we = out["FedMaha-EB@sel"]["unit_weights"].to_numpy()
    assert np.all(we[(W == 0) & (wm == 0)] == 0)
    # the adjusted estimate is the weighted residual contrast
    assert out["EB-BA@all@binned_t"]["bias_adjusted"] and not out["EB@all"]["bias_adjusted"]
