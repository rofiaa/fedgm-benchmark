"""Search objectives and no-search LASSO weights (fedgm.OBJECTIVES, fedgm_select objective /
lasso_weights; docs/fedgm_objective_swap.md)."""

import numpy as np
import pandas as pd
import pytest

from src.estimators import fedgm, fedgm_select
from src.estimators.common import check_result
from src.estimators.prognostic import lasso_select

GA = dict(pop_size=10, max_generations=2, wait_generations=2)


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[:, 3] = rng.binomial(1, 0.4, n)
    W = rng.binomial(1, 1 / (1 + np.exp(-(X[:, 0] - 1.0))))
    Y = 2 * X[:, 1] + X[:, 0] + rng.normal(size=n)
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(5)])
    df["H"], df["W"], df["Y"] = rng.integers(0, 3, n), W, Y
    return df


def test_objectives_match_their_definitions():
    df = _frame()
    X = df[[f"X{j}" for j in range(1, 6)]].to_numpy()
    W = df.W.to_numpy()
    Xt, Xc = X[W == 1], X[W == 0]
    den = fedgm.pooled_sd(Xt, Xc)
    r = np.arange(len(Xc))[: 4 * len(Xt)] % len(Xc)
    gap = np.abs(Xt.mean(0) - Xc[r].mean(0))
    f = fedgm._objective("mean_smd", Xt, Xc, den, "pooled", None, 0)
    assert np.isclose(f(r), np.mean(gap / den))
    f = fedgm._objective("wsmd", Xt, Xc, den, "pooled", 1 / den, 0)
    assert np.isclose(f(r), np.sum(gap / den))
    f = fedgm._objective("max_smd", Xt, Xc, den, "pooled", None, 0)
    assert np.isclose(f(r), np.max(gap / den))
    # binary column: binned W1 equals |Δmean|
    f = fedgm._objective("w1_binned", Xt[:, [3]], Xc[:, [3]], den[[3]], "pooled", None, 0)
    assert np.isclose(f(r), gap[3] / den[3])
    f = fedgm._objective("mmd_rff", Xt, Xc, den, "pooled", None, 3)
    g = fedgm._objective("mmd_rff", Xt, Xc, den, "pooled", None, 3)
    assert f(r) >= 0 and f(r) == g(r)                     # seeded: reproducible
    with pytest.raises(ValueError):
        fedgm._objective("wsmd", Xt, Xc, den, "pooled", None, 0)


def test_objective_only_changes_the_search():
    df = _frame()
    cfg = dict(sigma="pooled_diag", smd_den="pooled", m=4, reuse=None, seed=5, ga_params=GA)
    ref = fedgm.estimate_multi(df, ["FedGM", "FedMaha"], **cfg)
    for obj in ("mean_smd", "w1_binned", "mmd_rff"):
        out = fedgm.estimate_multi(df, ["FedGM", "FedMaha"], objective=obj, **cfg)
        assert out["FedMaha"]["tau"] == ref["FedMaha"]["tau"]      # equal weights: no search
        check_result(out["FedGM"])
        assert out["FedGM"]["objective_name"] == obj


def test_lasso_slopes_and_fixed_weights():
    df = _frame()
    X = df[[f"X{j}" for j in range(1, 6)]].to_numpy()
    W, Y = df.W.to_numpy(), df.Y.to_numpy()
    sel, b = lasso_select(X[W == 0], Y[W == 0], "linear", seed=0, rule="1se",
                          return_slopes=True)
    assert set(sel) == set(np.flatnonzero(b))
    assert list(sel) == list(lasso_select(X[W == 0], Y[W == 0], "linear", seed=0, rule="1se"))
    cfg = dict(select="outcome", rule="1se", prognostic=False, empty="all", m=4, reuse=None,
               sigma="pooled_diag", smd_den="pooled", ba_models=("binned_t",), seed=7,
               ga_params=GA)
    out = fedgm_select.estimate_multi(df, ["FedGM", "FedMaha", "FedLW"], objective="wsmd",
                                      lasso_weights=True, **cfg)
    for e in ("FedLW", "FedLW-BA@binned_t", "FedGM-BA@binned_t"):
        check_result(out[e])
    chosen = [int(c[1:]) - 1 for c in out["FedLW"]["selected"]]
    s = fedgm.pooled_sd(X[W == 1][:, chosen], X[W == 0][:, chosen])
    s_cv = int(np.random.SeedSequence(7).generate_state(3)[2]) % 2**31   # the pipeline's CV seed
    _, b = lasso_select(X[W == 0], Y[W == 0], "linear", seed=s_cv, rule="1se",
                        return_slopes=True)
    w = np.array(list(out["FedLW"]["fedgm_w"].values()))
    assert np.allclose(w, (b[chosen] * s) ** 2)
    assert out["FedLW"]["n_evals"] == 1
    with pytest.raises(ValueError):
        fedgm_select.estimate_multi(df, ["FedGM"], select="none", objective="wsmd", **{
            k: v for k, v in cfg.items() if k != "select"})
