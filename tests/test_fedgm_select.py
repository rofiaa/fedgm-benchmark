"""Fed-GenMatch selection arms (src/estimators/fedgm_select.py, docs/fedgm_selection.md)."""

import numpy as np
import pandas as pd

from src.estimators import fedgm, fedgm_select
from src.estimators.common import check_result
from src.estimators.prognostic import lasso_select

GA = dict(pop_size=12, max_generations=3, wait_generations=2)


def _frame(n=400, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X[:, 4] = rng.binomial(1, 0.4, n)
    W = rng.binomial(1, 1 / (1 + np.exp(-(X[:, 0] - 1.5))))
    Y = 2 * X[:, 1] + X[:, 0] + rng.normal(size=n)
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(p)])
    df["H"], df["W"], df["Y"] = rng.integers(0, 3, n), W, Y
    return df


def test_match_on_all_covariates_equals_the_default():
    df = _frame()
    a = fedgm.estimate_multi(df, seed=5, ga_params=GA)
    b = fedgm.estimate_multi(df, seed=5, ga_params=GA, match_on=df[[f"X{j}" for j in range(1, 7)]])
    for e in a:
        assert a[e]["tau"] == b[e]["tau"] and a[e]["max_smd"] == b[e]["max_smd"]


def test_lasso_select_finds_the_signals_and_skips_constants():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 8))
    X[:, 7] = 3.0
    y = 3 * X[:, 0] - 2 * X[:, 2] + rng.normal(size=600)
    w = rng.binomial(1, 1 / (1 + np.exp(-2 * X[:, 5])))
    for rule in ("min", "1se"):
        sel = set(lasso_select(X, y, "linear", seed=0, rule=rule))
        assert {0, 2} <= sel and 7 not in sel
        assert 5 in set(lasso_select(X, w, "logistic", seed=0, rule=rule))
    assert len(lasso_select(X, y, "linear", seed=0, rule="1se")) <= \
        len(lasso_select(X, y, "linear", seed=0, rule="min"))


def test_select_arms_return_frozen_keys_and_match_on_the_chosen_variables():
    df = _frame()
    out = fedgm_select.estimate_multi(df, select="double", prognostic=True, seed=3,
                                      ga_params=GA)
    for r in out.values():
        check_result(r)
        assert {"X1", "X2"} <= set(r["selected"])          # treatment and outcome signals
        assert list(r["fedgm_w"])[-1] == "m0"
        assert len(r["fedgm_w"]) == r["n_selected"] + 1
    none = fedgm_select.estimate_multi(df, select="none", prognostic=False, seed=3,
                                       ga_params=GA)["FedGM"]
    assert none["n_selected"] == 6 and "m0" not in none["fedgm_w"]


def test_ps_and_prognostic_options():
    df = _frame()
    df["T0"] = np.where(df.W == 0, np.random.default_rng(4).exponential(50, len(df)), np.nan)
    df["Y"] = (df.Y > df.Y.median()).astype(float)        # binary outcome for the scores
    for ps in ("logistic", "rqda", "oal"):
        r = fedgm_select.estimate_multi(df, select="none", ps=ps, seed=3, ga_params=GA)["FedGM"]
        check_result(r)
        assert list(r["fedgm_w"])[-2:] == ["m0", "ps_logit"] and r["presearch_rounds"] >= 2
    for pm in ("lasso_logistic", "cox_lasso"):
        r = fedgm_select.estimate_multi(df, select="none", prog_model=pm, seed=3,
                                        ga_params=GA)["FedGM"]
        assert r["prog_fevals"] > 0 and "m0" in r["fedgm_w"]
    r = fedgm_select.estimate_multi(df, select="none", ps="logistic", match_x=False, seed=3,
                                    ga_params=GA)["FedGM"]
    assert list(r["fedgm_w"]) == ["m0", "ps_logit"]
    r = fedgm_select.estimate_multi(df, select="oal", ps="rqda", seed=3, ga_params=GA)["FedGM"]
    assert r["n_selected"] == r["oal_n_selected"] and "X3" not in r["selected"]


def test_empty_selection_falls_back_to_all_covariates():
    import numpy as np
    import pandas as pd
    from src.estimators import fedgm_select
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 3))
    df = pd.DataFrame(X, columns=["X1", "X2", "X3"])
    df["H"] = rng.integers(0, 2, n)
    df["W"] = (rng.random(n) < 0.4).astype(int)
    df["Y"] = rng.normal(size=n)                       # pure noise: the 1-SE LASSO keeps nothing
    a = fedgm_select.estimate_multi(df, ["FedMaha"], select="outcome", rule="1se",
                                    prognostic=False, seed=0)["FedMaha"]
    b = fedgm_select.estimate_multi(df, ["FedMaha"], select="outcome", rule="1se",
                                    prognostic=False, seed=0, empty="all")["FedMaha"]
    c = fedgm_select.estimate_multi(df, ["FedMaha"], select="none", prognostic=False,
                                    seed=0)["FedMaha"]
    assert np.isnan(a["tau"]) and b["selection_empty"] and np.isclose(b["tau"], c["tau"])


def test_extra_ba_models_equal_the_builtin_adjustment():
    import numpy as np
    import pandas as pd
    from src.estimators import fedgm_select
    rng = np.random.default_rng(1)
    n = 400
    X = rng.normal(size=(n, 4))
    df = pd.DataFrame(X, columns=[f"X{i}" for i in range(1, 5)])
    df["H"] = rng.integers(0, 3, n)
    df["W"] = (rng.random(n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    df["Y"] = X[:, 0] + X[:, 1] ** 2 + rng.normal(size=n)
    for pm in ("quad", "binned_t"):
        out = fedgm_select.estimate_multi(df, ["FedMaha", "FedMaha-BA"], select="none",
                                          prognostic=False, seed=3, prog_model=pm, m=4,
                                          reuse=None, ba_models=("quad", "binned_t"))
        assert np.isclose(out["FedMaha-BA"]["tau"], out[f"FedMaha-BA@{pm}"]["tau"])
    assert not np.isclose(out["FedMaha-BA@quad"]["tau"], out["FedMaha-BA@binned_t"]["tau"])


def test_outcome_treated_selection_uses_only_treated_outcomes():
    """select="outcome_treated" picks the treated arm's predictors and ignores the
    controls' outcomes entirely (it must not release anything about them)."""
    import numpy as np
    import pandas as pd
    from src.estimators import fedgm_select
    rng = np.random.default_rng(1)
    n = 600
    X = rng.normal(size=(n, 4))
    df = pd.DataFrame(X, columns=["X1", "X2", "X3", "X4"])
    df["H"] = rng.integers(0, 2, n)
    df["W"] = (rng.random(n) < 0.4).astype(int)
    df["Y"] = np.where(df.W == 1, 3 * X[:, 0], 3 * X[:, 1]) + rng.normal(size=n)
    r = fedgm_select.estimate_multi(df, ["FedMaha"], select="outcome_treated", rule="1se",
                                    prognostic=False, seed=0)["FedMaha"]
    assert "X1" in r["selected"] and "X2" not in r["selected"]
    df2 = df.copy()
    df2.loc[df2.W == 0, "Y"] = rng.normal(size=(df2.W == 0).sum())   # new control outcomes
    r2 = fedgm_select.estimate_multi(df2, ["FedMaha"], select="outcome_treated", rule="1se",
                                     prognostic=False, seed=0)["FedMaha"]
    assert r2["selected"] == r["selected"]
