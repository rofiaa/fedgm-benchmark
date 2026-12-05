"""Stopping rules read off one logged search (fedgm stop_rules; docs/fedgm_stopping.md)."""

import numpy as np
import pytest

from src.estimators import fedgm, fedgm_select
from src.estimators.common import check_result
from tests.test_fedgm_fewer_rounds import _frame

GA = dict(pop_size=10, max_generations=12, wait_generations=4)
CFG = dict(sigma="pooled_diag", smd_den="pooled", m=4, reuse=None)


def test_stop_functions():
    v = [1.0, 0.9, 0.89, 0.88, 0.87, 0.5]
    assert fedgm.tolerance_stop(v, 0.05, 2) == 3          # 0.9 counts, then two small steps
    assert fedgm.tolerance_stop(v, 0.025, 3) == 5         # 0.87 is 0.03 below 0.9: it counts
    assert fedgm.tolerance_stop(v, 0.0, 2) == 5           # every step counts
    a, b = np.zeros((10, 4), int), np.ones((10, 4), int)
    assert fedgm.stability_stop([a, b, b, b], 0.01, 2) == 3
    assert fedgm.stability_stop([a, b, a, b], 0.01, 1) == 3   # never stable: the last one


def test_rules_equal_a_search_stopped_there():
    df = _frame()
    rules = {"Stop_a": ("tol", 1.0, 2), "Stop_b": ("tol", 0.0, 4), "Stop_c": ("match", 0.01, 2)}
    out = fedgm.estimate_multi(df, ["FedGM", *rules], seed=3, ga_params=GA, stop_rules=rules, **CFG)
    plain = fedgm.estimate_multi(df, ["FedGM"], seed=3, ga_params=GA, **CFG)
    assert out["FedGM"]["tau"] == plain["FedGM"]["tau"]       # logging changes nothing
    for k in ("Stop_a", "Stop_c"):
        g = out[k]["generations"]
        cut = fedgm.estimate_multi(df, ["FedGM"], seed=3, ga_params=dict(GA, max_generations=g),
                                   **CFG)
        assert cut["FedGM"]["fedgm_w"] == out[k]["fedgm_w"] and cut["FedGM"]["tau"] == out[k]["tau"]
        assert out[k]["n_evals"] == cut["FedGM"]["n_evals"]
    assert out["Stop_a"]["generations"] < out["FedGM"]["generations"]
    assert out["Stop_b"]["tau"] == out["FedGM"]["tau"]        # zero tolerance, same wait
    with pytest.raises(ValueError):
        fedgm.estimate_multi(df, ["FedGM", "S"], seed=3, ga_params=GA,
                             stop_rules={"S": ("nope", 1, 1)}, **CFG)


def test_rules_in_the_selection_pipeline():
    rules = {"Stop_a": ("tol", 0.25, 3)}
    out = fedgm_select.estimate_multi(
        _frame(), ["FedGM", "FedLW", "Stop_a"], select="outcome", rule="1se", prognostic=False,
        empty="all", ba_models=("binned_t",), seed=7, lasso_weights=True, warm_start=True,
        stop_rules=rules, ga_params=GA, **CFG)
    check_result(out["Stop_a-BA@binned_t"])
