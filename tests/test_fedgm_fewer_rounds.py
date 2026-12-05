"""Warm start, one-round candidate grid and local site searches (fedgm ga_init /
candidates / site_search; fedgm_select warm_start / gamma_grid / site_search;
docs/fedgm_fewer_rounds.md)."""

import numpy as np
import pandas as pd

from src.estimators import fedgm, fedgm_select
from src.estimators.common import check_result

GA = dict(pop_size=10, max_generations=3, wait_generations=2)
CFG = dict(sigma="pooled_diag", smd_den="pooled", m=4, reuse=None, ga_params=GA)


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[:, 3] = rng.binomial(1, 0.4, n)
    W = rng.binomial(1, 1 / (1 + np.exp(-(X[:, 0] - 1.0))))
    Y = 2 * X[:, 1] + X[:, 0] + rng.normal(size=n)
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(5)])
    df["H"], df["W"], df["Y"] = rng.integers(0, 3, n), W, Y
    return df


def test_warm_start_never_worse_than_its_start():
    df = _frame()
    lam = np.array([5.0, 20.0, 0.5, 1.0, 0.05])
    out = fedgm.estimate_multi(df, ["FedGM", "FedMaha", "FedLW"], seed=3, ga_init=lam,
                               fixed_weights={"FedLW": lam}, **CFG)
    assert out["FedGM"]["ga_init"] is True
    # elitism keeps the best of the start (W = I and λ are members 0 and 1)
    assert out["FedGM"]["objective"] <= min(out["FedMaha"]["objective"],
                                            out["FedLW"]["objective"]) + 1e-12
    cold = fedgm.estimate_multi(df, ["FedGM"], seed=3, **CFG)
    again = fedgm.estimate_multi(df, ["FedGM"], seed=3, **CFG)
    assert cold["FedGM"]["ga_init"] is False and cold["FedGM"]["tau"] == again["FedGM"]["tau"]


def test_candidates_pick_the_smallest_objective():
    df = _frame()
    cands = [np.ones(5), np.array([1, 10, 1, 1, 1.0]), np.array([10, 1, 1, 1, 1.0])]
    out = fedgm.estimate_multi(df, ["FedGrid", "FedMaha"], seed=0,
                               candidates={"FedGrid": cands}, **CFG)
    objs = [fedgm.estimate_multi(df, ["FedLW"], seed=0, fixed_weights={"FedLW": c},
                                 **CFG)["FedLW"]["objective"] for c in cands]
    assert out["FedGrid"]["cand_index"] == int(np.argmin(objs))
    assert out["FedGrid"]["n_evals"] == 3 and out["FedGrid"]["generations"] == 0
    one = fedgm.estimate_multi(df, ["FedGrid"], seed=0, candidates={"FedGrid": [np.ones(5)]},
                               **CFG)
    assert one["FedGrid"]["tau"] == out["FedMaha"]["tau"]


def test_site_search_proposals_and_fallback():
    df = _frame()
    out = fedgm.estimate_multi(df, ["FedSite"], seed=4, site_search="FedSite", **CFG)
    n_ok = int(((df.W == 0).groupby(df.H).sum() >= 20).sum())
    assert out["FedSite"]["site_proposals"] == n_ok == out["FedSite"]["n_evals"]
    assert out["FedSite"]["site_chosen"] in set(df.H)
    assert out["FedSite"]["site_local_evals"] >= n_ok * GA["pop_size"]
    again = fedgm.estimate_multi(df, ["FedSite"], seed=4, site_search="FedSite", **CFG)
    assert again["FedSite"]["tau"] == out["FedSite"]["tau"]
    none = fedgm.estimate_multi(df, ["FedSite", "FedMaha"], seed=4, site_search="FedSite",
                                site_min_controls=10**6, **CFG)
    assert none["FedSite"]["site_proposals"] == 0
    assert none["FedSite"]["tau"] == none["FedMaha"]["tau"]


def test_select_pipeline_arms():
    df = _frame()
    cfg = dict(select="outcome", rule="1se", prognostic=False, empty="all",
               ba_models=("binned_t",), seed=7, **CFG)
    grid = np.linspace(0, 2, 11)
    out = fedgm_select.estimate_multi(df, ["FedGM", "FedGrid", "FedSite", "FedLW", "FedMaha"],
                                      lasso_weights=True, warm_start=True, gamma_grid=grid,
                                      site_search=True, **cfg)
    for e in ("FedGM", "FedGrid", "FedSite", "FedLW"):
        check_result(out[e])
        check_result(out[f"{e}-BA@binned_t"])
    # the grid holds γ = 0 (equal weights) and γ = 1 (FedLW's matches)
    assert out["FedGrid"]["objective"] <= min(out["FedLW"]["objective"],
                                              out["FedMaha"]["objective"]) + 1e-12
    assert out["FedGM"]["objective"] <= out["FedLW"]["objective"] + 1e-12
    base = fedgm_select.estimate_multi(df, ["FedLW"], lasso_weights=True, **cfg)
    assert base["FedLW-BA@binned_t"]["tau"] == out["FedLW-BA@binned_t"]["tau"]
