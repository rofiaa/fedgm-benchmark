"""The proposed heavy-tail pipeline's parts (docs/fedgm_heavytail.md)."""

import numpy as np
import pytest

from src.estimators import fedgm, fedgm_select
from src.estimators.common import check_result
from src.estimators.match_se import att_standard_errors
from tests.test_fedgm_fewer_rounds import _frame

CFG = dict(sigma="pooled_diag", smd_den="pooled", m=4, reuse=None)
SEL = dict(select="outcome", rule="1se", prognostic=False, empty="all", seed=7)


def test_treated_scaling():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.lognormal(size=300), rng.binomial(1, 0.5, 300)])
    W = (np.arange(300) < 80).astype(int)
    ns, iqr = (fedgm_select.treated_scaling(X, W, k) for k in ("ns", "iqr"))
    assert np.array_equal(ns[:, 1], X[:, 1]) and np.array_equal(iqr[:, 1], X[:, 1])
    assert abs(ns[W == 1, 0].mean()) < 1e-9 and abs(np.median(iqr[W == 1, 0])) < 1e-12
    # controls beyond the treated range all get the most extreme treated score
    out = X[:, 0] > X[W == 1, 0].max()
    assert out.sum() > 1 and len(np.unique(ns[out, 0])) == 1
    with pytest.raises(ValueError):
        fedgm_select.treated_scaling(X, W, "nope")


def test_tolerance_in_the_search_equals_the_logged_rule():
    df = _frame()
    ga = dict(pop_size=10, max_generations=12)
    rule = {"Stop": ("tol", 0.5, 2)}
    log = fedgm.estimate_multi(df, ["FedGM", "Stop"], seed=3, stop_rules=rule,
                               ga_params=dict(ga, wait_generations=12), **CFG)["Stop"]
    live = fedgm.estimate_multi(df, ["FedGM"], seed=3, **CFG,
                                ga_params=dict(ga, wait_generations=2, tol_kappa=0.5))["FedGM"]
    assert live["generations"] == log["generations"] and live["fedgm_w"] == log["fedgm_w"]


def test_standard_errors_cover_in_a_simple_design():
    rng, hits = np.random.default_rng(1), {k: 0 for k in ("se_prop", "se_pop", "se_cond")}
    for _ in range(200):
        Zt, Zc = rng.uniform(size=(150, 1)), rng.uniform(size=(1500, 1))
        rt, rc = 1 + rng.normal(size=150), rng.normal(size=1500)
        idx = fedgm.assign(fedgm.distances(Zt, Zc, np.ones(1)), 4, None)
        tau = np.mean(rt - rc[idx].mean(1))
        se = att_standard_errors(Zt, Zc, idx, rt, rc)
        for k in hits:
            hits[k] += abs(tau - 1) <= 1.96 * se[k]
    assert all(0.90 <= h / 200 <= 1.0 for h in hits.values()), hits


def test_the_proposed_pipeline_runs():
    df = _frame()
    for tr in ("ns", "iqr"):
        out = fedgm_select.estimate_multi(
            df, ["FedGM"], ba_models=("binned_t", "huber_ridge"), objective="w1_binned",
            warm_start=True, warm_power=0.5, x_transform=tr, se=True,
            ga_params=dict(pop_size=10, wait_generations=1, tol_kappa=0.01),
            **SEL, **dict(CFG, sigma="identity"))
        for k in ("binned_t", "huber_ridge"):
            r = out[f"FedGM-BA@{k}"]
            check_result(r)
            assert all(r[f"se_{v}"] > 0 for v in ("prop", "pop", "cond"))


def test_2x2_cells_share_treatment_sites_and_truth():
    from src.dgps import heavytail
    cells = [heavytail.generate_2x2(3, t, s) for t in heavytail.TAILS_2X2 for s in heavytail.SHAPES_2X2]
    for d in cells[1:]:
        assert (d.W == cells[0].W).all() and (d.H == cells[0].H).all()
        assert d.attrs["tau_true"] == cells[0].attrs["tau_true"]
    assert (cells[0][list(heavytail.TAIL)] > 0).all().all()          # exp(Z) > 0
    assert cells[2][list(heavytail.TAIL)].max().min() > cells[0][list(heavytail.TAIL)].max().max()
    with pytest.raises(ValueError):
        heavytail.generate_2x2(0, "t3", "loglinear")
