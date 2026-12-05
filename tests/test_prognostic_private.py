"""Checks for src/estimators/prognostic_private.py (docs/prognostic_privacy.md)."""

import numpy as np

from src.estimators import prognostic_private as pp
from src.estimators.prognostic import fold_labels


def _data(n=600, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    W = (rng.random(n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    H = rng.integers(0, 3, n)
    Y = np.where(X[:, 1] > 0, 2.0, 0.0) + X[:, 2] + rng.normal(0, 0.5, n)
    return X, W, H, Y


def test_ridge_path_matches_sklearn():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (200, 5))
    y = X @ np.arange(1, 6) + 3 + rng.normal(0, 0.1, 200)
    F = np.column_stack([X, np.ones(200)])
    lam = 0.05
    b = pp._ridge_path(F.T @ F, F.T @ y, [lam])[:, 0]
    r = Ridge(alpha=lam * 200).fit(X, y)
    assert np.allclose(b[:-1], r.coef_, atol=1e-8) and np.isclose(b[-1], r.intercept_)


def test_gaussian_sigma():
    s = [pp.analytic_gaussian_sigma(e, 1e-5, 1.0) for e in (0.5, 1.0, 3.0, 10.0)]
    assert all(a > b for a, b in zip(s, s[1:]))
    classic = np.sqrt(2 * np.log(1.25 / 1e-5))           # valid for ε ≤ 1
    assert 0 < s[1] < classic


def test_cross_fitting_ignores_own_outcome():
    X, W, H, Y = _data()
    pub = pp.public_info(X, W, Y)
    Z = pp.scale(X, pub)
    i = np.flatnonzero(W == 0)[3]
    Y2 = Y.copy()
    Y2[i] += 50.0
    for level in ("L0", "L1"):    # λ fixed: its choice uses every fold (as FedDSM's "tuned")
        lam = np.array([0.01])
        a, _ = pp.sums_ridge(pp.feat_main(Z, pub), Y, W, H, 0, level, pub, lambdas=lam)
        b, _ = pp.sums_ridge(pp.feat_main(Z, pub), Y2, W, H, 0, level, pub, lambdas=lam)
        assert np.isclose(a[i], b[i])
        a, _ = pp.random_trees(Z, Y, W, H, 0, level, pub, n_trees=20, depth=3)
        b, _ = pp.random_trees(Z, Y2, W, H, 0, level, pub, n_trees=20, depth=3)
        assert np.isclose(a[i], b[i])


def test_random_trees_leaf_means():
    X, W, H, Y = _data(n=300)
    pub = pp.public_info(X, W, Y)
    Z = pp.scale(X, pub)
    m, _ = pp.random_trees(Z, Y, W, H, 0, "L0", pub, n_trees=1, depth=2, shrink=0.0)
    feat, thr = pp.build_trees(Z[W == 1], 1, 2, 0)
    L = pp.leaf_index(Z, feat, thr, 2)[0]
    t = np.flatnonzero(W == 1)[0]
    same = (W == 0) & (L == L[t])
    assert np.isclose(m[t], Y[same].mean())


def test_k_rule_and_exposure():
    X, W, H, Y = _data(n=800)
    pub = pp.public_info(X, W, Y)
    T, owner = pp.bin_columns(X, pub)
    fold = fold_labels(W, H, 0, 0)
    ctrl = W == 0
    keep = pp.k_rule_columns(T, owner, fold, ctrl, k=40)
    for j in np.unique(owner):
        cols = [c for c in keep if owner[c] == j]
        for f in range(5):
            r = ctrl & (fold == f)
            above = [T[r, c].sum() for c in cols]
            bins = np.diff(np.r_[r.sum(), above, 0] * -1) * -1
            assert np.all(np.abs(bins) >= 40)
    g = [np.array([0]), np.array([1, 2]), np.array([3, 4, 5])]
    assert pp.exposure(g, 6) == (1 / 6, 2 / 6)


def test_treated_forest_candidates():
    X, W, H, Y = _data(n=800, seed=2)
    pub = pp.public_info(X, W, Y)
    rf, f1 = pp.treated_forest(X, Y, W, seed=0, n_trees=30)
    # a treated row's f1 does not depend on its own outcome (out of bag)
    t = np.flatnonzero(W == 1)[0]
    Y2 = Y.copy()
    Y2[t] += 100.0
    _, f1b = pp.treated_forest(X, Y2, W, seed=0, n_trees=30)
    assert np.isclose(f1[t], f1b[t])
    # leaf filling: a control's prediction ignores its own outcome
    i = np.flatnonzero(W == 0)[5]
    Y3 = Y.copy()
    Y3[i] += 50.0
    a, _ = pp.treated_trees(X, Y, W, H, 0, "L0", pub, rf)
    b, _ = pp.treated_trees(X, Y3, W, H, 0, "L0", pub, rf)
    assert np.isclose(a[i], b[i])
    # calibration recovers an affine map of f1
    F = pp.feat_transfer(f1, (f1[W == 1].min(), f1[W == 1].max()))
    Yc = np.where(W == 0, 2 * f1 + 1, Y)
    m, info = pp.sums_ridge(F, Yc, W, H, 0, "L0", pub, lambdas=np.array([0.0]))
    assert np.allclose(m[W == 0], (2 * f1 + 1)[W == 0], atol=1e-6) and info["p"] == 2


def test_private_scores_in_feddsm_and_fedgm():
    import pandas as pd
    from src.estimators import feddsm, fedgm_select
    X, W, H, Y = _data(n=500, seed=3)
    df = pd.DataFrame(X, columns=[f"X{i + 1}" for i in range(X.shape[1])])
    df["H"], df["W"], df["Y"] = H, W, Y
    for score in pp.PRIVATE_MODELS:
        m0, _ = pp.control_score_private(X, Y, W, H, 0, score)
        assert np.all(np.isfinite(m0))
        r = feddsm.estimate_multi(df, ["FedDSM"], target="ATT", seed=1, score=score)["FedDSM"]
        assert np.isfinite(r["tau"])
        out = fedgm_select.estimate_multi(df, ["FedMaha", "FedMaha-BA"], select="none",
                                          prognostic=False, seed=1, prog_model=score,
                                          m=4, reuse=None)
        assert out["FedMaha-BA"]["tau"] != out["FedMaha"]["tau"]
    try:
        feddsm.estimate_multi(df, ["FedDSM"], target="ATE", score="binned_t")
        raise AssertionError("ATE with a private score must fail")
    except ValueError:
        pass


def test_tight_sensitivity_bounds_one_controls_released_change():
    """The released vector is (upper triangle of F'F, F'y, y'y). One control with features
    in [-1, 1] and |y| <= 1 changes it by at most sqrt((p² + p)/2 + p + 1) in L2, with
    equality at f in {-1, 1}^p, |y| = 1; the conservative bound is larger."""
    import numpy as np
    rng = np.random.default_rng(0)
    p = 7
    iu = np.triu_indices(p)

    def change(f, y):
        return np.sqrt(np.sum(np.outer(f, f)[iu] ** 2) + np.sum((f * y) ** 2) + y ** 4)

    tight = np.sqrt((p ** 2 + p) / 2 + p + 1)
    for _ in range(200):
        f, y = rng.uniform(-1, 1, p), rng.uniform(-1, 1)
        assert change(f, y) <= tight + 1e-12
    assert np.isclose(change(np.sign(rng.normal(size=p)), 1.0), tight)
    assert np.sqrt(p ** 2 + p + 1) > tight
