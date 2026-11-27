"""src/estimators/fedgm.py: Bret Nestor's Fed-GenMatch design, run centrally."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from src.estimators import fedgm
from src.estimators.common import check_result


def _single_arm(seed=0, nt=40, nc=400, p=5):
    rng = np.random.default_rng(seed)
    Xc = rng.normal(size=(nc, p))
    Xt = rng.normal(0.5, 0.8, size=(nt, p))
    Xt[:, 1] = Xt[:, 0] + 0.1 * rng.normal(size=nt)     # strongly correlated pair
    Xc[:, 1] = Xc[:, 0] + 0.5 * rng.normal(size=nc)
    Xt[:, 4] = Xc[:, 4] = 0.0
    Xc[: nc // 3, 4] = 1.0                               # binary, constant among treated
    X = np.vstack([Xt, Xc])
    W = np.r_[np.ones(nt, int), np.zeros(nc, int)]
    df = pd.DataFrame(X, columns=[f"X{i}" for i in range(1, p + 1)])
    df["H"] = np.r_[np.full(nt, 9), rng.integers(0, 3, nc)]
    df["W"] = W
    df["Y"] = X[:, 0] + 2.0 * W + rng.normal(size=len(W))
    return df


def _split(df):
    X = df[[c for c in df if c[0] == "X"]].to_numpy(float)
    return X[df.W == 1], X[df.W == 0]


@pytest.mark.parametrize("sigma", fedgm.SIGMAS)
def test_federated_protocol_equals_central(sigma):
    """Site-by-site pieces (A - 2B + C, pooled matched moments) give the central
    matches and objective, for any split of the controls over sites."""
    df = _single_arm()
    Xt, Xc = _split(df)
    S, _ = fedgm.normaliser(Xt, Xc, sigma)
    rng = np.random.default_rng(1)
    sites = [Xc[:100], Xc[100:130], Xc[130:]]
    for m in (1, 3):
        w = 10 ** rng.uniform(-2, 2, Xt.shape[1])
        idx = fedgm.assign(fedgm.distances(Xt @ S, Xc @ S, w), m)
        idx_fed, obj_fed = fedgm.federated_objective(Xt, sites, S, w, m)
        np.testing.assert_array_equal(idx, idx_fed)
        assert obj_fed == pytest.approx(fedgm.bret_max_smd(Xt, Xc[idx.ravel()]), rel=1e-9)


def test_assignment_is_optimal_one_to_m_without_replacement():
    rng = np.random.default_rng(2)
    D = rng.random((6, 20))
    idx = fedgm.assign(D, 3)
    assert idx.shape == (6, 3) and len(np.unique(idx)) == 18
    r, c = linear_sum_assignment(np.repeat(D, 3, axis=0))
    assert D[np.arange(6)[:, None], idx].sum() == pytest.approx(D[r // 3, c].sum())
    with pytest.raises(ValueError):
        fedgm.assign(D, 4)


def test_normalisers():
    df = _single_arm()
    Xt, Xc = _split(df)
    raw, info_raw = fedgm.normaliser(Xt, Xc, "treated_raw")
    assert info_raw["sigma_rank"] == Xt.shape[1] - 1     # X5 is constant among treated
    assert np.allclose(raw[:, 4], 0) and np.allclose(raw, raw.T)
    shr, info = fedgm.normaliser(Xt, Xc, "treated_shrunk")
    assert info["sigma_rank"] == Xt.shape[1] and 0 < info["shrinkage"] < 1
    diag, _ = fedgm.normaliser(Xt, Xc, "diag")
    assert np.allclose(diag, np.diag(np.diag(diag)))
    p = 1 / (len(Xt) + 2)                                # floored binary variance
    assert diag[4, 4] == pytest.approx(1 / np.sqrt(p * (1 - p)))
    assert diag[0, 0] == pytest.approx(1 / Xt[:, 0].std(ddof=1))


def test_estimate_multi():
    df = _single_arm()
    out = fedgm.estimate_multi(df, seed=3, sigma="treated_shrunk",
                               ga_params={"pop_size": 20, "max_generations": 8})
    for r in out.values():
        check_result(r)
        assert r["unit_weights"].sum() == 2 * (df.W == 1).sum()
    gm, maha = out["FedGM"], out["FedMaha"]
    assert gm["max_smd_bret"] <= maha["max_smd_bret"] + 1e-12   # W = I is in the population
    assert all(1e-2 - 1e-12 <= v <= 1e2 + 1e-12 for v in gm["fedgm_w"].values())
    again = fedgm.estimate_multi(df, seed=3, sigma="treated_shrunk",
                                 ga_params={"pop_size": 20, "max_generations": 8})
    assert again["FedGM"]["tau"] == gm["tau"] and again["FedGM"]["fedgm_w"] == gm["fedgm_w"]
    with pytest.raises(ValueError):
        fedgm.estimate_multi(df, target="ATE")


# ---- Equation-level checks against the draft (Bret_GM_derivation.tex, Sec. 2.1-2.2) ----

def test_eq2_distance_from_the_formula():
    """distances() equals eq. 2 squared, computed literally with Sigma^{-1/2} from an
    independent symmetric square root (scipy.linalg.sqrtm)."""
    from scipy.linalg import sqrtm
    rng = np.random.default_rng(10)
    p = 4
    A = rng.normal(size=(p, p))
    sigma = A @ A.T + p * np.eye(p)
    S, rank = fedgm._inv_sqrt(sigma)
    S_ref = np.linalg.inv(np.real(sqrtm(sigma)))
    assert rank == p and np.allclose(S, S.T) and np.allclose(S, S_ref)
    assert np.allclose(S @ sigma @ S, np.eye(p))
    Xt, Xc, w = rng.normal(size=(3, p)), rng.normal(size=(5, p)), 10 ** rng.uniform(-2, 2, p)
    D = fedgm.distances(Xt @ S, Xc @ S, w)
    for i in range(3):
        for j in range(5):
            v = Xt[i] - Xc[j]
            assert D[i, j] == pytest.approx(v @ S_ref.T @ np.diag(w) @ S_ref @ v, rel=1e-10)


@pytest.mark.parametrize("m", [1, 2])
def test_eq8_assignment_is_the_brute_force_optimum(m):
    """Eq. 8: minimum total squared distance over all 1:m matchings without replacement,
    by enumeration."""
    from itertools import permutations
    rng = np.random.default_rng(11 + m)
    nt, nc = 3, 6
    D = rng.random((nt, nc))
    best = min(sum(D[i, perm[m * i + r]] for i in range(nt) for r in range(m))
               for perm in permutations(range(nc), m * nt))
    idx = fedgm.assign(D, m)
    assert len(np.unique(idx)) == m * nt
    assert D[np.arange(nt)[:, None], idx].sum() == pytest.approx(best)


def test_eq10_to_12_pooled_smd():
    """Eq. 10: pooled moments equal the matched controls' sample mean and variance;
    eq. 11-12: SMD with sqrt((s_t^2 + s_c^2)/2), s_t^2 = [S_t]_ll (ddof 1)."""
    rng = np.random.default_rng(12)
    Xt, Mc = rng.normal(size=(20, 3)), rng.normal(1, 2, size=(20, 3))
    sites = [Mc[:7], Mc[7:12], Mc[12:]]
    n = sum(len(s) for s in sites)
    s_sum, q_sum = sum(s.sum(0) for s in sites), sum((s ** 2).sum(0) for s in sites)
    mean_c = s_sum / n
    var_c = q_sum / (n - 1) - n / (n - 1) * mean_c ** 2
    assert np.allclose(mean_c, Mc.mean(0)) and np.allclose(var_c, Mc.var(0, ddof=1))
    smd = (Xt.mean(0) - mean_c) / np.sqrt((np.cov(Xt, rowvar=False).diagonal() + var_c) / 2)
    assert fedgm.bret_max_smd(Xt, Mc) == pytest.approx(np.abs(smd).max())


def test_search_returns_best_seen_within_box_and_starts_at_identity():
    """The GA keeps W = I in the first population, stays in the box, and returns the best
    individual evaluated (elitism)."""
    rng = np.random.default_rng(13)
    target = rng.uniform(-2, 2, 4)
    seen = []

    def fitness(g):
        seen.append((g.copy(), float(((g - target) ** 2).sum())))
        return seen[-1][1]

    genes, best, gens, n_evals = fedgm._search(fitness, 4, np.random.default_rng(1),
                                               **dict(fedgm.GA_DEFAULTS, pop_size=12,
                                                      max_generations=15))
    assert np.array_equal(seen[0][0], np.zeros(4))
    assert all((g >= -2).all() and (g <= 2).all() for g, _ in seen)
    assert n_evals == len(seen) and best == min(f for _, f in seen)
    assert fitness(genes) == pytest.approx(best)


def test_estimate_is_treated_mean_minus_matched_control_mean():
    df = _single_arm(seed=14)
    out = fedgm.estimate_multi(df, ["FedMaha"])["FedMaha"]
    w = out["unit_weights"].to_numpy()
    t, c = (df.W == 1).to_numpy(), (df.W == 0).to_numpy() & (w > 0)
    assert out["sigma"] == "treated_raw"
    assert out["tau"] == pytest.approx(df.Y[t].mean() - df.Y[c].mean())


def test_assign_with_replacement_and_reuse_cap():
    import itertools
    rng = np.random.default_rng(7)
    D = rng.random((4, 3))
    np.testing.assert_array_equal(fedgm.assign(D, 1, reuse=None)[:, 0], D.argmin(1))
    np.testing.assert_array_equal(fedgm.assign(D, 2, reuse=None), np.argsort(D, 1)[:, :2])
    idx = fedgm.assign(D, 1, reuse=2)[:, 0]
    assert np.bincount(idx, minlength=3).max() <= 2
    best = min(sum(D[i, j] for i, j in enumerate(js))
               for js in itertools.product(range(3), repeat=4)
               if max(np.bincount(js, minlength=3)) <= 2)
    assert np.isclose(D[np.arange(4), idx].sum(), best)
    with pytest.raises(ValueError):
        fedgm.assign(D, 1, reuse=1)  # 4 treated, 3 controls


def test_reuse_counts_multiplicity():
    rng = np.random.default_rng(3)
    n = 120
    X = rng.normal(size=(n, 2))
    W = (rng.random(n) < 0.3).astype(int)
    df = pd.DataFrame(X, columns=["X1", "X2"]).assign(W=W, Y=X[:, 0] + W)
    r = fedgm.estimate_multi(df, ["FedMaha"], reuse=None)["FedMaha"]
    uw = r["unit_weights"]
    assert uw[W == 0].sum() == W.sum() and r["n_distinct_controls"] == (uw[W == 0] > 0).sum()


def test_fixed_pooled_denominator_is_federated_and_not_gamed_by_control_variance():
    """G3: the draft's eq. 11 rewards a larger matched-control variance at the same mean
    gap (treated mean 10, SD 2; controls mean 11 with SD 2 vs 6: |SMD| 0.50 vs 0.22);
    the fixed pooled denominator does not. The pooled SD comes from one round of
    per-site sums, and the federated objective with it equals the central one."""
    rng = np.random.default_rng(4)
    Xt = (10 + 2 * rng.standard_normal(400))[:, None]
    Xt = 10 + 2 * (Xt - Xt.mean()) / Xt.std(ddof=1)
    z = rng.standard_normal(400)[:, None]
    z = (z - z.mean()) / z.std(ddof=1)
    A, B = 11 + 2 * z, 11 + 6 * z
    assert fedgm.bret_max_smd(Xt, A) == pytest.approx(0.5)
    assert fedgm.bret_max_smd(Xt, B) == pytest.approx(1 / np.sqrt(20))
    den = np.array([3.0])
    assert fedgm.fixed_max_smd(Xt, A, den) == fedgm.fixed_max_smd(Xt, B, den)

    df = _single_arm()
    Xt, Xc = _split(df)
    sites = [Xc[:100], Xc[100:130], Xc[130:]]
    den = fedgm.pooled_sd_federated(Xt, sites)
    np.testing.assert_allclose(den, fedgm.pooled_sd(Xt, Xc), rtol=1e-10)
    S, _ = fedgm.normaliser(Xt, Xc, "pooled_diag")
    assert np.allclose(S, np.diag(np.diag(S)))
    np.testing.assert_allclose(np.diag(S), 1 / den, rtol=1e-8)
    w = 10 ** rng.uniform(-2, 2, Xt.shape[1])
    idx, obj = fedgm.federated_objective(Xt, sites, S, w, 1, den=den)
    assert obj == pytest.approx(fedgm.fixed_max_smd(Xt, Xc[idx.ravel()], den), rel=1e-9)


def test_smd_den_option():
    df = _single_arm()
    ga = dict(pop_size=10, max_generations=3, wait_generations=2)
    old = fedgm.estimate_multi(df, seed=2, ga_params=ga)["FedGM"]
    assert old["smd_den"] == "matched" and old["objective"] == old["max_smd_bret"]
    new = fedgm.estimate_multi(df, seed=2, ga_params=ga, sigma="pooled_diag",
                               smd_den="pooled")["FedGM"]
    Xt, Xc = _split(df)
    uw = new["unit_weights"].to_numpy()[df.W.to_numpy() == 0]
    Xm = np.repeat(Xc, uw.astype(int), axis=0)
    assert new["objective"] == pytest.approx(
        fedgm.fixed_max_smd(Xt, Xm, fedgm.pooled_sd(Xt, Xc)))
    with pytest.raises(ValueError):
        fedgm.estimate_multi(df, smd_den="unknown")


def test_bias_adjusted_estimands_reuse_the_matches():
    rng = np.random.default_rng(11)
    n = 300
    X = rng.normal(size=(n, 3))
    W = rng.binomial(1, 1 / (1 + np.exp(-(X[:, 0] - 1))))
    Y = 2 * X[:, 0] + X[:, 1] + 1.0 * W + rng.normal(size=n)
    df = pd.DataFrame(X, columns=["X1", "X2", "X3"])
    df["W"], df["Y"], df["H"] = W, Y, rng.integers(0, 2, n)
    mu = 2 * X[:, 0] + X[:, 1]                       # the true prognostic score
    GA = dict(pop_size=10, max_generations=2, wait_generations=1)
    out = fedgm.estimate_multi(df, ["FedGM", "FedGM-BA", "FedMaha", "FedMaha-BA"], seed=1,
                               ga_params=GA, m=4, reuse=None, bias_adjust=mu)
    for e in ("FedGM", "FedMaha"):
        a, b = out[e], out[e + "-BA"]
        assert a["unit_weights"].equals(b["unit_weights"]) and b["bias_adjusted"]
        uw = a["unit_weights"].to_numpy()
        c = (W == 0)
        corr = mu[W == 1].mean() - np.sum(uw[c] * mu[c]) / np.sum(uw[c])
        assert np.isclose(a["tau"] - b["tau"], corr)
        # with the true score, BA removes the residual covariate bias: τ̂ ≈ 1
        assert abs(b["tau"] - 1.0) < 0.5
    with pytest.raises(ValueError):
        fedgm.estimate_multi(df, ["FedMaha-BA"])


def test_m_nearest_equals_stable_argsort_with_ties():
    rng = np.random.default_rng(12)
    D = rng.integers(0, 6, size=(40, 30)).astype(float)   # many ties
    for m in (1, 3, 4, 30):
        assert np.array_equal(fedgm._m_nearest(D, m),
                              np.argsort(D, axis=1, kind="stable")[:, :m])


def test_match_diagnostics_are_extras_and_do_not_change_the_search():
    """docs/fedgm_objective.md: the diagnostics are computed from the final match only,
    and adding the FedMaha reference does not change FedGM's search."""
    from src.estimators.balance import match_diagnostics
    df = _single_arm(seed=4)
    ga = {"pop_size": 16, "max_generations": 6}
    for den in ("matched", "pooled"):
        a = fedgm.estimate_multi(df, ["FedGM"], seed=3, ga_params=ga, smd_den=den)["FedGM"]
        b = fedgm.estimate_multi(df, ["FedGM", "FedMaha"], seed=3, ga_params=ga,
                                 smd_den=den)["FedGM"]
        assert a["tau"] == b["tau"] and a["fedgm_w"] == b["fedgm_w"]
        x = [c for c in df if c[0] == "X"]
        d = match_diagnostics(df[x], df["W"], a["unit_weights"].to_numpy())
        assert all(a[k] == v or (np.isnan(a[k]) and np.isnan(v)) for k, v in d.items())
        assert a["diag_vr_worst"] >= 1 and 0 <= a["diag_vr_out"] <= 1


def test_variance_ratio_sign():
    from src.estimators.balance import match_diagnostics
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"X1": np.r_[rng.normal(0, 1, 200), rng.normal(0, 3, 200)]})
    W = np.r_[np.ones(200), np.zeros(200)].astype(int)
    d = match_diagnostics(X, W, np.ones(400))
    assert d["diag_vr_logmean"] < np.log(0.2) and d["diag_vr_out"] == 1.0
    assert np.isclose(d["diag_vr_worst"], np.exp(-d["diag_vr_logmean"]))


def test_treated_sd_denominator():
    """smd_den="treated": objective = max |mean diff| / floored treated SD at the result."""
    df = _single_arm(seed=5)
    df["X5"] = (df["X1"] > 0.8).astype(float)               # a binary covariate
    ga = {"pop_size": 16, "max_generations": 6}
    r = fedgm.estimate_multi(df, ["FedGM"], seed=1, ga_params=ga, smd_den="treated")["FedGM"]
    x = [c for c in df if c[0] == "X"]
    X, W = df[x].to_numpy(float), df["W"].to_numpy()
    uw = r["unit_weights"].to_numpy()
    diff = X[W == 1].mean(0) - np.average(X[W == 0], axis=0, weights=uw[W == 0])
    var, binary = fedgm._floored_treated_var(X[W == 1], X)
    assert binary[x.index("X5")]
    assert np.isclose(r["objective"], np.max(np.abs(diff) / np.sqrt(var)))
    with pytest.raises(ValueError):
        fedgm.estimate_multi(df, ["FedGM"], seed=1, ga_params=ga, smd_den="bogus")


@pytest.mark.parametrize("sigma", fedgm.SIGMAS)
def test_normalisers_with_one_matching_variable(sigma):
    """A selection can keep one covariate: every normaliser must give a 1 x 1 matrix
    (np.cov returns a scalar there; bug found 2026-11-24, docs/fedgm_normaliser.md)."""
    rng = np.random.default_rng(0)
    Xt, Xc = rng.normal(size=(30, 1)), rng.normal(1, 2, size=(200, 1))
    S, info = fedgm.normaliser(Xt, Xc, sigma)
    assert S.shape == (1, 1) and np.isfinite(S).all() and info["sigma_rank"] == 1
