"""Shared PS and prognostic tools: propensity.py (logistic Newton, regularized QDA,
outcome-adaptive LASSO) and prognostic.py's penalized scores."""

import numpy as np

from src.estimators import feddsm, propensity
from src.estimators.prognostic import cox_partial_loglik, penalized_control_score


def test_feddsm_reexports_the_moved_newton():
    assert feddsm.fed_logistic_newton is propensity.fed_logistic_newton


def test_rqda_recovers_gaussian_log_odds_and_survives_a_singular_treated_covariance():
    rng = np.random.default_rng(0)
    n1, n0, p = 300, 1500, 4
    A = np.diag([1.0, 2.0, 0.5, 1.0])
    X1 = rng.normal(size=(n1, p)) @ A + 0.5
    X0 = rng.normal(size=(n0, p))
    X, W = np.vstack([X1, X0]), np.r_[np.ones(n1, int), np.zeros(n0, int)]
    lp, sh = propensity.rqda_logit(X, W)

    def logpdf(x, mu, S):
        D = x - mu
        return -0.5 * np.linalg.slogdet(S)[1] - 0.5 * np.einsum(
            "ij,ij->i", D, np.linalg.solve(S, D.T).T)
    true = np.log(n1 / n0) + logpdf(X, 0.5, A @ A) - logpdf(X, 0.0, np.eye(p))
    assert np.corrcoef(lp, true)[0, 1] > 0.97
    X[W == 1, 3] = 0.0                      # constant among the treated: S_t singular
    lp2, sh2 = propensity.rqda_logit(X, W)
    assert np.isfinite(lp2).all() and sh2["shrinkage_t"] > 0


def test_outcome_adaptive_lasso_keeps_confounders_and_outcome_predictors_only():
    rng = np.random.default_rng(1)
    n = 2000
    X = rng.normal(size=(n, 6))  # X1 confounder, X2 outcome-only, X3 treatment-only
    W = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * X[:, 0] + 1.2 * X[:, 2]))))
    Y = 0.6 * X[:, 0] + 0.6 * X[:, 1] + W + rng.normal(size=n)
    for target in ("ATT", "ATE"):
        sel = set(propensity.outcome_adaptive_lasso(X, W, Y, target=target)["selected"])
        assert {0, 1} <= sel and 2 not in sel


def test_cox_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(80, 3))
    T = rng.integers(1, 20, 80).astype(float)          # ties
    E = rng.binomial(1, 0.6, 80)
    b = np.array([0.3, -0.2, 0.1])
    _, g = cox_partial_loglik(Z, T, E, b)
    num = [(cox_partial_loglik(Z, T, E, b + h)[0] - cox_partial_loglik(Z, T, E, b - h)[0]) / 2e-6
           for h in np.eye(3) * 1e-6]
    assert np.allclose(g, num, rtol=1e-5, atol=1e-6)


def test_penalized_scores_find_the_risk_factor():
    rng = np.random.default_rng(3)
    n = 1200
    X = rng.normal(size=(n, 5))
    X[:, 4] = rng.binomial(1, 0.3, n)
    W = rng.binomial(1, 0.2, n)
    H = rng.integers(0, 3, n)
    risk = 1.2 * X[:, 0] + 0.8 * X[:, 4]
    Y = rng.binomial(1, 1 / (1 + np.exp(-(risk - 1)))).astype(float)
    T = np.where(Y == 1, rng.exponential(30 / np.exp(risk)), 183.0)
    for model in ("lasso_logistic", "cox_lasso"):
        s, info = penalized_control_score(X, Y, W, H, seed=0, model=model, T=T)
        assert np.corrcoef(s, risk)[0, 1] > 0.8 and info["fevals"] > 0
