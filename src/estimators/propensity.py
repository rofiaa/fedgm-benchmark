"""Shared propensity-score tools (shared core: used by FedDSM and Fed-GenMatch).

- fed_logistic_newton: FedDSM's PS (moved here from feddsm.py on 2026-11-21, unchanged):
  logistic MLE of W on [X, 1] by distributed Newton from per-site gradient / Hessian
  sums (the exact pooled MLE). One round per Newton iteration.
- rqda_logit: regularized QDA. Class-conditional Gaussians with Ledoit-Wolf-shrunk
  covariances (toward a scaled identity) on covariates scaled by the pooled SD. The
  log-odds is quadratic in x. Shrinkage is needed in Bret's single-arm setting: the
  treated covariance is singular (rank 26 of 31 at 50 treated on IST). Federated: the
  treated moments are computed from the shareable treated rows; the controls need their
  per-site (n, Σx, Σxx') summed once (securely aggregated), plus the fourth-moment sums of
  Ledoit-Wolf's intensity (≈ 0.05 for IST's ≈ 2,760 controls, ≈ 0.3–0.4 for the treated;
  reported as extras).
- outcome_adaptive_lasso: Shortreed & Ertefaie (2017, Biometrics; check before citing).
  An adaptive-LASSO logistic PS whose penalty weights are |β̃_j|^(-γ) from an OLS outcome
  model Y ~ W + X, so covariates related only to treatment are penalized out. λ = n^e over
  the paper's grid, γ = 2(γ_cf − e + 1) with γ_cf = 2, chosen by the weighted absolute
  mean difference (wAMD). Two adaptations (ours, 2026-11-21):
  - wAMD uses ATT weights (treated 1, controls e/(1−e)) when target="ATT"; the paper
    uses ATE weights.
  - Y is divided by the outcome model's residual SD (scale_y="resid"). The penalty
    n^e |β̃|^(−γ) is not invariant to the scale of Y, and the grid assumes β̃ of order 1.
    As e → −∞ the rule keeps the covariates with |β̃| > n^(−1/2), the noise level of β̃
    only when the residual SD is 1. On IST (binary death, β̃ 0.01–0.09) the raw scale
    keeps 3 covariates at the grid's edge (e = −10) and drops the confounder
    "unconscious"; the residual scale keeps 9. scale_y="none" is the paper's.
"""

import numpy as np

CLIP = 1e-8  # FedDSM's clipping of ê


def clipped_logit(lp):
    """FedDSM's clipping: ê = expit(lp) clipped to [CLIP, 1 − CLIP], returned as a logit."""
    e = np.clip(1 / (1 + np.exp(-np.clip(lp, -700, 700))), CLIP, 1 - CLIP)
    return np.log(e / (1 - e))


def fed_logistic_newton(Xd, W, H, tol=1e-10, max_iter=100):
    """Logistic MLE of W on [Xd, 1] from per-site gradient / Hessian sums (distributed
    Newton-Raphson with step halving on the summed log-likelihood). Returns (linear
    predictor for every row, iterations)."""
    Xi = np.column_stack([Xd, np.ones(len(Xd))])
    sites = np.unique(H)

    def loglik(b):
        z = Xi @ b
        return float(np.sum(W * z - np.logaddexp(0, z)))

    beta = np.zeros(Xi.shape[1])
    ll = loglik(beta)
    for it in range(1, max_iter + 1):
        grad, hess = np.zeros_like(beta), np.zeros((len(beta), len(beta)))
        for k in sites:  # what site k sends
            r = H == k
            p = 1 / (1 + np.exp(-Xi[r] @ beta))
            grad += Xi[r].T @ (W[r] - p)
            hess += (Xi[r] * (p * (1 - p))[:, None]).T @ Xi[r]
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        t = 1.0
        while loglik(beta + t * step) < ll - 1e-12 and t > 1e-8:
            t /= 2
        beta = beta + t * step
        ll = loglik(beta)
        if np.max(np.abs(t * step)) < tol:
            break
    return Xi @ beta, it


def rqda_logit(X, W):
    """Log-odds of W = 1 under regularized QDA. Returns (logit for every row,
    dict(shrinkage_t, shrinkage_c)). Columns constant in both arms are dropped."""
    from sklearn.covariance import ledoit_wolf
    Xt, Xc = X[W == 1], X[W == 0]
    sd = np.sqrt((Xt.var(0, ddof=1) + Xc.var(0, ddof=1)) / 2)  # fedgm.pooled_sd
    keep = sd > 0
    Z = X[:, keep] / sd[keep]
    out = np.full(len(W), np.log(W.mean() / (1 - W.mean())))
    shrink = {}
    for arm, sign, name in ((1, 1.0, "t"), (0, -1.0, "c")):
        Za = Z[W == arm]
        mu = Za.mean(0)
        S, shrink[f"shrinkage_{name}"] = ledoit_wolf(Za)
        logdet = np.linalg.slogdet(S)[1]
        D = Z - mu
        q = np.einsum("ij,ij->i", D, np.linalg.solve(S, D.T).T)
        out += sign * (-0.5 * logdet - 0.5 * q)
    return out, {k: float(v) for k, v in shrink.items()}


OAL_EXPONENTS = (-10, -5, -2, -1, -0.75, -0.5, -0.25, 0.25, 0.49)


def _weighted_l1_logistic(Z, W, pen, cap=1e10):
    """argmin −loglik(a0, a) + Σ_j pen_j |a_j| (intercept unpenalized), by L-BFGS-B on
    a = a⁺ − a⁻ with a± ≥ 0. Columns with pen_j ≥ cap are fixed at 0.
    Returns (a0, a, function evaluations)."""
    from scipy.optimize import minimize
    free = np.flatnonzero(pen < cap)
    Zf, pf, q = Z[:, free], pen[free], len(free)

    def f(th):
        a = th[1:q + 1] - th[q + 1:]
        z = th[0] + Zf @ a
        r = W - 1 / (1 + np.exp(-z))
        g = -(Zf.T @ r)
        val = -np.sum(W * z - np.logaddexp(0, z)) + pf @ (th[1:q + 1] + th[q + 1:])
        return val, np.concatenate([[-r.sum()], g + pf, -g + pf])

    res = minimize(f, np.zeros(1 + 2 * q), jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] + [(0, None)] * (2 * q),
                   options=dict(maxiter=10000, maxfun=20000, ftol=1e-12, gtol=1e-8))
    a = np.zeros(Z.shape[1])
    a[free] = res.x[1:q + 1] - res.x[q + 1:]
    a[np.abs(a) < 1e-6] = 0.0
    return res.x[0], a, int(res.nfev)


def outcome_adaptive_lasso(X, W, Y, target="ATT", exponents=OAL_EXPONENTS, gcf=2.0,
                           scale_y="resid"):
    """Outcome-adaptive LASSO PS. Returns dict(selected = column indices of X with a
    non-zero PS coefficient at the chosen λ, logit = its linear predictor for every row,
    exponent = chosen e (λ = n^e), wamd, fevals = function evaluations over the grid).
    An exponent at the grid's edge (−10) means the criterion wanted a smaller penalty."""
    if target not in ("ATE", "ATT"):
        raise ValueError("target must be 'ATE' or 'ATT'")
    n = len(W)
    sd = X.std(0)
    keep = np.flatnonzero(sd > 0)
    Z = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    if scale_y not in ("resid", "none"):
        raise ValueError("scale_y must be 'resid' or 'none'")
    A = np.column_stack([np.ones(n), W, Z])
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    beta = coef[2:]
    if scale_y == "resid":
        beta = beta / np.sqrt(np.sum((Y - A @ coef) ** 2) / (n - A.shape[1]))
    best, fevals = None, 0
    for e in exponents:
        gam = 2 * (gcf - e + 1)
        with np.errstate(divide="ignore", over="ignore"):
            pen = n ** e * np.abs(beta) ** (-gam)
        a0, a, nf = _weighted_l1_logistic(Z, W, pen)
        fevals += nf
        lp = a0 + Z @ a
        ps = np.clip(1 / (1 + np.exp(-lp)), CLIP, 1 - CLIP)
        if target == "ATT":
            w = np.where(W == 1, 1.0, ps / (1 - ps))
        else:
            w = np.where(W == 1, 1 / ps, 1 / (1 - ps))
        t, c = W == 1, W == 0
        diff = np.average(Z[t], 0, w[t]) - np.average(Z[c], 0, w[c])
        wamd = float(np.sum(np.abs(beta) * np.abs(diff)))
        if best is None or wamd < best["wamd"]:
            best = dict(selected=keep[a != 0], logit=lp, exponent=e, wamd=wamd)
    best["fevals"] = fevals
    return best
