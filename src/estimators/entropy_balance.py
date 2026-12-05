"""Entropy balancing (Hainmueller 2012): control weights closest to base weights q in
Kullback-Leibler divergence whose covariate means equal a target (shared core; used by
docs/fedgm_calibration.md).

    min_w  sum_c w_c log(w_c / q_c)   s.t.  sum_c w_c x_c = target,  sum_c w_c = 1

solved through the dual: lambda minimizes f(lambda) = log sum_c q_c exp(lambda' z_c) with
z_c = (x_c - target) / s (s = the controls' SD), and w_c ∝ q_c exp(lambda' z_c). The
gradient of f is the weighted mean of z (the remaining imbalance in SD units) and its
Hessian the weighted covariance, so Newton's method needs, per iteration, the sums
sum_c q_c e^{lambda'z_c} (1, z_c, z_c z_c'): securely summable over sites.
"""

import numpy as np

TOL = 1e-6
MAX_ITER = 200
RIDGE = 1e-8


def _weights(Z, logq, lam):
    a = logq + Z @ lam
    a -= a.max()
    w = np.exp(a)
    return w / w.sum()


def _f(Z, logq, lam):
    a = logq + Z @ lam
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def eb_weights(Xc, target, base=None, tol=TOL, max_iter=MAX_ITER):
    """(weights summing to 1 over the rows of Xc, info).

    info: converged (max |imbalance| < tol in SD units), feasible (False if a column
    constant among Xc has a different target, so exact balance is impossible; such columns
    are dropped either way), iterations (Newton steps), max_imbalance (SD units, over the
    columns used), n_cols (columns used), n_eff (1 / sum w^2)."""
    Xc = np.asarray(Xc, float)
    target = np.asarray(target, float)
    q = np.ones(len(Xc)) if base is None else np.asarray(base, float)
    if np.any(q < 0) or q.sum() <= 0:
        raise ValueError("base weights must be non-negative with a positive sum")
    keep_rows = q > 0
    sd = Xc[keep_rows].std(0)
    const = sd <= 1e-12 * np.maximum(1.0, np.abs(Xc[keep_rows]).max(0))
    feasible = bool(np.all(np.abs(Xc[keep_rows][0, const] - target[const])
                           <= 1e-9 * np.maximum(1.0, np.abs(target[const])))) if const.any() else True
    cols = np.flatnonzero(~const)
    w = np.zeros(len(Xc))
    if len(cols) == 0:
        w[keep_rows] = q[keep_rows] / q[keep_rows].sum()
        return w, dict(converged=True, feasible=feasible, iterations=0, max_imbalance=0.0,
                       n_cols=0, n_eff=float(1 / np.sum(w ** 2)))
    Z = (Xc[keep_rows][:, cols] - target[cols]) / sd[cols]
    logq = np.log(q[keep_rows] / q[keep_rows].sum())
    lam = np.zeros(len(cols))
    it, converged = 0, False
    f = _f(Z, logq, lam)
    for it in range(1, max_iter + 1):
        wk = _weights(Z, logq, lam)
        g = wk @ Z
        if np.max(np.abs(g)) < tol:
            converged = True
            it -= 1
            break
        Zc = Z - g
        H = (Zc * wk[:, None]).T @ Zc
        step = np.linalg.lstsq(H + RIDGE * np.eye(len(cols)), -g, rcond=None)[0]
        t = 1.0
        while True:          # backtracking (Armijo) line search on the convex dual
            f_new = _f(Z, logq, lam + t * step)
            if f_new <= f + 1e-4 * t * (g @ step) or t < 1e-10:
                break
            t /= 2
        lam, f = lam + t * step, f_new
    wk = _weights(Z, logq, lam)
    w[keep_rows] = wk
    imb = float(np.max(np.abs(wk @ Z)))
    return w, dict(converged=converged or imb < tol, feasible=feasible, iterations=it,
                   max_imbalance=imb, n_cols=int(len(cols)), n_eff=float(1 / np.sum(w ** 2)))
