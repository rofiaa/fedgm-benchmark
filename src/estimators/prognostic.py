"""Shared outcome-side tools: the cross-fitted prognostic score and LASSO covariate
selection (shared core: used by FedDSM and by Fed-GenMatch's selection arms).

The prognostic fit is FedDSM's (moved here from feddsm.py on 2026-11-21, unchanged):
least squares of Y on a basis (main effects, squares and pairwise products of the
continuous covariates, intercept) among one arm's units, from summed per-site, per-fold
sufficient statistics B'B and B'Y: the exact pooled fit. Cross-fitted: a unit's score
comes from the fit without its fold. Privacy: those per-(site, fold) sums disclose the
cell's records and outcomes (findings_feddsm D2); pooled over sites, membership
inference is reduced but not removed (D3).

LASSO selection (docs/fedgm_selection.md): fitted centrally on the pooled data here.
The linear LASSO depends on the data only through X'X, X'Y and Y'Y, so a federated
version needs the same sums as the prognostic fit; the logistic one would need a
distributed proximal-Newton fit (not implemented).
"""

import numpy as np


def fold_labels(W, H, arm, seed, folds=5):
    """Cross-fitting folds: each site splits its arm-`arm` units into `folds` folds
    (site order, one RNG); -1 for the other arm. These (site, arm, fold) cells are
    what fed_quad's per-site sufficient statistics are computed over."""
    rng = np.random.default_rng(seed)
    fold = np.full(len(W), -1)
    for k in np.unique(H):
        rows = np.flatnonzero((W == arm) & (H == k))
        fold[rows] = rng.permutation(len(rows)) % folds
    return fold


def basis(X, quad, D=None, interactions=True):
    """Main effects, squares (and pairwise products) of the columns `quad`, optional
    extra columns D, intercept."""
    C = X[:, quad]
    d = C.shape[1]
    cols = [X, C**2]
    if interactions:
        cols += [C[:, [i]] * C[:, [j]] for i in range(d) for j in range(i + 1, d)]
    if D is not None:
        cols.append(D)
    cols.append(np.ones((len(X), 1)))
    return np.column_stack(cols)


def fed_quad(B, Y, W, H, arm, seed, folds=5):
    """Least squares of Y on the basis B among arm-`arm` units from summed per-site,
    per-fold sufficient statistics (B'B, B'Y), cross-fitted with site-wise folds.
    Returns (predictions for every row, fold labels; -1 for the other arm)."""
    n, p = B.shape
    fold = fold_labels(W, H, arm, seed, folds)
    G, g = np.zeros((folds, p, p)), np.zeros((folds, p))
    for k in np.unique(H):  # what site k sends: its per-fold B'B and B'Y
        for f in range(folds):
            r = (H == k) & (fold == f)
            G[f] += B[r].T @ B[r]
            g[f] += B[r].T @ Y[r]
    pred = B @ np.linalg.lstsq(G.sum(0), g.sum(0), rcond=None)[0]
    for f in range(folds):
        beta = np.linalg.lstsq(G.sum(0) - G[f], g.sum(0) - g[f], rcond=None)[0]
        pred[fold == f] = B[fold == f] @ beta
    return pred, fold


def continuous_columns(X):
    """Indices of columns with more than two distinct values (FedDSM's quad_cols rule)."""
    return [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 2]


def control_score(X, Y, W, H, seed, folds=5, interactions="auto"):
    """m̂0 for every row, FedDSM's prespecified model (ps = "x"): basis on all
    covariates, products while the basis has at most n_controls / 2 columns; controls
    cross-fitted, treated from the full control fit. Returns (m0, basis size)."""
    quad = continuous_columns(X)
    use_int = interactions
    if interactions == "auto":
        use_int = basis(X[:1], quad).shape[1] <= (W == 0).sum() / 2
    B = basis(X, quad, interactions=bool(use_int))
    return fed_quad(B, Y, W, H, 0, seed=seed, folds=folds)[0], B.shape[1]


def lasso_select(X, y, kind, seed, folds=5, rule="min", return_slopes=False):
    """Indices of the columns of X with a non-zero coefficient in a cross-validated
    LASSO (standardized columns; constant columns are never selected).
    kind: "linear" (squared error) or "logistic" (binary y, log loss).
    rule: "min" (penalty minimizing the mean CV loss) or "1se" (the largest penalty
    whose mean CV loss is within one standard error of the minimum: sparser).
    return_slopes: also return the fitted slope per unit of each column of X (the
    standardized coefficient / the column's SD; 0 for unselected and constant columns),
    for docs/fedgm_objective_swap.md (added 2026-12-02)."""
    from sklearn.linear_model import Lasso, LassoCV, LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import KFold, StratifiedKFold
    if rule not in ("min", "1se"):
        raise ValueError("rule must be 'min' or '1se'")
    sd = X.std(0)
    keep = np.flatnonzero(sd > 0)
    Z = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    if kind == "linear":
        cv = KFold(folds, shuffle=True, random_state=seed)
        fit = LassoCV(cv=cv, n_alphas=50, max_iter=20000).fit(Z, y)
        coef = fit.coef_
        if rule == "1se":
            loss = fit.mse_path_.mean(1)
            se = fit.mse_path_.std(1, ddof=1) / np.sqrt(folds)
            j = int(np.argmin(loss))
            alpha = fit.alphas_[loss <= loss[j] + se[j]].max()
            coef = Lasso(alpha=alpha, max_iter=20000).fit(Z, y).coef_
    elif kind == "logistic":
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        fit = LogisticRegressionCV(Cs=20, cv=cv, penalty="l1", solver="liblinear",
                                   scoring="neg_log_loss", max_iter=5000).fit(Z, y)
        coef = fit.coef_.ravel()
        if rule == "1se":
            sc = next(iter(fit.scores_.values()))          # (folds, Cs), higher is better
            m, se = sc.mean(0), sc.std(0, ddof=1) / np.sqrt(folds)
            j = int(np.argmax(m))
            C = fit.Cs_[m >= m[j] - se[j]].min()
            coef = LogisticRegression(C=C, penalty="l1", solver="liblinear",
                                      max_iter=5000).fit(Z, y).coef_.ravel()
    else:
        raise ValueError("kind must be 'linear' or 'logistic'")
    chosen = keep[np.abs(coef) > 1e-10]
    if not return_slopes:
        return chosen
    slopes = np.zeros(X.shape[1])
    slopes[keep] = np.where(np.abs(coef) > 1e-10, coef, 0.0) / sd[keep]
    return chosen, slopes


# --- Penalized prognostic scores (2026-11-21, docs/fedgm_ps_prog.md) -------------------
# Alternatives to FedDSM's least-squares m̂0, on the same basis (control_score's rule) and
# the same site-wise cross-fitting folds. The penalty is chosen once by 5-fold CV on all
# controls (as lasso_select), then held fixed in the cross-fit. Returned on the linear-
# predictor scale (log-odds or log-hazard). Federation: each is an iterative fit (one
# round per function evaluation; Cox also needs the risk-set sums pooled across sites at
# every event time); `fevals` counts the evaluations, CV included.

PROG_MODELS = ("quad", "lasso_logistic", "cox_lasso")


def _l1_min(fun, n_free, p, lam, x0=None):
    """argmin fun(free, beta)[0] + lam * |beta|_1 by L-BFGS-B on beta = b+ - b-.
    fun returns (value, grad_free, grad_beta). Returns (free, beta, theta, nfev)."""
    from scipy.optimize import minimize

    def f(th):
        b = th[n_free:n_free + p] - th[n_free + p:]
        v, gf, gb = fun(th[:n_free], b)
        return v + lam * th[n_free:].sum(), np.concatenate([gf, gb + lam, -gb + lam])

    x0 = np.zeros(n_free + 2 * p) if x0 is None else x0
    res = minimize(f, x0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] * n_free + [(0, None)] * (2 * p),
                   options=dict(maxiter=5000, maxfun=10000, ftol=1e-11, gtol=1e-7))
    th = res.x
    b = th[n_free:n_free + p] - th[n_free + p:]
    b[np.abs(b) < 1e-8] = 0.0
    return th[:n_free], b, th, int(res.nfev)


def _logistic_loss(Z, y):
    n = len(y)

    def fun(a0, b):
        z = a0[0] + Z @ b
        r = y - 1 / (1 + np.exp(-z))
        return (-np.sum(y * z - np.logaddexp(0, z)) / n, np.array([-r.sum() / n]),
                -(Z.T @ r) / n)
    return fun


def cox_partial_loglik(Z, T, E, b):
    """Breslow partial log-likelihood and its gradient at b."""
    order = np.argsort(T, kind="stable")
    Ts, Zs, Es = T[order], Z[order], E[order]
    first = np.searchsorted(Ts, Ts, side="left")           # start of each risk set
    eta = Zs @ b
    m = eta.max()
    w = np.exp(eta - m)
    S0 = np.cumsum(w[::-1])[::-1][first]
    S1 = np.cumsum((w[:, None] * Zs)[::-1], axis=0)[::-1][first]
    ev = Es == 1
    ll = float(np.sum(eta[ev] - m - np.log(S0[ev])))
    grad = Zs[ev].sum(0) - (S1[ev] / S0[ev][:, None]).sum(0)
    return ll, grad


def _cox_loss(Z, T, E):
    n = len(T)

    def fun(_, b):
        ll, g = cox_partial_loglik(Z, T, E, b)
        return -ll / n, np.zeros(0), -g / n
    return fun


def _lambda_max(model, Z, y, T):
    n = len(Z)
    if model == "lasso_logistic":
        return np.max(np.abs(Z.T @ (y - y.mean()))) / n
    return np.max(np.abs(cox_partial_loglik(Z, T, y, np.zeros(Z.shape[1]))[1])) / n


def _fit_path(model, Z, y, T, lams):
    """Warm-started fits along lams (decreasing). Returns [(free, beta)], fevals."""
    fun = _logistic_loss(Z, y) if model == "lasso_logistic" else _cox_loss(Z, T, y)
    n_free = 1 if model == "lasso_logistic" else 0
    out, th, nf = [], None, 0
    for lam in lams:
        a, b, th, k = _l1_min(fun, n_free, Z.shape[1], lam, th)
        out.append((a, b))
        nf += k
    return out, nf


def _heldout(model, Zte, yte, Tte, a, b, Zall=None, yall=None, Tall=None, Ztr=None,
             ytr=None, Ttr=None):
    """Held-out loss (lower is better): log loss for logistic; for Cox the
    Verweij-van Houwelingen cross-validated partial likelihood, PL_all - PL_train."""
    if model == "lasso_logistic":
        z = a[0] + Zte @ b
        return -np.mean(yte * z - np.logaddexp(0, z))
    return -(cox_partial_loglik(Zall, Tall, yall, b)[0] - cox_partial_loglik(Ztr, Ttr, ytr, b)[0])


def penalized_control_score(X, Y, W, H, seed, model="lasso_logistic", T=None, folds=5,
                            cv_folds=5, n_lambda=15, interactions="auto"):
    """Cross-fitted penalized prognostic score among the controls.
    model: "lasso_logistic" (Y binary) or "cox_lasso" (T = time, Y = event indicator;
    T is needed for the controls only). Returns (score for every row, info dict:
    basis, lambda, n_nonzero, fevals)."""
    from sklearn.model_selection import KFold
    if model not in ("lasso_logistic", "cox_lasso"):
        raise ValueError("model must be 'lasso_logistic' or 'cox_lasso'")
    if model == "cox_lasso" and T is None:
        raise ValueError("cox_lasso needs T")
    quad = continuous_columns(X)
    use_int = interactions
    if interactions == "auto":
        use_int = basis(X[:1], quad).shape[1] <= (W == 0).sum() / 2
    B = basis(X, quad, interactions=bool(use_int))[:, :-1]          # no intercept column
    c = W == 0
    sd = B[c].std(0)
    keep = sd > 0
    Z = (B[:, keep] - B[c][:, keep].mean(0)) / sd[keep]
    Zc, yc = Z[c], Y[c].astype(float)
    Tc = None if T is None else np.asarray(T, float)[c]
    lams = _lambda_max(model, Zc, yc, Tc) * np.logspace(0, -3, n_lambda)

    # penalty by CV on all controls (random folds)
    cv = np.zeros(n_lambda)
    fevals = 0
    for tr, te in KFold(cv_folds, shuffle=True, random_state=seed % 2**31).split(Zc):
        sl = (lambda v, idx: None if v is None else v[idx])
        path, nf = _fit_path(model, Zc[tr], yc[tr], sl(Tc, tr), lams)
        fevals += nf
        for i, (a, b) in enumerate(path):
            cv[i] += _heldout(model, Zc[te], yc[te], sl(Tc, te), a, b, Zc, yc, Tc,
                              Zc[tr], yc[tr], sl(Tc, tr))
    i_best = int(np.argmin(cv))
    lam_path = lams[:i_best + 1]

    def fit(rows):
        path, nf = _fit_path(model, Zc[rows], yc[rows], None if Tc is None else Tc[rows],
                             lam_path)
        return path[-1], nf

    (a, b), nf = fit(np.arange(len(yc)))
    fevals += nf
    off = a[0] if model == "lasso_logistic" else 0.0
    score = off + Z @ b
    fold = fold_labels(W, H, 0, seed, folds)[c]
    sc = score[c].copy()
    for f in range(folds):
        (af, bf), nf = fit(np.flatnonzero(fold != f))
        fevals += nf
        sc[fold == f] = (af[0] if model == "lasso_logistic" else 0.0) + Zc[fold == f] @ bf
    score[c] = sc
    return score, dict(basis=int(Z.shape[1]), lam=float(lams[i_best]),
                       n_nonzero=int((b != 0).sum()), fevals=fevals)
