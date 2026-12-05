"""Huber-ridge prognostic score on main effects, cross-fitted (docs/fedgm_heavytail.md): the
outcome model proposed for the heavy-tail-aware pipeline. Fitted centrally; a federated
version needs several weighted least-squares rounds, unlike the sums-only scores."""

import numpy as np
from sklearn.linear_model import HuberRegressor

from src.estimators.prognostic import fold_labels

ALPHAS = (1e-4, 1e-2, 1.0, 100.0)


def _fit(Z, y, alpha):
    return HuberRegressor(alpha=alpha, max_iter=500).fit(Z, y)


def huber_score(X, Y, W, H, seed, folds=5):
    """m̂0 for every row: controls from the folds without them, treated from all controls.
    Columns are standardized by the controls; the penalty is chosen by 5-fold CV (median
    absolute error) over the same folds."""
    c = W == 0
    mu, sd = X[c].mean(0), X[c].std(0)
    Z = (X - mu) / np.where(sd > 0, sd, 1.0)
    f = np.asarray(fold_labels(W, H, 0, seed, folds))
    scale = np.median(np.abs(Y[c] - np.median(Y[c]))) or 1.0
    y = (Y - np.median(Y[c])) / scale
    best = min(ALPHAS, key=lambda a: np.mean([
        np.median(np.abs(y[c & (f == k)] - _fit(Z[c & (f != k)], y[c & (f != k)], a)
                         .predict(Z[c & (f == k)]))) for k in range(folds)]))
    out = np.empty(len(Y))
    for k in range(folds):
        out[c & (f == k)] = _fit(Z[c & (f != k)], y[c & (f != k)], best).predict(Z[c & (f == k)])
    out[~c] = _fit(Z[c], y[c], best).predict(Z[~c])
    return np.median(Y[c]) + scale * out
