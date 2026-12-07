"""Group LASSO for covariate selection on a basis with several columns per covariate
(docs/findings_fedgm.md G26/G28; added 2026-12-05).

Minimises (1/2n)||y - F b||^2 + lam * sum_g sqrt(r_g) ||Q-coefficients of group g||, each group's
columns orthonormalised first (Q_g'Q_g / n = I, r_g = the group's rank; the standard
"orthonormalised" group LASSO, as in grpreg). Block coordinate descent with an active set,
warm starts along a log-spaced path, K-fold CV with the min or 1-SE rule (as lasso_select).
Centralized; a federated fit would need the per-site Gram matrices (not implemented).
"""

import numpy as np
from sklearn.model_selection import KFold


def _orthonormalise(F, groups, ids):
    """Per group: (Q_g * sqrt(n), T_g) with F_g T_g = Q_g * sqrt(n) on the fitting rows."""
    n, out = len(F), []
    for g in ids:
        U, s, Vt = np.linalg.svd(F[:, groups == g], full_matrices=False)
        keep = s > 1e-8 * max(s.max(), 1e-300)
        out.append((U[:, keep] * np.sqrt(n), Vt[keep].T / s[keep] * np.sqrt(n)))
    return out


def _path(Q, y, lams, tol=1e-5, max_sweeps=500):
    """Coefficients (list per group) at each lam, warm-started."""
    n = len(y)
    w = [np.sqrt(q.shape[1]) for q, _ in Q]
    beta = [np.zeros(q.shape[1]) for q, _ in Q]
    r, path = y.copy(), []
    for lam in lams:
        for sweep in range(max_sweeps):
            groups = range(len(Q)) if sweep % 10 == 0 else [g for g in range(len(Q)) if beta[g].any()]
            change = 0.0
            for g in groups:
                q = Q[g][0]
                z = q.T @ r / n + beta[g]
                nz = np.linalg.norm(z)
                new = (1 - lam * w[g] / nz) * z if nz > lam * w[g] else np.zeros_like(z)
                d = new - beta[g]
                if d.any():
                    r -= q @ d
                    beta[g] = new
                    change = max(change, np.abs(d).max())
            if change < tol and sweep % 10 == 0:
                break
        path.append([b.copy() for b in beta])
    return path


def group_lasso_select(F, y, groups, seed, folds=5, rule="1se", n_lambda=30, ratio=0.01):
    """Group labels with a non-zero coefficient at the CV-chosen penalty."""
    if rule not in ("min", "1se"):
        raise ValueError("rule must be 'min' or '1se'")
    groups = np.asarray(groups)
    sd = F.std(0)
    F, groups = F[:, sd > 0], groups[sd > 0]
    ids = np.unique(groups)
    Fc, yc = F - F.mean(0), y - y.mean()
    Q = _orthonormalise(Fc, groups, ids)
    n = len(y)
    lmax = max(np.linalg.norm(q.T @ yc / n) / np.sqrt(q.shape[1]) for q, _ in Q)
    lams = lmax * np.logspace(0, np.log10(ratio), n_lambda)
    loss = np.zeros((folds, n_lambda))
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(F)):
        mu, ym = F[tr].mean(0), y[tr].mean()
        Qk = _orthonormalise(F[tr] - mu, groups, ids)
        Xte = [(F[te] - mu)[:, groups == g] @ T for g, (_, T) in zip(ids, Qk)]
        for j, beta in enumerate(_path(Qk, y[tr] - ym, lams)):
            pred = ym + sum(x @ b for x, b in zip(Xte, beta) if b.any())
            loss[k, j] = np.mean((y[te] - pred) ** 2)
    m, se = loss.mean(0), loss.std(0, ddof=1) / np.sqrt(folds)
    j = int(np.argmin(m))
    if rule == "1se":
        j = int(np.flatnonzero(m <= m[j] + se[j]).min())   # lams decrease: the first = largest
    beta = _path(Q, yc, lams[: j + 1])[-1]
    return np.array([g for g, b in zip(ids, beta) if b.any()])
