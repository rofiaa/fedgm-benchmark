"""What FedDSM's messages reveal (docs/privacy_e2b.md): its releases on IST single-arm,
reproduced from src/estimators/feddsm.py, and their feature maps for the E1 tracing attack.

Rows of the attacked matrices are patients' (x, y): covariates then the outcome in the last
column, so one feature map can use both.
"""

import numpy as np

from src.estimators import feddsm


def ps_features(beta):
    """Feature map of a control site's final Newton release: p(1−p)·vech(x̃x̃ᵀ) (Hessian sum)
    and −p·x̃ (gradient sum for W = 0), x̃ = (x, 1), p = expit(x̃ᵀβ)."""
    def phi(XY):
        Xi = np.column_stack([XY[:, :-1], np.ones(len(XY))])
        p = 1 / (1 + np.exp(-Xi @ beta))
        iu = np.triu_indices(Xi.shape[1])
        H = (Xi[:, iu[0]] * Xi[:, iu[1]]) * (p * (1 - p))[:, None]
        return np.hstack([H, -p[:, None] * Xi])
    return phi


def prognostic_features(quad, interactions):
    """Feature map of a (site, fold) prognostic release: vech(b bᵀ) without the count, and
    b·y, on FedDSM's basis b(x)."""
    def phi(XY):
        B = feddsm._basis(XY[:, :-1], quad, None, interactions=interactions)
        iu = np.triu_indices(B.shape[1])
        BB = B[:, iu[0]] * B[:, iu[1]]
        return np.hstack([BB[:, :-1], B * XY[:, -1:]])  # last vech entry is 1·1 = the count
    return phi


def releases(df, seed):
    """FedDSM's internals on a single-arm frame (ps = "x", ATT), as estimate_multi computes
    them: (beta of the propensity fit, quad column indices, interactions flag, basis B,
    control fold labels, logit ê clipped as in FedDSM, cross-fitted m̂₀)."""
    x_cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X = df[x_cols].to_numpy(float)
    H, W, Y = df.H.to_numpy(int), df.W.to_numpy(int), df.Y.to_numpy(float)
    quad = [i for i, c in enumerate(x_cols) if df[c].nunique() > 2]
    lp_raw, _ = feddsm.fed_logistic_newton(X, W, H)
    Xi = np.column_stack([X, np.ones(len(X))])
    beta = np.linalg.lstsq(Xi, lp_raw, rcond=None)[0]
    e = np.clip(1 / (1 + np.exp(-lp_raw)), feddsm._CLIP, 1 - feddsm._CLIP)
    lp = np.log(e / (1 - e))
    n0 = int((W == 0).sum())
    use_int = feddsm._basis(X[:1], quad, None).shape[1] <= n0 / 2
    B = feddsm._basis(X, quad, None, interactions=use_int)
    fold_seed = int(np.random.SeedSequence(seed).generate_state(2)[0])
    mu0, fold = feddsm.fed_quad(B, Y, W, H, 0, seed=fold_seed)
    return dict(beta=beta, quad=quad, interactions=use_int, B=B, fold=fold, lp=lp, mu0=mu0)


def fold_fits(B, Y, W, fold, folds=5):
    """The 5 cross-fitted prognostic coefficient vectors (what the sums determine)."""
    c = W == 0
    G, g = B[c].T @ B[c], B[c].T @ Y[c]
    out = []
    for f in range(folds):
        r = c & (fold == f)
        out.append(np.linalg.lstsq(G - B[r].T @ B[r], g - B[r].T @ Y[r], rcond=None)[0])
    return np.array(out)


# --- Record reconstruction from a (site, fold) cell's prognostic sums ---------------------

def _vech_rows(B):
    iu = np.triu_indices(B.shape[1])
    return B[:, iu[0]] * B[:, iu[1]]


def _milp_equal(F, target, tol, time_limit, objective=None):
    """z in {0,1}^N with F z = target (rows scaled to max |F| = 1, tolerance tol in those
    units); returns (z or None, HiGHS status, seconds). HiGHS's presolve can declare these
    narrow equality systems infeasible when they are not (E2c: 40 of 195 IST cells), so an
    'infeasible' answer is retried once without presolve."""
    import time

    from scipy.optimize import Bounds, LinearConstraint, milp
    sc = np.abs(F).max(1)
    sc[sc == 0] = 1.0
    t0 = time.perf_counter()
    kw = dict(c=np.zeros(F.shape[1]) if objective is None else objective,
              constraints=LinearConstraint(F / sc[:, None], target / sc - tol, target / sc + tol),
              integrality=np.ones(F.shape[1]), bounds=Bounds(0, 1))
    res = milp(**kw, options={"time_limit": time_limit})
    if res.status == 2:
        left = max(time_limit - (time.perf_counter() - t0), 1.0)
        res = milp(**kw, options={"time_limit": left, "presolve": False})
    z = None if res.x is None else np.round(res.x).astype(bool)
    return z, int(res.status), time.perf_counter() - t0


def cell_membership(B_cand, BtB, tol=1e-6, time_limit=300, objective=None):
    """Which candidates (rows of B_cand: the attacker's population patients of the site, on
    FedDSM's basis) form the cell whose B'B was released? Integer program
    Σ z_i vech(b_i b_iᵀ) = vech(B'B), z binary. The count is the intercept entry, so it is
    part of the constraints. objective: optional linear cost (for evaluation only, e.g.
    to search for a second solution). Returns (mask over candidates or None, status, s)."""
    iu = np.triu_indices(BtB.shape[0])
    return _milp_equal(_vech_rows(B_cand).T, BtB[iu], tol, time_limit, objective)


def cell_outcomes(B_members, BtY, tol=1e-6, time_limit=300, objective=None):
    """Binary outcomes y of known members from the released B'Y: Σ y_i b_i = B'Y. Unique
    when the members' basis rows are linearly independent (cells up to the basis size);
    otherwise one of possibly several solutions. Returns (y or None, status, s)."""
    return _milp_equal(B_members.T, BtY, tol, time_limit, objective)
