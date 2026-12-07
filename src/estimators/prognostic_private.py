"""Prognostic scores m̂0 with an explicit privacy level (shared core; design in
docs/prognostic_privacy.md, fixed 2026-11-22 before the run).

Setting: Bret's single-arm assumption. Treated rows are shareable; control rows stay at
their site. m̂0 is fitted on the controls only, so the privacy cost falls on them.
Anything computed from the treated rows is free (`public_info`): covariate ranges, cut
points, tree thresholds, the outcome's centre and clipping bound.

Cross-fitting as FedDSM: 5 folds within each site (prognostic.fold_labels). Controls
get the fit without their fold; treated get the fit on all controls.

Levels (what the control sites release):
- "L0": per site and fold (FedDSM today);
- "L1": per fold, summed over sites by secure aggregation, with a minimum cell size
  K_MIN for groups narrower than a fold (bins, leaves);
- a float ε: per-fold sums with Gaussian noise (no minimum cell size: the noise replaces
  it, and suppression decided on exact counts would itself leak), (ε, DELTA)-DP per control under add/remove-one
  adjacency. Every feature is in [−1, 1] (treated ranges, controls clipped into them)
  and Y is centred at the treated median and scaled into [−1, 1] by a bound from the
  treated. A control is in one fold, so the folds compose in parallel.

Models:
- sums_ridge (main, quad_ridge, binned_t, rff): ridge from the per-fold sums
  F'F, F'y, y'y; λ chosen by held-out fold error computed from the same sums (so a
  control's score depends on its own outcome only through that one choice, as in
  FedDSM's score="tuned").
- random_trees: data-independent random-split trees (thresholds at random treated
  values); sites release leaf counts and leaf sums of y only.
- treated_trees: the partition of a forest grown on the treated rows (public), filled by
  the controls' leaf sums (same release as random_trees).
- feat_transfer + sums_ridge: calibrate the treated forest's prediction f̂1(x) (public)
  to the controls with a 2-column (or 2 + d) ridge: very few released numbers, so
  little DP noise. Relies on Y(1) and Y(0) sharing prognostic structure.
"""

import numpy as np

from src.estimators.prognostic import continuous_columns, fold_labels

DELTA = 1e-6
K_MIN = 10
LAMBDAS = np.r_[0.0, np.logspace(-6, 3, 19)]   # penalty λ·n·||β||² (intercept free)
LEVELS = ("L0", "L1")


def analytic_gaussian_sigma(eps, delta, sens):
    """Smallest σ for which the Gaussian mechanism with L2 sensitivity `sens` is
    (eps, delta)-DP (analytic Gaussian mechanism, Balle & Wang 2018, Thm 8; check before
    citing)."""
    from scipy.optimize import brentq
    from scipy.stats import norm

    def gap(s):
        a, b = sens / (2 * s), eps * s / sens
        return norm.cdf(a - b) - np.exp(eps) * norm.cdf(-a - b) - delta

    return brentq(gap, 1e-8 * sens, 1e4 * sens * (1 + 1 / eps), xtol=1e-12 * sens)


def is_dp(level):
    return not isinstance(level, str)


def public_info(X, W, Y, bins=10):
    """What the shareable treated rows give: column ranges, continuous columns, their
    treated deciles, the outcome centre and clipping bound."""
    Xt, Yt = X[W == 1], Y[W == 1]
    lo, hi = Xt.min(0), Xt.max(0)
    cont = continuous_columns(X)       # column type: metadata
    probs = np.arange(1, bins) / bins
    edges = {j: np.unique(np.quantile(Xt[:, j], probs)) for j in cont}
    edges = {j: e[(e > lo[j]) & (e < hi[j])] for j, e in edges.items()}
    c = float(np.median(Yt))
    b = 2 * float(np.quantile(np.abs(Yt - c), 0.99))
    return dict(lo=lo, hi=hi, cont=cont, edges=edges, y_centre=c, y_bound=b if b > 0 else 1.0)


def scale(X, pub):
    """Columns mapped to [−1, 1] by the treated range (values outside are clipped);
    columns constant among the treated become 0."""
    lo, hi = pub["lo"], pub["hi"]
    rng = np.where(hi > lo, hi - lo, 1.0)
    Z = 2 * (np.clip(X, lo, hi) - lo) / rng - 1
    Z[:, hi <= lo] = 0.0
    return Z


# --- feature maps: every entry in [−1, 1], intercept last -----------------------------

def feat_main(Z, pub):
    return np.column_stack([Z, np.ones(len(Z))])


def feat_quad(Z, pub):
    C = Z[:, pub["cont"]]
    q = C.shape[1]
    prods = [C[:, [i]] * C[:, [j]] for i in range(q) for j in range(i + 1, q)]
    return np.column_stack([Z, C ** 2] + prods + [np.ones(len(Z))])


def bin_columns(X, pub):
    """Threshold indicators 1{x_j > c} at the treated deciles (raw scale), and for each
    column its covariate index."""
    cols, owner = [], []
    for j, es in pub["edges"].items():
        for e in es:
            cols.append((X[:, j] > e).astype(float))
            owner.append(j)
    return (np.column_stack(cols) if cols else np.zeros((len(X), 0))), np.array(owner, int)


def feat_rff(Z, Zt, n_features=300, seed=0):
    """cos(ZΩ + b), Ω ~ N(0, 1/h²), h = median distance between treated rows (scaled),
    public seed. Entries in [−1, 1]."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Zt), size=(min(500, len(Zt) * (len(Zt) - 1) // 2), 2))
    d = np.linalg.norm(Zt[idx[:, 0]] - Zt[idx[:, 1]], axis=1)
    h = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
    Om = rng.normal(0, 1 / h, size=(Z.shape[1], n_features))
    b = rng.uniform(0, 2 * np.pi, n_features)
    return np.column_stack([np.cos(Z @ Om + b), np.ones(len(Z))])


# --- outcome transform ----------------------------------------------------------------

def _y_transform(Y, pub, level):
    """(y used by the sites, function back to the outcome scale)."""
    c, b = pub["y_centre"], pub["y_bound"]
    if is_dp(level):
        return np.clip((Y - c) / b, -1, 1), (lambda p: c + b * p)
    return Y - c, (lambda p: c + p)


# --- minimum cell size for threshold columns (L1) -----------------------------------------

def k_rule_columns(T, owner, fold, ctrl, k=K_MIN):
    """Indices of threshold columns kept so that, within every covariate, every bin
    between kept thresholds has ≥ k controls in every fold (from the per-fold counts a
    secure aggregate releases). Greedy: drop the edge next to the smallest bin."""
    keep = []
    folds = np.unique(fold[ctrl])
    for j in np.unique(owner):
        cols = list(np.flatnonzero(owner == j))
        while cols:
            # counts above each kept threshold, per fold (thresholds sorted: above-counts decrease)
            above = np.array([[T[ctrl & (fold == f), c].sum() for c in cols] for f in folds])
            tot = np.array([(ctrl & (fold == f)).sum() for f in folds])[:, None]
            ext = np.column_stack([tot, above, np.zeros(len(folds))])
            bins = ext[:, :-1] - ext[:, 1:]            # (folds, len(cols)+1)
            worst = bins.min(0)
            if worst.min() >= k:
                break
            b = int(np.argmin(worst))                 # bin b lies between edges b-1 and b
            drop = b - 1 if b == len(cols) else (b if b == 0 else
                   (b - 1 if worst[b - 1] <= worst[b + 1] else b))
            cols.pop(drop)
        keep += cols
    return np.array(sorted(keep), int)


# --- sums-based ridge -------------------------------------------------------------------

def _ridge_path(G, g, lams):
    """Ridge coefficients (p × len(lams)) from F'F and F'y alone; the last column of F is
    the intercept (unpenalized, handled by centring from the same sums); penalty
    λ·n·||β||². Negative eigenvalues (noise) are floored at 0."""
    n = max(G[-1, -1], 1.0)
    xbar, ybar = G[:-1, -1] / n, g[-1] / n
    Gc = G[:-1, :-1] - n * np.outer(xbar, xbar)
    gc = g[:-1] - n * xbar * ybar
    s, V = np.linalg.eigh((Gc + Gc.T) / 2)
    s = np.maximum(s, 0)
    a = V.T @ gc
    den = s[:, None] + n * np.asarray(lams)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        coef = np.where(den > 1e-9 * max(s.max(), 1.0), a[:, None] / den, 0.0)
    beta = V @ coef
    return np.vstack([beta, ybar - xbar @ beta])


def sums_ridge(F, Y, W, H, seed, level, pub, folds=5, lambdas=LAMBDAS, noise_seed=0,
               sens="conservative", psd=False):
    """Ridge of y on F among the controls from per-fold sums (F'F, F'y, y'y), λ chosen by
    held-out fold error from the same sums. Returns (m̂0 for every row, info).
    sens: L2 sensitivity of one control's contribution under DP.
      "conservative" (phase 1): sqrt(p² + p + 1), as if all p² entries of F'F were released;
      "tight" (added 2026-11-27): only the upper triangle of F'F is released, and
        sum_{i<=j} (f_i f_j)² = (||f||⁴ + sum f_i⁴) / 2 <= (p² + p) / 2 for |f_i| <= 1, so
        sqrt((p² + p) / 2 + p + 1) (F'y adds <= p, y'y <= 1).
    psd: after the noise, replace each fold's noisy F'F by its nearest positive
      semi-definite matrix (eigenvalues clipped at 0). Post-processing of the release, so
      the DP guarantee is unchanged; it keeps the ridge solves and the held-out errors
      well posed (added 2026-11-27 after the DP step-1 smoke test)."""
    if sens not in ("conservative", "tight"):
        raise ValueError("sens must be 'conservative' or 'tight'")
    fold = fold_labels(W, H, 0, seed, folds)
    ctrl = W == 0
    y, back = _y_transform(Y, pub, level)
    p = F.shape[1]
    G, g, yy = np.zeros((folds, p, p)), np.zeros((folds, p)), np.zeros(folds)
    for f in range(folds):
        r = ctrl & (fold == f)
        G[f], g[f], yy[f] = F[r].T @ F[r], F[r].T @ y[r], y[r] @ y[r]
    info = dict(n_released=folds * (p * (p + 1) // 2 + p + 1), sigma=0.0)
    if is_dp(level):
        sens = (np.sqrt(p ** 2 + p + 1.0) if sens == "conservative"   # ||b||² ≤ p, |y| ≤ 1
                else np.sqrt((p ** 2 + p) / 2 + p + 1.0))
        sigma = analytic_gaussian_sigma(float(level), DELTA, sens)
        rng = np.random.default_rng(noise_seed)
        for f in range(folds):
            E = np.triu(rng.normal(0, sigma, (p, p)))
            G[f] += E + np.triu(E, 1).T
            g[f] += rng.normal(0, sigma, p)
            yy[f] += rng.normal(0, sigma)
            if psd:
                ev, V = np.linalg.eigh(G[f])
                G[f] = (V * np.clip(ev, 0, None)) @ V.T
        info["sigma"] = sigma
        lambdas = lambdas[lambdas > 0]
    Gt, gt = G.sum(0), g.sum(0)
    err = np.zeros(len(lambdas))
    paths = []
    for f in range(folds):
        Bf = _ridge_path(Gt - G[f], gt - g[f], lambdas)
        paths.append(Bf)
        err += yy[f] - 2 * g[f] @ Bf + np.sum(Bf * (G[f] @ Bf), 0)
    i = int(np.argmin(err))
    best = lambdas[i]
    pred = F @ _ridge_path(Gt, gt, [best])[:, 0]
    for f in range(folds):
        r = ctrl & (fold == f)
        pred[r] = F[r] @ paths[f][:, i]
    info.update(lam=float(best), p=p)
    return back(pred), info


# --- random-split trees -----------------------------------------------------------------

def build_trees(Zt, n_trees, depth, seed):
    """Split variable and threshold per node (heap order), from the treated rows only:
    a random column that varies among the treated, at a random treated value."""
    rng = np.random.default_rng(seed)
    usable = np.flatnonzero(Zt.max(0) > Zt.min(0))
    n_nodes = 2 ** depth - 1
    feat = rng.choice(usable, size=(n_trees, n_nodes))
    rows = rng.integers(0, len(Zt), size=(n_trees, n_nodes))
    return feat, Zt[rows, feat]


def leaf_index(Z, feat, thr, depth):
    """(n_trees, n) leaf ids."""
    n_trees = feat.shape[0]
    idx = np.zeros((n_trees, len(Z)), int)
    ar = np.arange(n_trees)[:, None]
    for _ in range(depth):
        f, t = feat[ar, idx], thr[ar, idx]
        go = Z[np.arange(len(Z))[None, :], f] > t
        idx = 2 * idx + 1 + go
    return idx - (2 ** depth - 1)


def leaf_sums_model(L, n_leaf, Y, W, H, seed, level, pub, shrink=5.0, folds=5, k=K_MIN,
                    noise_seed=0, use_tree=None):
    """Shared release for tree partitions fixed without the controls. L: (T, n) leaf ids
    in 0..n_leaf−1. Sites release, per fold and tree, each leaf's count and sum of y,
    plus the fold's count and sum. Prediction: leaf mean shrunk toward the global mean
    (prior count `shrink`), averaged over trees (over the trees with use_tree[t, i] for
    row i, if given). Returns (m̂0 for every row, info)."""
    n_trees = L.shape[0]
    fold = fold_labels(W, H, 0, seed, folds)
    ctrl = W == 0
    y, back = _y_transform(Y, pub, level)
    N, S = np.zeros((folds, n_trees, n_leaf)), np.zeros((folds, n_trees, n_leaf))
    n0, s0 = np.zeros(folds), np.zeros(folds)
    for f in range(folds):
        r = ctrl & (fold == f)
        for t in range(n_trees):
            N[f, t] = np.bincount(L[t, r], minlength=n_leaf)
            S[f, t] = np.bincount(L[t, r], weights=y[r], minlength=n_leaf)
        n0[f], s0[f] = r.sum(), y[r].sum()
    info = dict(n_released=folds * (2 * n_trees * n_leaf + 2), sigma=0.0, suppressed=0.0)
    if level == "L1":          # minimum cell size (not under DP: the noise replaces it, and
        small = N < k          # suppressing on exact counts would itself leak)
        info["suppressed"] = float(small.mean())
        N, S = np.where(small, 0.0, N), np.where(small, 0.0, S)
    if is_dp(level):
        sens = np.sqrt(2.0 * n_trees + 2.0)            # one leaf per tree, plus the fold totals
        sigma = analytic_gaussian_sigma(float(level), DELTA, sens)
        rng = np.random.default_rng(noise_seed)
        N, S = N + rng.normal(0, sigma, N.shape), S + rng.normal(0, sigma, S.shape)
        n0, s0 = n0 + rng.normal(0, sigma, folds), s0 + rng.normal(0, sigma, folds)
        info["sigma"] = sigma

    def predict(rows, use):
        Nt, St = N[use].sum(0), S[use].sum(0)
        ybar = s0[use].sum() / max(n0[use].sum(), 1.0)
        est = (St + shrink * ybar) / (np.maximum(Nt, 0) + shrink)     # (T, leaves)
        vals = est[np.arange(n_trees)[:, None], L[:, rows]]
        if use_tree is None:
            return vals.mean(0)
        u = use_tree[:, rows]
        cnt = u.sum(0)
        return np.where(cnt > 0, (vals * u).sum(0) / np.maximum(cnt, 1), vals.mean(0))

    pred = np.empty(len(Y))
    allf = np.ones(folds, bool)
    pred[:] = predict(np.arange(len(Y)), allf)
    for f in range(folds):
        r = np.flatnonzero(ctrl & (fold == f))
        use = allf.copy()
        use[f] = False
        pred[r] = predict(r, use)
    return back(pred), info


def random_trees(Z, Y, W, H, seed, level, pub, n_trees=200, depth=6, shrink=5.0,
                 folds=5, k=K_MIN, tree_seed=0, noise_seed=0):
    """Data-independent random-split trees (splits at random treated values) filled by
    the controls' leaf sums (leaf_sums_model)."""
    feat, thr = build_trees(Z[W == 1], n_trees, depth, tree_seed)
    L = leaf_index(Z, feat, thr, depth)
    return leaf_sums_model(L, 2 ** depth, Y, W, H, seed, level, pub, shrink, folds, k,
                           noise_seed)


def treated_forest(X, Y, W, seed, n_trees=100, min_leaf=5):
    """Random forest grown on the shareable treated rows (outcome Y(1)) only: public
    under the single-arm assumption. Returns (forest, f1) with f1 = its prediction for
    every row, out-of-bag for the treated (so a treated row's own outcome does not enter
    its own value)."""
    from sklearn.ensemble import RandomForestRegressor
    t = W == 1
    rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=min_leaf,
                               max_features=1 / 3, oob_score=True, random_state=int(seed),
                               n_jobs=1).fit(X[t], Y[t])
    f1 = rf.predict(X)
    oob = rf.oob_prediction_
    f1[t] = np.where(np.isfinite(oob), oob, f1[t])
    return rf, f1


def treated_trees(X, Y, W, H, seed, level, pub, rf, shrink=5.0, folds=5, k=K_MIN,
                  noise_seed=0):
    """The treated forest's partition (public) filled by the controls' leaf sums: the
    same release as random_trees. A treated row uses only the trees it was out of bag
    for (its own outcome shaped the others)."""
    L = rf.apply(X).T                                   # (T, n) node ids
    n_leaf = int(L.max()) + 1
    t_idx = np.flatnonzero(W == 1)
    use = np.ones(L.shape, bool)
    for j, inbag in enumerate(rf.estimators_samples_):
        use[j, t_idx[inbag]] = False
    return leaf_sums_model(L, n_leaf, Y, W, H, seed, level, pub, shrink, folds, k,
                           noise_seed, use_tree=use)


def feat_transfer(f1, pub_f1, Z=None):
    """Calibration features [f1 scaled to [−1, 1] by its treated range, (Z), 1]."""
    lo, hi = pub_f1
    s = np.clip(2 * (f1 - lo) / (hi - lo if hi > lo else 1.0) - 1, -1, 1)
    cols = [s[:, None]] + ([Z] if Z is not None else []) + [np.ones((len(f1), 1))]
    return np.column_stack(cols)


# --- exposure audit (exact differencing, D1/D8) -------------------------------------------

def exposure(groups, n_controls):
    """groups: iterable of integer arrays of control indices, one per released group
    (a group whose sums are released). Returns (share of controls alone in some group,
    share in a group of exactly 2 and never alone)."""
    alone = np.zeros(n_controls, bool)
    pair = np.zeros(n_controls, bool)
    for gidx in groups:
        if len(gidx) == 1:
            alone[gidx] = True
        elif len(gidx) == 2:
            pair[gidx] = True
    return float(alone.mean()), float((pair & ~alone).mean())


def partition_groups(labels, cells):
    """Groups = intersections of a label vector (bins or leaves) with release cells."""
    out = []
    for cell in cells:
        lab = labels[cell]
        order = np.argsort(lab, kind="stable")
        bounds = np.flatnonzero(np.diff(lab[order])) + 1
        out += [cell[o] for o in np.split(order, bounds)]
    return out


# --- the phase-1 choices as one call (docs/prognostic_privacy.md, phase 2) -----------------

PRIVATE_MODELS = ("quad_ridge", "binned_t")


def control_score_private(X, Y, W, H, seed, model, level="L1", folds=5, interact=None):
    """m̂0 for every row from the phase-1 candidates, as in the screen:
    - "quad_ridge": ridge on FedDSM's basis (main, squares, products), [−1, 1]-scaled;
    - "binned_t": ridge on main effects + 1{x > c} at the treated deciles; at L1, the
      k-rule keeps only thresholds with ≥ K_MIN controls per bin and fold.
    interact: column indices of X (e.g. the top selected covariates); "binned_t" then also
      gets their pairwise products z_i z_j (scaled, so still in [−1, 1]); added 2026-12-06
      (docs/fedgm_ci.md, step 2).
    Controls cross-fitted, treated from all controls. Returns (m̂0, info)."""
    if model not in PRIVATE_MODELS:
        raise ValueError(f"model must be one of {PRIVATE_MODELS}")
    pub = public_info(X, W, Y)
    Z = scale(X, pub)
    if model == "quad_ridge":
        F = feat_quad(Z, pub)
    else:
        T, owner = bin_columns(X, pub)
        if level == "L1" and T.shape[1]:
            T = T[:, k_rule_columns(T, owner, fold_labels(W, H, 0, seed, folds), W == 0)]
        ix = [] if interact is None else list(interact)
        P = [Z[:, [a]] * Z[:, [b]] for i, a in enumerate(ix) for b in ix[i + 1:]]
        F = np.column_stack([Z, T, *P, np.ones(len(W))])
    return sums_ridge(F, Y, W, H, seed, level, pub, folds=folds)
