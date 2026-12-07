"""Bret Nestor's federated genetic matching (Fed-GenMatch draft, 2026-11, Sec. 2.2), run
centrally, with a choice of the covariance normaliser Sigma (docs/fedgm_ablation.md).

Design (draft eqs. 2-13), single-arm ATT:
  - distance d^2(i, j) = (x_i - x_j)' S W S (x_i - x_j), S = Sigma^{-1/2} the symmetric
    inverse square root (eigendecomposition), W = diag(w), w in [1e-2, 1e2];
  - optimal 1:m assignment without replacement (each treated unit gets m distinct
    controls, each control is used at most once): linear_sum_assignment on the
    m-duplicated treated rows;
  - objective: max_l |SMD_l|, denominator sqrt((s_t^2 + s_c^2(W)) / 2) with s_c^2 over
    the matched controls (eq. 11);
  - search: GA with tournament selection, BLX-alpha crossover, Gaussian mutation clipped
    to the box, (N + N) elitism, stop after max_generations or after wait_generations
    without improvement. The draft leaves the GA's constants and the gene scale open;
    ours are GA_DEFAULTS, with genes log10(w);
  - estimate: mean treated Y minus mean matched-control Y (no bias adjustment).

Checked equation by equation in tests/test_fedgm.py (eq. 2 against a literal evaluation,
eq. 8 against brute-force enumeration, eq. 10-12 against sample moments, the GA's
best-seen and W = I start). Where the draft is silent or inconsistent, our choices:
  - genes are log10(w) (the draft does not say on which scale BLX and the mutation act);
    mutation hits each gene with probability 1/p, N(0, 0.25) in log10 units;
  - the search is the population GA of the text, not Algorithm 1's single-candidate
    accept-if-better loop;
  - S_t singular (a covariate constant among the treated): pseudo-inverse square root,
    so that direction does not enter the distance (the draft assumes S_t is PD);
  - SMD with a zero denominator: 0 if the means are equal, inf otherwise;
  - the effect is the ATT (treated mean minus matched-control mean); the draft's
    results tables say "ATE";
  - the DP variant (Laplace noise on B, C and the moments) is not implemented.

Without noise the federated protocol is lossless: the coordinator reassembles
D(W) = A - 2B + C exactly and pools the matched-control moments from per-site sums, so
running it centrally gives the federated matches. `federated_objective` implements the
per-site computation; tests/test_fedgm.py checks it against the central one.

Sigma (SIGMAS):
  "diag"            diag of the treated variances (floored): per-covariate scaling, as
                    Matching::GenMatch does, but with the treated SD
  "treated_raw"     S_t, the draft's choice; pseudo-inverse when singular (directions
                    with no treated variation do not enter the distance; sigma_rank)
  "treated_shrunk"  D^{1/2} R_alpha D^{1/2}: floored treated variances D, the treated
                    correlation R shrunk toward I by the Ledoit-Wolf weight alpha
  "pooled_within"   ((n_t - 1) S_t + (n_c - 1) S_c) / (n - 2): needs the control sites'
                    sums of x and x x' (one round)
  "pooled_diag"     diag((s_t^2 + s_c^2) / 2), both variances before matching (s_c^2 over
                    all controls): per-covariate scaling, each weight belongs to one
                    covariate, as in R's GenMatch (which uses the full-sample SD). Needs
                    the control sites' n, sum x, sum x^2 once (pooled_sd_federated);
                    the same SDs as smd_den="pooled". Added 2026-11-21 (findings_fedgm G4).
Floor: a binary covariate's treated variance is p~(1 - p~), p~ = (sum x + 1)/(n_t + 2);
a continuous one is at least 1e-6 times its pooled variance.

Objective denominator (smd_den, added 2026-11-21, G4):
  "matched"  the draft's eq. 11: sqrt((s_t^2 + s_c^2(W)) / 2), s_c^2 over the matched
             controls, so it moves with W (the search can lower |SMD| by raising the
             matched controls' variance)
  "pooled"   fixed: sqrt((s_t^2 + s_c^2) / 2) before matching, s_c^2 over all controls
             (the denominator src.estimators.balance.smd reports)
  "treated"  fixed: the treated SD, floored as the "diag" normaliser (binary: p~(1 - p~),
             p~ = (sum x + 1) / (n_t + 2)); the usual ATT convention (cobalt). Needs no
             control data. Added 2026-11-24 (docs/fedgm_objective.md, Part III).

Estimands: "FedGM" (searched w) and "FedMaha" (w = 1: the same normaliser, no search).
"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.covariance import ledoit_wolf_shrinkage

from src.estimators.balance import match_diagnostics, max_abs_smd

ESTIMANDS = ("FedGM", "FedMaha")
OBJECTIVES = ("max_smd", "mean_smd", "wsmd", "w1_binned", "mmd_rff")
RFF_DIM = 256
BA_ESTIMANDS = ("FedGM-BA", "FedMaha-BA")  # bias-adjusted (needs bias_adjust)
SIGMAS = ("diag", "treated_raw", "treated_shrunk", "pooled_within", "pooled_diag")
SMD_DENS = ("matched", "pooled", "treated")
GA_DEFAULTS = {"pop_size": 100, "max_generations": 100, "wait_generations": 10,
               "tournament": 2, "blx_alpha": 0.5, "mutation_sd": 0.25,
               "log10_bounds": (-2.0, 2.0)}
_EIG_TOL = 1e-10


def _inv_sqrt(sigma):
    """Symmetric (pseudo-)inverse square root and the rank used."""
    vals, vecs = np.linalg.eigh((sigma + sigma.T) / 2)
    keep = vals > _EIG_TOL * max(vals.max(), _EIG_TOL)
    inv = np.zeros_like(vals)
    inv[keep] = 1 / np.sqrt(vals[keep])
    return (vecs * inv) @ vecs.T, int(keep.sum())


def _floored_treated_var(Xt, X):
    var = Xt.var(0, ddof=1)
    binary = np.all((X == 0) | (X == 1), axis=0)
    p = (Xt.sum(0) + 1) / (len(Xt) + 2)
    var = np.where(binary, p * (1 - p), var)
    return np.maximum(var, 1e-6 * X.var(0, ddof=1)), binary


def normaliser(Xt, Xc, sigma):
    """(Sigma^{-1/2}, info) for the arm `sigma` (see the module docstring)."""
    X = np.vstack([Xt, Xc])
    info = {}
    if sigma in ("diag", "treated_shrunk"):
        var, _ = _floored_treated_var(Xt, X)
        if sigma == "diag":
            cov = np.diag(var)
        else:
            Z = (Xt - Xt.mean(0)) / np.sqrt(var)
            R = np.atleast_2d(np.cov(Z, rowvar=False))   # 1 variable: 1 x 1
            np.fill_diagonal(R, 1.0)
            alpha = float(ledoit_wolf_shrinkage(Z, assume_centered=True))
            info["shrinkage"] = alpha
            sd = np.sqrt(var)
            cov = ((1 - alpha) * R + alpha * np.eye(len(var))) * np.outer(sd, sd)
    elif sigma == "treated_raw":
        cov = np.atleast_2d(np.cov(Xt, rowvar=False))
    elif sigma == "pooled_diag":
        var = pooled_sd(Xt, Xc) ** 2
        cov = np.diag(np.maximum(var, 1e-12 * max(var.max(), 1e-12)))
    elif sigma == "identity":            # covariates already scaled (docs/fedgm_heavytail.md)
        cov = np.eye(X.shape[1])
    elif sigma == "pooled_within":
        nt, nc = len(Xt), len(Xc)
        cov = np.atleast_2d((nt - 1) * np.cov(Xt, rowvar=False)
                            + (nc - 1) * np.cov(Xc, rowvar=False)) / (nt + nc - 2)
    else:
        raise ValueError(f"sigma must be one of {SIGMAS}")
    S, rank = _inv_sqrt(cov)
    info["sigma_rank"] = rank
    return S, info


def distances(Tt, Tc, w):
    """Squared generalized Mahalanobis distances between whitened treated rows Tt and
    whitened control rows Tc (draft eq. 7: A - 2B + C)."""
    return (Tt ** 2 * w).sum(1)[:, None] - 2 * (Tt * w) @ Tc.T + (Tc ** 2 * w).sum(1)[None]


def _m_nearest(D, m):
    """Each row's m smallest columns, the same as np.argsort(D, kind="stable")[:, :m]
    (ties broken by column index), via a partial sort."""
    if m >= D.shape[1]:
        return np.argsort(D, axis=1, kind="stable")[:, :m]
    kth = np.partition(D, m - 1, axis=1)[:, m - 1]
    out = np.empty((D.shape[0], m), dtype=int)
    for i, (row, v) in enumerate(zip(D, kth)):
        less = np.flatnonzero(row < v)
        cand = np.concatenate([less, np.flatnonzero(row == v)[:m - len(less)]])
        out[i] = cand[np.lexsort((cand, row[cand]))]
    return out


def assign(D, m, reuse=1):
    """Optimal 1:m matching: (n_t, m) control indices.

    reuse=1: without replacement (the draft); reuse=c > 1: each control used at most c
    times (optimal assignment on c copies of each control); reuse=None: with replacement,
    each treated unit takes its m nearest controls (what each site can do locally,
    docs/fedgm_protocol_options.md O1)."""
    nt, nc = D.shape
    if reuse is None:
        return _m_nearest(D, m)
    if m * nt > reuse * nc:
        raise ValueError(f"1:{m} matching with reuse {reuse} needs {m * nt} control slots, "
                         f"have {reuse * nc}")
    rows, cols = linear_sum_assignment(np.tile(np.repeat(D, m, axis=0), (1, reuse)))
    out = np.empty(m * nt, dtype=int)
    out[rows] = cols % nc
    return out.reshape(nt, m)


def pooled_sd(Xt, Xc):
    """sqrt((s_t^2 + s_c^2) / 2) per covariate, both before matching (ddof = 1)."""
    return np.sqrt((Xt.var(0, ddof=1) + Xc.var(0, ddof=1)) / 2)


def pooled_sd_federated(Xt, Xc_sites):
    """pooled_sd from one round: each control site sends (n_k, sum x, sum x^2) over all
    its controls (securely aggregated in practice: only the totals are needed)."""
    n = sum(len(Xk) for Xk in Xc_sites)
    s = sum(Xk.sum(0) for Xk in Xc_sites)
    q = sum((Xk ** 2).sum(0) for Xk in Xc_sites)
    var_c = np.maximum(q / (n - 1) - n / (n - 1) * (s / n) ** 2, 0.0)
    return np.sqrt((Xt.var(0, ddof=1) + var_c) / 2)


def fixed_max_smd(Xt, Xc_matched, den):
    """max_l |SMD_l| with a fixed denominator `den` (smd_den="pooled")."""
    return _max_ratio(Xt.mean(0) - Xc_matched.mean(0), den)


def bret_max_smd(Xt, Xc_matched):
    """max_l |SMD_l| with the draft's denominator (eq. 11)."""
    diff = Xt.mean(0) - Xc_matched.mean(0)
    den = np.sqrt((Xt.var(0, ddof=1) + Xc_matched.var(0, ddof=1)) / 2)
    return _max_ratio(diff, den)


def _max_ratio(diff, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-12, np.abs(diff) / den,
                     np.where(np.abs(diff) < 1e-12, 0.0, np.inf))
    return float(s.max())


def federated_objective(Xt, Xc_sites, S, w, m, den=None):
    """The draft's protocol, site by site: the trial site broadcasts the whitened
    treated rows and A; site k returns B_k, C_k; the coordinator assigns; site k returns
    the matched controls' (n_k, sum x, sum x^2); the coordinator pools (eq. 10-12).
    den: a fixed denominator (smd_den="pooled": pooled_sd_federated, computed once);
    None = the draft's matched-control denominator.
    Returns (matched indices into the stacked controls, objective)."""
    Tt = Xt @ S
    A = (Tt ** 2 * w).sum(1)
    B = [(Tt * w) @ (Xk @ S).T for Xk in Xc_sites]
    C = [((Xk @ S) ** 2 * w).sum(1) for Xk in Xc_sites]
    D = A[:, None] - 2 * np.hstack(B) + np.concatenate(C)[None]
    idx = assign(D, m)
    offsets = np.cumsum([0] + [len(Xk) for Xk in Xc_sites])
    n_s = s_s = q_s = 0
    for k, Xk in enumerate(Xc_sites):
        local = idx.ravel()[(idx.ravel() >= offsets[k]) & (idx.ravel() < offsets[k + 1])]
        Mk = Xk[local - offsets[k]]
        n_s, s_s, q_s = n_s + len(Mk), s_s + Mk.sum(0), q_s + (Mk ** 2).sum(0)
    mean_c = s_s / n_s
    var_c = np.maximum(q_s / (n_s - 1) - n_s / (n_s - 1) * mean_c ** 2, 0.0)
    if den is None:
        den = np.sqrt((Xt.var(0, ddof=1) + var_c) / 2)
    return idx, _max_ratio(Xt.mean(0) - mean_c, den)


def _objective(objective, Xt, Xc, den, smd_den, weights, seed):
    """score(matched control row indices, with repeats) for estimate_multi's objective."""
    if objective == "max_smd":
        if smd_den == "matched":
            return lambda r: bret_max_smd(Xt, Xc[r])
        return lambda r: fixed_max_smd(Xt, Xc[r], den)
    mt = Xt.mean(0)
    if objective == "mean_smd":
        sd = np.where(den > 1e-12, den, np.inf)
        return lambda r: float(np.mean(np.abs(mt - Xc[r].mean(0)) / sd))
    if objective == "wsmd":
        if weights is None or len(weights) != Xt.shape[1]:
            raise ValueError("objective='wsmd' needs objective_weights, one per matching variable")
        b = np.abs(np.asarray(weights, float))
        return lambda r: float(np.sum(b * np.abs(mt - Xc[r].mean(0))))
    if objective == "w1_binned":
        cols, Ft, Ic, widths = [], [], [], []
        for j in range(Xt.shape[1]):
            e = np.unique(np.quantile(Xt[:, j], np.linspace(0, 1, 11)))
            if len(e) < 2:
                continue                     # constant among the treated: no measurable gap
            cols.append(np.full(len(e) - 1, j))
            Ft.append((Xt[:, j][:, None] <= e[:-1]).mean(0))
            Ic.append(Xc[:, j][:, None] <= e[:-1])
            widths.append(np.diff(e))
        if not cols:
            return lambda r: 0.0
        cols, Ft = np.concatenate(cols), np.concatenate(Ft)
        Ic, widths = np.hstack(Ic).astype(float), np.concatenate(widths)
        scale = np.where(den[cols] > 1e-12, den[cols], np.inf)
        p = Xt.shape[1]

        def w1(r):
            g = np.abs(Ft - Ic[r].mean(0)) * widths / scale
            return float(np.bincount(cols, weights=g, minlength=p).max())
        return w1
    # mmd_rff
    rng = np.random.default_rng([0 if seed is None else int(seed) % 2**32, 20261202])
    s = np.where(den > 1e-12, den, 1.0)
    Zt, Zc = Xt / s, Xc / s
    sub = Zt[rng.choice(len(Zt), size=min(len(Zt), 500), replace=False)]
    dist = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
    h = float(np.median(dist[np.triu_indices(len(sub), 1)])) if len(sub) > 1 else 1.0
    h = h if h > 0 else 1.0
    Om = rng.normal(0.0, 1.0 / h, size=(Zt.shape[1], RFF_DIM))
    b0 = rng.uniform(0, 2 * np.pi, RFF_DIM)
    phi_t = (np.sqrt(2.0 / RFF_DIM) * np.cos(Zt @ Om + b0)).mean(0)
    phi_c = np.sqrt(2.0 / RFF_DIM) * np.cos(Zc @ Om + b0)
    return lambda r: float(np.sum((phi_t - phi_c[r].mean(0)) ** 2))


def _search(fitness, p, rng, pop_size, max_generations, wait_generations, tournament,
            blx_alpha, mutation_sd, log10_bounds, init=None, init_sd=0.5, history=None, tol=1e-12):
    """The draft's GA over log10(w). Returns (best genes, best fitness, generations,
    evaluations).

    init: optional start genes (log10 w; docs/fedgm_fewer_rounds.md, arm A). Member 0
    stays W = I, member 1 is init (clipped to the box), the rest init + N(0, init_sd²)
    per gene, clipped. Without init the stream is the cold start's, unchanged.
    history: optional list; receives (best genes, best fitness) after the initial population
    and after each generation.
    tol: an improvement of the best objective counts only if it is larger than this
    (tolerance_stop's rule, applied while searching)."""
    lo, hi = log10_bounds
    pop = rng.uniform(lo, hi, (pop_size, p))
    if init is not None:
        g0 = np.clip(np.asarray(init, float), lo, hi)
        pop[1:] = np.clip(g0 + rng.normal(0.0, init_sd, (pop_size - 1, p)), lo, hi)
        pop[1] = g0
    pop[0] = 0.0  # W = I
    fit = np.array([fitness(g) for g in pop])
    n_evals, best, stall, gen = pop_size, fit.min(), 0, 0
    if history is not None:
        history.append((pop[np.argmin(fit)].copy(), float(best)))
    rate = 1.0 / p

    def pick():
        cand = rng.integers(pop_size, size=tournament)
        return pop[cand[np.argmin(fit[cand])]]

    for gen in range(1, max_generations + 1):
        kids = np.empty_like(pop)
        for k in range(pop_size):
            a, b = pick(), pick()
            low, high = np.minimum(a, b), np.maximum(a, b)
            child = rng.uniform(low - blx_alpha * (high - low), high + blx_alpha * (high - low))
            mut = rng.random(p) < rate
            child[mut] += rng.normal(0.0, mutation_sd, mut.sum())
            kids[k] = np.clip(child, lo, hi)
        kfit = np.array([fitness(g) for g in kids])
        n_evals += pop_size
        allp, allf = np.vstack([pop, kids]), np.concatenate([fit, kfit])
        order = np.argsort(allf, kind="stable")[:pop_size]
        pop, fit = allp[order], allf[order]
        if history is not None:
            history.append((pop[0].copy(), float(fit[0])))
        if fit[0] < best - tol:
            best, stall = fit[0], 0
        else:
            stall += 1
            if stall >= wait_generations:
                break
    return pop[0], float(fit[0]), gen, n_evals


def tolerance_stop(values, delta, wait):
    """Generation at which a search with best objectives `values` (one per generation, 0 =
    initial population) stops: after `wait` generations without a drop of more than `delta`
    below the last counted value; the last generation if that never happens."""
    ref, stall = values[0], 0
    for g in range(1, len(values)):
        if values[g] < ref - delta:
            ref, stall = values[g], 0
        else:
            stall += 1
            if stall >= wait:
                return g
    return len(values) - 1


def stability_stop(matches, share, wait):
    """First generation whose matched sets (rows = treated, sorted) differ from those `wait`
    generations earlier for less than `share` of the treated; the last one if none."""
    for g in range(wait, len(matches)):
        if np.mean(np.any(matches[g] != matches[g - wait], axis=1)) < share:
            return g
    return len(matches) - 1


def estimate(df, estimand="FedGM", **cfg):
    return estimate_multi(df, [estimand], **cfg)[estimand]


def estimate_multi(df, estimands=ESTIMANDS, sigma="treated_raw", m=1, seed=None,
                   ga_params=None, target="ATT", reuse=1, match_on=None,
                   smd_den="matched", bias_adjust=None, objective="max_smd",
                   objective_weights=None, fixed_weights=None, ga_init=None,
                   candidates=None, site_search=None, site_min_controls=20,
                   stop_rules=None):
    """{estimand: result} for the ATT; one search serves "FedGM", "FedMaha" needs none.

    The default sigma is the draft's (S_t); docs/fedgm_ablation.md runs all four arms.

    df: X1..Xd, W, Y (H is ignored: the protocol's result does not depend on how the
    controls are split over sites). reuse: see assign (1 = the draft; matched controls
    enter the moments, the estimate and unit_weights with their multiplicity). Extras: fedgm_w
    ({covariate: w}), sigma, m, sigma_rank, shrinkage, generations, n_evals,
    unit_weights.
    match_on: optional DataFrame (rows aligned with df) of the variables to match on,
    e.g. selected covariates plus a prognostic score (fedgm_select); the distance, the
    normaliser and the objective use them, while max_smd stays over all X columns.
    smd_den: the objective's denominator, "matched" (draft eq. 11), "pooled" (fixed,
    before matching) or "treated" (fixed, the floored treated SD). Extras also: smd_den, objective (the searched value), and
    max_smd_bret (eq. 11 at the result, whichever was searched).
    bias_adjust: optional prognostic score m̂0 for every row (aligned with df). Then the
    estimands "FedGM-BA" / "FedMaha-BA" reuse the FedGM / FedMaha matches and correct each
    treated unit's comparison by the same model, as FedDSM (added 2026-11-21):
    τ̂ = mean_t(Y − m̂0) − mean over matched controls, with multiplicity, of (Y − m̂0).
    Federated: one more aggregate after the search, Σ_j K_j (Y_j − m̂0(x_j)) over each
    site's matched controls (K_j = times used).
    objective (docs/fedgm_objective_swap.md, added 2026-12-02; all over the matching
    variables, matched controls with multiplicity; s = the smd_den denominator):
      "max_smd"    max_j |Δmean_j| / s_j (default; smd_den="matched" keeps the draft's eq. 11)
      "mean_smd"   mean_j |Δmean_j| / s_j
      "wsmd"       Σ_j |b_j| |Δmean_j|, b = objective_weights (outcome slopes per unit of x)
      "w1_binned"  max_j W1_j / s_j, W1_j = Σ_k |F_t(e_k) − F_m(e_k)| (e_{k+1} − e_k) on the
                   treated deciles e of column j (min and max included)
      "mmd_rff"    squared Gaussian-kernel MMD via RFF_DIM random Fourier features of x / s,
                   bandwidth = median pairwise distance among the treated (≤ 500 sampled);
                   its own generator, seeded from `seed`, so the GA stream is unchanged
    fixed_weights: {estimand name: weight vector} for extra no-search estimands (e.g.
      "FedLW", weights from an outcome model); "<name>-BA" is then also available.
    Fewer search rounds (docs/fedgm_fewer_rounds.md, added 2026-12-03):
    ga_init: weight vector (one per matching variable) to warm-start the "FedGM" search
      (_search's init, log10 clipped to the box).
    candidates: {estimand name: list of weight vectors}: the candidate with the smallest
      global objective (first if tied), one round of len(list) evaluations; extra
      cand_index.
    site_search: an estimand name (e.g. "FedSite"): each control site (df["H"]) with at
      least max(m, site_min_controls) controls runs the cold-start GA on all treated vs
      its own controls (same normaliser and denominator, generator seeded from
      (seed, site)); the proposals are evaluated globally and the best is kept (none ->
      W = I). Extras site_proposals, site_chosen, site_local_evals; generations = the
      longest local search (not federated rounds).
    stop_rules (docs/fedgm_stopping.md, added 2026-12-04): {estimand name: rule}, the weights
      the "FedGM" search had when the rule would have stopped it (needs "FedGM" requested).
      Rules: ("tol", kappa, wait), tolerance kappa * sqrt(1/n_t + 1/(m n_t)),
      ("match", share, wait), or ("gen", G, None): the best weights after generation G (a capped
      search, as max_generations=G; added 2026-12-06)."""
    t0 = time.perf_counter()
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if target != "ATT":
        raise ValueError("Fed-GenMatch is a single-arm (ATT) design")
    x_cols = [c for c in df if c[0] == "X" and c[1:].isdigit()]
    cols = x_cols if match_on is None else list(match_on.columns)
    X = (df[x_cols] if match_on is None else match_on).to_numpy(float)
    W = df["W"].to_numpy()
    Y = df["Y"].to_numpy(float)
    Xt, Xc, Yt, Yc = X[W == 1], X[W == 0], Y[W == 1], Y[W == 0]
    if smd_den not in SMD_DENS:
        raise ValueError(f"smd_den must be one of {SMD_DENS}")
    S, info = normaliser(Xt, Xc, sigma)
    den = (np.sqrt(_floored_treated_var(Xt, np.vstack([Xt, Xc]))[0]) if smd_den == "treated"
           else pooled_sd(Xt, Xc))
    Tt, Tc = Xt @ S, Xc @ S
    p = len(cols)

    score = _objective(objective, Xt, Xc, den, smd_den, objective_weights, seed)

    def run(w):
        idx = assign(distances(Tt, Tc, w), m, reuse)
        return idx, score(idx.ravel())

    fixed = {k: np.asarray(v, float) for k, v in (fixed_weights or {}).items()}
    extra_names = (set(fixed) | set(candidates or {}) | set(stop_rules or {})
                   | ({site_search} if site_search else set()))
    unknown = (set(estimands) - set(ESTIMANDS) - set(BA_ESTIMANDS) - extra_names
               - {f"{k}-BA" for k in extra_names})
    if unknown:
        raise NotImplementedError(f"estimands {sorted(unknown)} are not implemented")
    if any(e in BA_ESTIMANDS for e in estimands):
        if bias_adjust is None:
            raise ValueError("FedGM-BA / FedMaha-BA need bias_adjust (a prognostic score)")
        mu = np.asarray(bias_adjust, float)
        mut, muc = mu[W == 1], mu[W == 0]
    base = {e: e.removesuffix("-BA") for e in estimands}
    fits, fit_extras = {}, {}
    params = dict(GA_DEFAULTS, **(ga_params or {}))
    if "tol_kappa" in params:            # noise-scaled tolerance (docs/fedgm_stopping.md)
        params["tol"] = params.pop("tol_kappa") * np.sqrt((1 + 1 / m) / len(Xt))
    if "FedMaha" in base.values():
        fits["FedMaha"] = (np.ones(p), 0, 1)
    for k, wk in fixed.items():
        if k in base.values():
            fits[k] = (wk, 0, 1)
    if "FedGM" in base.values():
        init = (None if ga_init is None else
                np.log10(np.maximum(np.asarray(ga_init, float), 1e-300)))
        genes, _, gens, n_evals = _search(lambda g: run(10.0 ** g)[1], p,
                                          np.random.default_rng(seed), init=init,
                                          history=(hist := [] if stop_rules else None), **params)
        fits["FedGM"] = (10.0 ** genes, gens, n_evals)
        if stop_rules:
            values, sets = [v for _, v in hist], None
            for k, (kind, a, wait) in stop_rules.items():
                if kind == "tol":
                    g = tolerance_stop(values, a * np.sqrt((1 + 1 / m) / len(Xt)), wait)
                elif kind == "match":
                    if sets is None:
                        sets = []
                        for i, (h, _) in enumerate(hist):
                            same = i and np.array_equal(h, hist[i - 1][0])
                            sets.append(sets[-1] if same else np.sort(run(10.0 ** h)[0], axis=1))
                    g = stability_stop(sets, a, wait)
                elif kind == "gen":           # a fixed cap: the best after generation a (G14 read off)
                    g = min(int(a), len(hist) - 1)
                else:
                    raise ValueError("stop rules are ('tol', kappa, wait), ('match', share, wait) "
                                     "or ('gen', G, None)")
                fits[k] = (10.0 ** hist[g][0], g, params["pop_size"] * (g + 1))
        fit_extras["FedGM"] = {"ga_init": ga_init is not None}
    for k, cands in (candidates or {}).items():
        if k in base.values():
            cands = [np.asarray(c, float) for c in cands]
            j = int(np.argmin([run(c)[1] for c in cands]))
            fits[k] = (cands[j], 0, len(cands))
            fit_extras[k] = {"cand_index": j}
    if site_search and site_search in base.values():
        Hc = df["H"].to_numpy()[W == 0]
        props, sites, local_evals, local_gens = [], [], 0, 0
        for h in np.unique(Hc):
            mask = Hc == h
            if mask.sum() < max(m, site_min_controls):
                continue
            Tc_h = Tc[mask]
            score_h = _objective(objective, Xt, Xc[mask], den, smd_den, objective_weights, seed)

            def run_h(g, Tc_h=Tc_h, score_h=score_h):
                return score_h(assign(distances(Tt, Tc_h, 10.0 ** g), m, reuse).ravel())
            genes, _, g_h, ne = _search(run_h, p, np.random.default_rng(
                [0 if seed is None else int(seed) % 2**32, int(h)]), **params)
            props.append(10.0 ** genes)
            sites.append(int(h))
            local_evals += ne
            local_gens = max(local_gens, g_h)
        if not props:
            props, sites = [np.ones(p)], [-1]
        j = int(np.argmin([run(w)[1] for w in props]))
        fits[site_search] = (props[j], local_gens, len(props))
        fit_extras[site_search] = {"site_proposals": len(props) if sites[0] >= 0 else 0,
                                   "site_chosen": sites[j], "site_local_evals": local_evals}
    shared = time.perf_counter() - t0

    out, matches = {}, {}
    for est in estimands:
        w, gens, n_evals = fits[base[est]]
        if base[est] not in matches:
            matches[base[est]] = run(w)
        idx, obj = matches[base[est]]
        tau = float(Yt.mean() - Yc[idx.ravel()].mean())
        if est in BA_ESTIMANDS:
            tau -= float(mut.mean() - muc[idx.ravel()].mean())
        uw = np.zeros(len(df))
        ctrl_pos = np.flatnonzero(W == 0)
        uw[W == 1] = 1.0
        np.add.at(uw, ctrl_pos[idx.ravel()], 1.0)
        out[est] = {
            "tau": tau, "bias_adjusted": est in BA_ESTIMANDS,
            "se": float("nan"), "se_method": "none",
            "max_smd": max_abs_smd(df[x_cols], W, uw),
            "runtime": shared,
            "objective": obj, "objective_name": objective, "smd_den": smd_den,
            "max_smd_bret": bret_max_smd(Xt, Xc[idx.ravel()]),
            "fedgm_w": dict(zip(cols, map(float, w))),
            "sigma": sigma, "m": m, "reuse": reuse, "n_distinct_controls": int(len(np.unique(idx))),
            "generations": gens, "n_evals": n_evals, **fit_extras.get(base[est], {}),
            "unit_weights": pd.Series(uw, index=df.index, name="w_match"), **info,
            **match_diagnostics(df[x_cols], W, uw),
        }
    return out
