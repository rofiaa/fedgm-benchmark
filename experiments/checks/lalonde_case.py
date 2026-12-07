"""LaLonde case study: balance, stability, federated fidelity, placebo (design fixed 2026-12-06 before the
run: docs/lalonde_case.md).

    python -m experiments.checks.lalonde_case DW_DIR --part main      [--cpus N] [--limit N] [--layouts a,b]
    python -m experiments.checks.lalonde_case DW_DIR --part fidelity
    python -m experiments.checks.lalonde_case DW_DIR --part gm        [--cpus N]   # Narval
    python -m experiments.checks.lalonde_case DW_DIR --part report
  DW_DIR: genmatch-lalonde's data/dw (nsw_dw.rda, psid_controls.rda, cps_controls.rda).
  -> results/checks/lalonde_case/{main,fidelity,fidelity_lasso,gm}.csv
"""

import argparse
import multiprocessing as mp
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2

OUT = "results/checks/lalonde_case"
LAYOUTS = ("psid_rand", "psid_earn", "cps_rand", "cps_earn", "both")
SEEDS, PLACEBO_SEEDS, GM_SEEDS = range(20), range(5), range(5)
FED = ["FedGM", "FedLW", "FedMaha", "FedSite"]
MIN_SITE = 50
BA = "binned_t"
EARN = ("re74", "re75")
_RAW = {}


# ---------------------------------------------------------------- data

def _init(raw):
    warnings.filterwarnings("ignore")
    _RAW.update(raw)


def frame(layout, outcome="re78"):
    """Treated at site 0; controls at sites 1.. per layout. Covariates X1.. (earnings in $1,000), Y in $.
    attrs: names (covariate names in X order), zero (re74 = 0 / re75 = 0 indicators present)."""
    from experiments.checks.lalonde_ps import COVS
    nsw = _RAW["nsw_dw"]
    pool = layout.split("_")[0]
    parts = {"psid": ["psid_controls"], "cps": ["cps_controls"], "both": ["psid_controls", "cps_controls"]}[pool]
    d = pd.concat([nsw[nsw.treat == 1]] + [_RAW[p] for p in parts], ignore_index=True)
    src = np.concatenate([np.zeros((nsw.treat == 1).sum(), int)]
                         + [np.full(len(_RAW[p]), i + 1) for i, p in enumerate(parts)])
    names = COVS if outcome == "re78" else [c for c in COVS if c != "re75"]
    X = d[names].astype(float).copy()
    for c in EARN:
        if c in X:
            X[c] /= 1000.0
    df = pd.DataFrame(X.to_numpy(), columns=[f"X{i}" for i in range(1, len(names) + 1)])
    W = (src == 0).astype(int)
    c = W == 0
    H = np.zeros(len(d), int)
    if layout == "both":
        H = src
    elif layout.endswith("_rand"):
        rng = np.random.default_rng([20261206, ("psid", "cps").index(pool)])
        lab = np.empty(c.sum(), int)
        for k, part in enumerate(np.array_split(rng.permutation(c.sum()), 5)):
            lab[part] = k + 1
        H[c] = lab
    else:
        prior = (d.re74 + d.re75)[c].rank(method="first", pct=True).to_numpy()
        H[c] = 1 + np.minimum((prior * 5).astype(int), 4)
    df["H"], df["W"], df["Y"] = H, W, d[outcome].astype(float).to_numpy()
    df.attrs.update(names=names, layout=layout, outcome=outcome,
                    zero={f"u{c[2:]}": (d[c].to_numpy() == 0).astype(float) for c in EARN if c in names})
    return df


# ---------------------------------------------------------------- balance

def _wcdf_gap(x1, w1, x0, w0):
    """Wasserstein-1 between two weighted samples: integral of |F1 - F0|."""
    grid = np.union1d(x1, x0)
    F = []
    for x, w in ((x1, w1), (x0, w0)):
        o = np.argsort(x)
        c = np.concatenate([[0], np.cumsum(w[o])]) / w.sum()
        F.append(c[np.searchsorted(x[o], grid, side="right")])
    return float(np.sum(np.abs(F[0] - F[1])[:-1] * np.diff(grid)))


def balance(df, w, selected=None):
    """Balance measures of docs/lalonde_case.md; w: per-row weights (treated 1, controls their weight)."""
    from src.estimators.balance import balance_table
    names = df.attrs["names"]
    xc = [f"X{i}" for i in range(1, len(names) + 1)]
    B = df[xc].copy()
    B.columns = names
    for k, v in df.attrs["zero"].items():
        B[k] = v
    W = df.W.to_numpy()
    w = np.asarray(w, float)
    bt = balance_table(B, W, w)
    cont = [c for c in ("age", "education", "re74", "re75") if c in names]
    smd = bt.smd_pooled.abs()
    t, c = W == 1, W == 0
    out = dict(max_smd=float(smd.max()), max_ks=float(bt.ks[cont].max()),
               max_logvr=float(np.abs(np.log(bt.var_ratio[cont].astype(float))).max()),
               n_eff_c=float(w[c].sum() ** 2 / (w[c] ** 2).sum()))
    if selected is not None:
        sel = [names[int(s[1:]) - 1] for s in selected]
        drop = [n for n in names if n not in sel]
        out["max_smd_selected"] = float(smd[sel].max()) if sel else np.nan
        out["max_smd_dropped"] = float(smd[drop].max()) if drop else np.nan
    for e in EARN:
        if e in names:
            x = B[e].to_numpy()
            sd = np.sqrt((x[t].var(ddof=1) + x[c].var(ddof=1)) / 2)
            out[f"w1_{e}"] = _wcdf_gap(x[t], w[t], x[c], w[c]) / sd
            z = B[f"u{e[2:]}"].to_numpy()
            out[f"dzero_{e}"] = float(z[t].mean() - np.average(z[c], weights=w[c]))
    out.update({f"smd_{k}": float(v) for k, v in bt.smd_pooled.items()})
    return out


# ---------------------------------------------------------------- meta-analysis

def gls_pool(tau, Sigma):
    """Pooled estimate with covariance Sigma (shared treated part): GLS weights, its variance, generalized Q."""
    P = np.linalg.inv(Sigma)
    one = np.ones(len(tau))
    v = 1.0 / (one @ P @ one)
    est = v * (one @ P @ tau)
    r = tau - est
    Q = float(r @ P @ r)
    return float(est), float(np.sqrt(v)), Q, float(chi2.sf(Q, len(tau) - 1)) if len(tau) > 1 else np.nan


def _pooled_row(name, taus, Sigma, n_sites, naive_var):
    ok = len(taus)
    row = dict(method=name, n_sites=n_sites, n_defined=ok, site_taus=list(map(float, taus)))
    if ok == 0:
        return dict(row, tau=np.nan, se=np.nan, undefined_reason="no site defined")
    est, se, Q, p = gls_pool(np.asarray(taus), Sigma)
    iw = 1.0 / np.asarray(naive_var)
    return dict(row, tau=est, se=se, se_kind="GLS, shared treated part", Q=Q, Q_p=p,
                tau_iv_naive=float(np.sum(iw * taus) / iw.sum()), se_iv_naive=float(np.sqrt(1 / iw.sum())))


def meta_lw(df, seed, sel):
    """FedLW (+ binned_t correction) at each control site against the shared treated; pooled."""
    from experiments.configs.prog_e2e_common import FIX
    from src.estimators import fedgm_select
    t = df.W.to_numpy() == 1
    sites = sorted(df.H[~t].unique())
    taus, vt, vc = [], [], []
    for k in sites:
        sub = df[t | (df.H == k).to_numpy()].reset_index(drop=True)
        if (sub.W == 0).sum() < MIN_SITE:
            continue
        try:
            r = fedgm_select.estimate_multi(sub, ["FedLW"], **sel, **FIX, ba_models=(BA,), lasso_weights=True,
                                            se=True, seed=seed)[f"FedLW-BA@{BA}"]
        except Exception:                                   # noqa: BLE001 (a failed local fit: site undefined)
            continue
        if not np.isfinite(r["tau"]):
            continue
        taus.append(r["tau"]), vt.append(r["var_cond_t"]), vc.append(r["var_cond_c"])
    Vt = float(np.mean(vt)) if vt else 0.0
    Sigma = Vt + np.diag(vc) if taus else None
    return _pooled_row("MetaLW", taus, Sigma, len(sites), np.add(Vt, vc))


def meta_aipw(df):
    """ATT-AIPW at each control site (logistic PS treated vs site, linear outcome model on the site's controls),
    nuisances fixed; the treated parts' covariance across sites from the treated rows' terms."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    xc = [c for c in df if c[0] == "X" and c[1:].isdigit()]
    t = df.W.to_numpy() == 1
    sites = sorted(df.H[~t].unique())
    taus, A, vc = [], [], []
    for k in sites:
        sub = df[t | (df.H == k).to_numpy()]
        if (sub.W == 0).sum() < MIN_SITE:
            continue
        X, W, Y = sub[xc].to_numpy(float), sub.W.to_numpy(), sub.Y.to_numpy(float)
        sd = X.std(0)
        Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
        try:
            e = LogisticRegression(penalty=None, max_iter=10000).fit(Z, W).predict_proba(Z)[:, 1]
        except Exception:                                   # noqa: BLE001
            continue
        mu0 = LinearRegression().fit(Z[W == 0], Y[W == 0]).predict(Z)
        a, b = (Y - mu0)[W == 1], (Y - mu0)[W == 0]
        om = (e / (1 - e))[W == 0]
        bbar = np.sum(om * b) / om.sum()
        taus.append(a.mean() - bbar)
        A.append(a - a.mean())
        vc.append(float(np.sum(om ** 2 * (b - bbar) ** 2) / om.sum() ** 2))
    if not taus:
        return _pooled_row("MetaAIPW", [], None, len(sites), [])
    A = np.array(A)
    Ct = A @ A.T / A.shape[1] ** 2
    return _pooled_row("MetaAIPW", taus, Ct + np.diag(vc), len(sites), np.diag(Ct) + vc)


# ---------------------------------------------------------------- main part

def _ci(row):
    from experiments.checks.lalonde_ps import BENCHMARK, BENCHMARK_SE
    se = row.get("se", np.nan)
    if se is None or not np.isfinite(se):
        return row
    row.update(ci_lo=row["tau"] - 1.96 * se, ci_hi=row["tau"] + 1.96 * se)
    if row.get("outcome") == "re78":
        row["z_bench"] = (row["tau"] - BENCHMARK) / np.sqrt(se ** 2 + BENCHMARK_SE ** 2)
    return row


def one_main(job):
    from experiments.configs.heavytail_common import reg_multi
    from experiments.configs.prog_e2e_common import FIX
    from src.estimators import fedgm_select, pooled_ps
    layout, outcome, seed = job
    df = frame(layout, outcome)
    base = dict(layout=layout, outcome=outcome, seed=seed)
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all", target="ATT")
    rows = []

    def add(method, r, ba, bal=None):
        se = r.get("se_cond", r.get("se", np.nan)) if ba else r.get("se", np.nan)
        row = dict(base, method=method, ba=ba, tau=r["tau"], se=se,
                   se_kind="cond" if ba and "se_cond" in r else r.get("se_method", ""),
                   se_pop=r.get("se_pop", np.nan), n_selected=r.get("n_selected"),
                   selected=" ".join(r.get("selected", []) or []), generations=r.get("generations"),
                   runtime=r.get("runtime"), **(bal or {}))
        rows.append(_ci(row))

    out = fedgm_select.estimate_multi(df, FED, **sel, **FIX, ba_models=(BA,), se=True, lasso_weights=True,
                                      site_search=True, seed=seed)
    out_all = fedgm_select.estimate_multi(df, ["FedGM"], **dict(sel, select="none"), **FIX, ba_models=(BA,),
                                          se=True, seed=seed)
    for name, o, key in [(e, out, e) for e in FED] + [("FedGM-all", out_all, "FedGM")]:
        if key not in o:
            continue
        bal = balance(df, o[key]["unit_weights"].to_numpy(), o[key].get("selected"))
        add(name, o[key], False, bal)
        add(name, o[f"{key}-BA@{BA}"], True, bal)
    add("Reg", reg_multi(df, ["Reg"], seed=seed)["Reg"], True)
    rows.append(_ci(dict(base, **meta_lw(df, seed, sel), ba=True)))
    if seed == 0:
        ps = pooled_ps.estimate_multi(df, ["ATT-IPW-Hajek_pooled", "ATT-AIPW"])
        e = ps["ATT-IPW-Hajek_pooled"]["e_hat"].to_numpy()
        w = np.where(df.W == 1, 1.0, e / (1 - e))
        add("IPW", ps["ATT-IPW-Hajek_pooled"], False, balance(df, w))
        add("AIPW", ps["ATT-AIPW"], False)
        rows.append(_ci(dict(base, **meta_aipw(df), ba=True)))
    return rows


def one_gm(job):
    from src.estimators import genmatch
    layout, outcome, seed = job
    df = frame(layout, outcome)
    out = genmatch.estimate_multi(df, ["GM", "GM-BA", "Maha"], covariates="X+ps", seed=seed, target="ATT")
    rows = []
    for k, r in out.items():
        bal = balance(df, r["unit_weights"].to_numpy())
        rows.append(_ci(dict(layout=layout, pool=layout.split("_")[0], outcome=outcome, seed=seed, method=k,
                             ba=k.endswith("-BA"), tau=r["tau"], se=r["se"], se_kind="AI (Match)",
                             gm_min_pvalue=r.get("gm_min_pvalue"), runtime=r["runtime"], **bal)))
    return rows


# ---------------------------------------------------------------- fidelity

def _sums(Z, y):
    return [len(y), Z.sum(0), y.sum(), Z.T @ Z, Z.T @ y, y @ y]


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _cd(G, g, alpha, b, tol=1e-12, max_iter=100000):
    """Coordinate descent on 1/2 b'Gb - g'b + alpha |b|_1; stops when no coefficient moves by more than
    tol relative to the largest one."""
    for _ in range(max_iter):
        mx = 0.0
        for j in range(len(g)):
            if G[j, j] <= 0:
                continue
            r = g[j] - G[j] @ b + G[j, j] * b[j]
            new = np.sign(r) * max(abs(r) - alpha, 0.0) / G[j, j]
            mx, b[j] = max(mx, abs(new - b[j])), new
        if mx <= tol * max(1.0, np.max(np.abs(b))):
            break
    return b


def lasso_from_sums(X, y, H, fold, rule="1se", n_alphas=50, eps=1e-3):
    """lasso_select("linear") from per-site, per-fold sums only (n, sum x, sum y, X'X, X'y, y'y): global
    standardization, LassoCV's alpha grid, per-fold centred Gram paths, held-out MSE, the CV rule, final fit.
    Returns (chosen column indices, slopes per unit of X)."""
    p, folds = X.shape[1], int(fold.max()) + 1
    F = [None] * folds
    for h in np.unique(H):                         # what each site sends, per fold
        for f in range(folds):
            r = (H == h) & (fold == f)
            s = _sums(X[r], y[r])
            F[f] = s if F[f] is None else _add(F[f], s)
    tot = F[0]
    for f in range(1, folds):
        tot = _add(tot, F[f])
    n, sx = tot[0], tot[1]
    mu = sx / n
    sd = np.sqrt(np.maximum(np.diag(tot[3]) / n - mu ** 2, 0.0))
    keep = np.flatnonzero(sd > 1e-12 * (1 + np.abs(mu)))
    mu, sd = mu[keep], sd[keep]

    def std(s):                                    # sums of z = (x - mu) / sd
        m, sx, sy, sxx, sxy, syy = s
        sx, sxx, sxy = sx[keep], sxx[np.ix_(keep, keep)], sxy[keep]
        sz = (sx - m * mu) / sd
        szz = (sxx - np.outer(sx, mu) - np.outer(mu, sx) + m * np.outer(mu, mu)) / np.outer(sd, sd)
        return m, sz, sy, szz, (sxy - mu * sy) / sd, syy

    def gram(s):
        m, sz, sy, szz, szy, _ = std(s)
        return (szz - np.outer(sz, sz) / m) / m, (szy - sz * sy / m) / m, sz / m, sy / m

    G, g, _, _ = gram(tot)
    amax = np.max(np.abs(g))
    alphas = np.logspace(np.log10(amax * eps), np.log10(amax), n_alphas)[::-1]
    mse = np.empty((n_alphas, folds))
    for f in range(folds):
        Gt, gt, zbar, ybar = gram(_sub(tot, F[f]))
        m, sz, sy, szz, szy, syy = std(F[f])
        b = np.zeros(len(keep))
        for i, a in enumerate(alphas):
            b = _cd(Gt, gt, a, b)
            b0 = ybar - zbar @ b
            mse[i, f] = (syy - 2 * b0 * sy - 2 * b @ szy + m * b0 ** 2 + 2 * b0 * (b @ sz) + b @ szz @ b) / m
    loss = mse.mean(1)
    j = int(np.argmin(loss))
    if rule == "1se":
        se = mse.std(1, ddof=1) / np.sqrt(folds)
        alpha = alphas[loss <= loss[j] + se[j]].max()
    else:
        alpha = alphas[j]
    b = _cd(G, g, alpha, np.zeros(len(keep)))
    slopes = np.zeros(p)
    slopes[keep] = b / sd
    return keep[np.abs(b) > 1e-10], slopes


def _merge_top(Tt, Tc, w, sites, m):
    """With replacement: each site's m nearest local controls per treated (distance, global id); the
    coordinator keeps the m smallest (ties by global id, as the central _m_nearest)."""
    from src.estimators import fedgm
    cand_d, cand_i = [], []
    for ids in sites:
        D = fedgm.distances(Tt, Tc[ids], w)
        loc = fedgm._m_nearest(D, min(m, len(ids)))
        cand_d.append(np.take_along_axis(D, loc, 1))
        cand_i.append(ids[loc])
    d, i = np.hstack(cand_d), np.hstack(cand_i)
    out = np.empty((len(Tt), m), int)
    for r in range(len(Tt)):
        o = np.lexsort((i[r], d[r]))[:m]
        out[r] = i[r][o]
    return out


def one_fidelity(layout):
    from sklearn.model_selection import KFold
    from experiments.configs.prog_e2e_common import FIX
    from src.estimators import fedgm, fedgm_select
    from src.estimators.prognostic import lasso_select
    df = frame(layout)
    xc = [c for c in df if c[0] == "X" and c[1:].isdigit()]
    X, W, Y, H = df[xc].to_numpy(float), df.W.to_numpy(), df.Y.to_numpy(float), df.H.to_numpy()
    t, c = W == 1, W == 0
    Xt, Xc, Hc = X[t], X[c], H[c]
    sites = [np.flatnonzero(Hc == h) for h in np.unique(Hc)]
    row = dict(layout=layout)
    # F1
    a, b = fedgm.pooled_sd(Xt, Xc), fedgm.pooled_sd_federated(Xt, [Xc[s] for s in sites])
    row["F1_max_rel_diff"] = float(np.max(np.abs(a - b) / a))
    # F2
    lrows = []
    for s in SEEDS:
        fold = np.empty(c.sum(), int)
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=s).split(Xc)):
            fold[te] = f
        ch_c, sl_c = lasso_select(Xc, Y[c], "linear", s, rule="1se", return_slopes=True)
        ch_f, sl_f = lasso_from_sums(Xc, Y[c], Hc, fold, "1se")
        lrows.append(dict(layout=layout, seed=s, central=" ".join(map(str, sorted(ch_c))),
                          federated=" ".join(map(str, sorted(ch_f))), same=set(ch_c) == set(ch_f),
                          max_slope_diff=float(np.max(np.abs(sl_c - sl_f))),
                          max_slope=float(np.max(np.abs(sl_c)))))
    # F3, F4 at seed 0
    sel = dict(select="outcome", rule="1se", prognostic=False, empty="all", target="ATT")
    o = fedgm_select.estimate_multi(df, ["FedGM"], **sel, **FIX, ba_models=(BA,), seed=0)
    cols = o["FedGM"]["selected"]
    Zs = df[cols].to_numpy(float)
    Zt, Zc = Zs[t], Zs[c]
    S, _ = fedgm.normaliser(Zt, Zc, FIX["sigma"])
    Tt, Tc = Zt @ S, Zc @ S
    den = fedgm.pooled_sd(Zt, Zc)
    m = FIX["m"]

    def central(w):
        idx = fedgm.assign(fedgm.distances(Tt, Tc, w), m, None)
        return idx, fedgm.fixed_max_smd(Zt, Zc[idx.ravel()], den)

    def federated(w):
        idx = _merge_top(Tt, Tc, w, sites, m)
        K = np.bincount(idx.ravel(), minlength=len(Zc)).astype(float)
        tot = sum(K[s] @ Zc[s] for s in sites)                  # each site's matched sums, aggregated
        return idx, float(np.max(np.abs(Zt.mean(0) - tot / K.sum()) / np.where(den > 1e-12, den, np.inf)))

    rng = np.random.default_rng(20261206)
    lo, hi = fedgm.GA_DEFAULTS["log10_bounds"]
    rel, same = [], []
    w_final = np.array(list(o["FedGM"]["fedgm_w"].values()))
    for w in [*(10.0 ** rng.uniform(lo, hi, (1000, len(cols)))), w_final]:
        (i1, v1), (i2, v2) = central(w), federated(w)
        rel.append(abs(v1 - v2) / max(abs(v1), 1e-300))
        same.append(np.array_equal(np.sort(i1, 1), np.sort(i2, 1)))
    idx_c, _ = central(w_final)
    idx_f, _ = federated(w_final)
    Yc = Y[c]
    tau_c = Y[t].mean() - Yc[idx_c].mean()
    tau_f = Y[t].mean() - Yc[idx_f].mean()
    uw = o["FedGM"]["unit_weights"].to_numpy()[c]
    K_f = np.bincount(idx_f.ravel(), minlength=len(Zc))
    row.update(n_selected=len(cols), F3_max_rel_diff=float(np.max(rel)), F3_same_matches=float(np.mean(same)),
               F4_same_matches_final=bool(same[-1]),
               F4_same_counts_as_pipeline=bool(np.allclose(uw / uw.sum(), K_f / K_f.sum())),
               F4_abs_dtau_noBA=float(abs(tau_c - tau_f)),
               F4_abs_dtau_vs_pipeline=float(abs(o["FedGM"]["tau"] - tau_f)))
    return row, lrows


# ---------------------------------------------------------------- report

def report():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    import glob
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/main*.csv")) if "smoke" not in f],
                  ignore_index=True)
    if os.path.exists(f"{OUT}/gm.csv"):
        g = pd.read_csv(f"{OUT}/gm.csv")
        g = pd.concat([g[g.pool == lay.split("_")[0]].assign(layout=lay) for lay in LAYOUTS],
                      ignore_index=True)                # GM does not use sites: one run per pool
        d = pd.concat([d, g], ignore_index=True)
    r = d[d.outcome == "re78"]
    bal = ["max_smd", "max_smd_dropped", "max_ks", "max_logvr", "w1_re74", "w1_re75", "dzero_re74",
           "dzero_re75", "n_eff_c"]
    bal = [b for b in bal if b in r]
    b = r[~r.ba.astype(bool) | r.method.isin(["GM-BA"])].dropna(subset=["max_smd"])
    b = b[b.method != "GM-BA"]
    print("Balance (median over seeds), re78\n",
          b.groupby(["layout", "method"])[bal].median().round(3).to_string(), "\n")
    print("Balance range over seeds (max |SMD|)\n",
          b.groupby(["layout", "method"]).max_smd.agg(["min", "max"]).round(3).unstack("layout").to_string(), "\n")
    e = r[r.ba.astype(bool) | r.method.isin(["IPW", "AIPW", "GM", "Maha"])]
    print("ATT ($): median and SD over seeds, median SE, flagged |z| > 1.96 share\n",
          e.groupby(["layout", "method"]).agg(tau=("tau", "median"), sd=("tau", "std"), se=("se", "median"),
                                             flag=("z_bench", lambda z: (z.abs() > 1.96).mean()))
          .round(0).to_string(), "\n")
    m = e[e.method.str.startswith("Meta")]
    if len(m):
        print("Meta-analysis\n", m.groupby(["layout", "method"])[["tau", "se", "Q_p", "n_defined", "n_sites",
                                                                  "tau_iv_naive", "se_iv_naive"]]
              .median().round(3).to_string(), "\n")
    p = d[d.outcome == "re75"]
    p = p[p.ba.astype(bool) | p.method.isin(["IPW", "AIPW", "GM", "Maha"])]
    if len(p):
        p = p.assign(fail=(p.ci_lo > 0) | (p.ci_hi < 0))
        print("Placebo (re75; truth 0): median estimate, share of seeds whose CI excludes 0\n",
              p.groupby(["layout", "method"]).agg(tau=("tau", "median"), se=("se", "median"),
                                                 fail=("fail", "mean")).round(2).to_string(), "\n")
    if os.path.exists(f"{OUT}/fidelity.csv"):
        print(pd.read_csv(f"{OUT}/fidelity.csv").to_string(), "\n")
        lz = pd.read_csv(f"{OUT}/fidelity_lasso.csv")
        print("F2 same selection share\n", lz.groupby("layout").agg(same=("same", "mean"),
                                                                   max_slope_diff=("max_slope_diff", "max"))
              .to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dw_dir")
    ap.add_argument("--part", choices=["main", "fidelity", "gm", "report"], required=True)
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--layouts", default=",".join(LAYOUTS), help="main part: comma-separated subset")
    a = ap.parse_args()
    lays = [x for x in a.layouts.split(",") if x]
    tag = "" if lays == list(LAYOUTS) else "_" + "-".join(lays)
    os.makedirs(OUT, exist_ok=True)
    if a.part == "report":
        report()
        raise SystemExit
    from experiments.checks.lalonde_ps import _load
    raw = _load(a.dw_dir)
    ctx = mp.get_context("spawn")                  # R was initialised in this process
    sfx = "" if a.limit is None else "_smoke"
    with ctx.Pool(a.cpus, initializer=_init, initargs=(raw,)) as pool:
        if a.part == "main":
            J = ([(lay, "re78", s) for s in SEEDS for lay in lays]
                 + [(lay, "re75", s) for s in PLACEBO_SEEDS for lay in lays])[:a.limit]
            rows = []
            for i, r in enumerate(pool.imap_unordered(one_main, J, chunksize=1)):
                rows += r
                pd.DataFrame(rows).to_csv(f"{OUT}/main{tag}{sfx}.csv", index=False)
                print(f"{i + 1}/{len(J)}", flush=True)
        elif a.part == "gm":
            J = [(lay, "re78", s) for s in GM_SEEDS for lay in ("psid_rand", "cps_rand", "both")]
            J += [(lay, "re75", 0) for lay in ("psid_rand", "cps_rand", "both")]
            rows = []
            for i, r in enumerate(pool.imap_unordered(one_gm, J[:a.limit], chunksize=1)):
                rows += r
                pd.DataFrame(rows).to_csv(f"{OUT}/gm{sfx}.csv", index=False)
                print(f"{i + 1}/{len(J)}", flush=True)
        else:
            res = pool.map(one_fidelity, LAYOUTS)
            pd.DataFrame([r for r, _ in res]).to_csv(f"{OUT}/fidelity.csv", index=False)
            pd.DataFrame([x for _, lz in res for x in lz]).to_csv(f"{OUT}/fidelity_lasso.csv", index=False)
            print(pd.DataFrame([r for r, _ in res]).to_string())
