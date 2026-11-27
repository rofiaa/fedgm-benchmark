"""Phase 1 of docs/prognostic_privacy.md: prognostic-score accuracy × privacy level.

One CSV per dataset under results/checks/prognostic_screen/rows/<family>/ (resumable:
existing files are skipped); then `summarize` writes summary.csv and frontier.csv.

    python experiments/checks/prognostic_screen.py --family acic --jobs 7
    python experiments/checks/prognostic_screen.py --family ihdp --jobs 7
    python experiments/checks/prognostic_screen.py --family ist --jobs 7
    python experiments/checks/prognostic_screen.py --summarize
"""

import argparse
import os
import time
import zlib

import numpy as np
import pandas as pd

OUT = "results/checks/prognostic_screen"
EPS = (10.0, 3.0, 1.0)
TREE_DEFAULT = (200, 6)
TREE_VARIANTS = ((50, 6), (500, 6), (200, 4), (200, 8))
FAMILIES = {"acic": 1, "ihdp": 2, "ist": 3}


def _h(*parts):
    """Deterministic 31-bit seed from strings / numbers (Python's hash() is salted)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**31


def tasks(family):
    if family == "acic":
        return [("acic", f"acic{s:02d}", r) for s in range(1, 78) for r in range(20, 30)]
    if family == "ihdp":
        return [("ihdp", "ihdp", r) for r in range(100)]
    if family == "ist":
        return [("ist", sc, r) for sc in ("single_arm", "single_arm_nt50") for r in range(300, 350)]
    raise ValueError(family)


def load(family, scenario, rep):
    if family == "acic":
        from src.dgps import acic2016
        df = acic2016.load(rep, int(scenario[4:]), target="ATT", with_truth=True)
        return df, df.attrs["mu0"]
    if family == "ihdp":
        from src.dgps import ihdp
        df = ihdp.load(rep, target="ATT", with_truth=True)
        return df, df.attrs["mu0"]
    from src.dgps import ist
    kw = dict(n_treated=50) if scenario.endswith("nt50") else {}
    base = "single_arm"
    df = ist.load(rep, base, target="ATT", with_truth=True, **kw)
    return df, df.attrs["y0"]


def _metrics(family, m, truth, W):
    t = W == 1
    if family == "ist":
        from sklearn.metrics import roc_auc_score
        p = np.clip(m[t], 0, 1)
        y = truth[t]
        return dict(brier_t=float(np.mean((p - y) ** 2)),
                    auc_t=float(roc_auc_score(y, m[t])) if 0 < y.mean() < 1 else np.nan)
    mu = truth[t]
    sse = np.sum((m[t] - mu) ** 2)
    return dict(r2_t=float(1 - sse / np.sum((mu - mu.mean()) ** 2)),
                rmse_t=float(np.sqrt(sse / t.sum())),
                bias_t=float(np.mean(m[t] - mu)))


def _exposure_from_labels(cells, labels, ctrl, k_release=None):
    """Share of controls alone (and in a pair) in some released group = (cell, label).
    labels: (n_partitions, n). Groups with < k_release controls are not released."""
    c = np.flatnonzero(ctrl)
    alone = np.zeros(len(c), bool)
    pair = np.zeros(len(c), bool)
    for lab in labels:
        key = cells[c] * (lab.max() + 1) + lab[c]
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        n = cnt[inv]
        if k_release is not None:
            n = np.where(n < k_release, 0, n)
        alone |= n == 1
        pair |= n == 2
    return float(alone.mean()), float((pair & ~alone).mean())


def run_one(task):
    family, scenario, rep = task
    path = os.path.join(OUT, "rows", family, f"{scenario}_rep{rep:03d}.csv")
    if os.path.exists(path):
        return path
    from src.estimators import prognostic_private as pp
    from src.estimators.prognostic import control_score, continuous_columns, fold_labels

    df, truth = load(family, scenario, rep)
    x_cols = [c for c in df.columns if c.startswith("X")]
    X = df[x_cols].to_numpy(float)
    W, H, Y = df.W.to_numpy(int), df.H.to_numpy(int), df.Y.to_numpy(float)
    ss = np.random.SeedSequence([2026, 11, 22, FAMILIES[family], _h(scenario), rep])
    seed = int(ss.generate_state(1)[0])
    pub = pp.public_info(X, W, Y)
    Z = pp.scale(X, pub)
    ctrl = W == 0
    fold = fold_labels(W, H, 0, seed)
    site_fold = H * 10 + fold                          # L0 release cells
    fold_only = fold.copy()                            # L1 release cells
    rows = []

    def add(cand, level, m, t0, **extra):
        r = dict(family=family, scenario=scenario, rep=rep, candidate=cand,
                 level=str(level), runtime=time.perf_counter() - t0,
                 n_controls=int(ctrl.sum()), n_treated=int((W == 1).sum()))
        r.update(_metrics(family, m, truth, W))
        r.update(extra)
        rows.append(r)

    cell_exp = {"L0": _exposure_from_labels(site_fold, [np.zeros(len(W), int)], ctrl),
                "L1": _exposure_from_labels(fold_only, [np.zeros(len(W), int)], ctrl)}

    # floor: FedDSM's default score (unpenalized; identical fit at L0 and L1)
    t0 = time.perf_counter()
    m, nb = control_score(X, Y, W, H, seed=seed)
    for lv in ("L0", "L1"):
        add("quad", lv, m, t0, rounds=1, n_released=5 * (nb * (nb + 1) // 2 + nb),
            exp_alone=cell_exp[lv][0], exp_pair=cell_exp[lv][1], p=nb)

    # N13's binned score (pooled exact deciles; reference with the known leak D8)
    from src.estimators import feddsm
    t0 = time.perf_counter()
    quad = continuous_columns(X)
    edges = feddsm._bin_edges(X[:, quad])
    B = feddsm._basis_binned(X, quad, None, edges)
    blocks = feddsm._score_blocks(X.shape[1], len(quad), 0, sum(map(len, edges)))
    m, _, info = feddsm.fed_tuned(B, Y, W, H, 0, seed=seed, blocks=blocks)
    lab = np.vstack([np.searchsorted(e, X[:, j], side="left") for j, e in zip(quad, edges)])
    e0 = _exposure_from_labels(site_fold, lab, ctrl)
    add("binned_exact", "L0", m, t0, rounds=2, n_released=np.nan, exp_alone=e0[0],
        exp_pair=e0[1], p=B.shape[1], basis=info["basis"])

    # sums-based ridge models
    T, owner = pp.bin_columns(X, pub)
    col_edge = [e for j, es in pub["edges"].items() for e in es]   # bin_columns' order
    blab = (np.vstack([np.searchsorted(pub["edges"][j], X[:, j], side="left")
                       for j in pub["edges"]]) if pub["edges"] else np.zeros((1, len(W)), int))
    feats = {"main": pp.feat_main(Z, pub), "quad_ridge": pp.feat_quad(Z, pub),
             "rff": pp.feat_rff(Z, Z[W == 1], seed=seed % 2**31)}
    feats["binned_t"] = np.column_stack([Z, T, np.ones(len(W))])
    keep = pp.k_rule_columns(T, owner, fold, ctrl)
    feats["binned_t@L1"] = np.column_stack([Z, T[:, keep], np.ones(len(W))])
    for name in ("main", "quad_ridge", "binned_t", "rff"):
        for lv in ("L0", "L1") + EPS:
            if name == "binned_t" and lv == "L1":
                F = feats["binned_t@L1"]
            else:
                F = feats[name]
            if lv == "L1" and name != "binned_t":
                prev = [r for r in rows if r["candidate"] == name and r["level"] == "L0"][0]
                rr = dict(prev, level="L1", exp_alone=cell_exp["L1"][0],
                          exp_pair=cell_exp["L1"][1])
                rows.append(rr)
                continue
            t0 = time.perf_counter()
            m, info = pp.sums_ridge(F, Y, W, H, seed, lv, pub,
                                    noise_seed=_h(name, lv, seed))
            if name == "binned_t" and lv in ("L0", "L1"):
                if lv == "L0":
                    e = _exposure_from_labels(site_fold, blab, ctrl)
                else:
                    kept = [np.array(sorted(col_edge[c] for c in keep if owner[c] == j))
                            for j in pub["edges"]]
                    kl = (np.vstack([np.searchsorted(ke, X[:, j], side="left")
                                     for ke, j in zip(kept, pub["edges"])])
                          if pub["edges"] else np.zeros((1, len(W)), int))
                    e = _exposure_from_labels(fold_only, kl, ctrl)
            elif pp.is_dp(lv):
                e = (np.nan, np.nan)
            else:
                e = cell_exp[lv]
            add(name, lv, m, t0, rounds=1, n_released=info["n_released"], exp_alone=e[0],
                exp_pair=e[1], p=info["p"], lam=info["lam"], sigma=info["sigma"],
                epsilon=float(lv) if pp.is_dp(lv) else np.nan)

    # random-split trees
    def trees(n_trees, depth, levels, cand):
        for lv in levels:
            t0 = time.perf_counter()
            m, info = pp.random_trees(Z, Y, W, H, seed, lv, pub, n_trees=n_trees, depth=depth,
                                      tree_seed=seed % 2**31,
                                      noise_seed=_h(cand, lv, seed))
            if pp.is_dp(lv):
                e = (np.nan, np.nan)
            else:
                feat, thr = pp.build_trees(Z[W == 1], n_trees, depth, seed % 2**31)
                L = pp.leaf_index(Z, feat, thr, depth)
                e = (_exposure_from_labels(site_fold, L, ctrl) if lv == "L0" else
                     _exposure_from_labels(fold_only, L, ctrl, k_release=pp.K_MIN))
            add(cand, lv, m, t0, rounds=1, n_released=info["n_released"], exp_alone=e[0],
                exp_pair=e[1], sigma=info["sigma"], suppressed=info["suppressed"],
                epsilon=float(lv) if pp.is_dp(lv) else np.nan, n_trees=n_trees, depth=depth)

    trees(*TREE_DEFAULT, ("L0", "L1") + EPS, "rtrees")
    for nt, dp in TREE_VARIANTS:
        trees(nt, dp, ("L1", 3.0), f"rtrees_{nt}x{dp}")

    # structure learned on the shareable treated rows (amendment 2026-11-22, before the run)
    t0 = time.perf_counter()
    rf_t, f1 = pp.treated_forest(X, Y, W, seed=seed % 2**31)
    t_rf = time.perf_counter() - t0
    add("t1_raw", "none", f1, t0, rounds=0, n_released=0, exp_alone=0.0, exp_pair=0.0)
    Lt = rf_t.apply(X).T
    for lv in ("L0", "L1") + EPS:
        t0 = time.perf_counter() - t_rf
        m, info = pp.treated_trees(X, Y, W, H, seed, lv, pub, rf_t, noise_seed=_h("tt", lv, seed))
        e = ((np.nan, np.nan) if pp.is_dp(lv) else
             _exposure_from_labels(site_fold, Lt, ctrl) if lv == "L0" else
             _exposure_from_labels(fold_only, Lt, ctrl, k_release=pp.K_MIN))
        add("ttrees", lv, m, t0, rounds=1, n_released=info["n_released"], exp_alone=e[0],
            exp_pair=e[1], sigma=info["sigma"], suppressed=info["suppressed"],
            epsilon=float(lv) if pp.is_dp(lv) else np.nan)
    rng_f1 = (f1[W == 1].min(), f1[W == 1].max())
    for name, F in (("tcal", pp.feat_transfer(f1, rng_f1)),
                    ("tcal_main", pp.feat_transfer(f1, rng_f1, Z))):
        for lv in ("L0", "L1") + EPS:
            if lv == "L1":
                prev = [r for r in rows if r["candidate"] == name and r["level"] == "L0"][0]
                rows.append(dict(prev, level="L1", exp_alone=cell_exp["L1"][0],
                                 exp_pair=cell_exp["L1"][1]))
                continue
            t0 = time.perf_counter() - t_rf
            m, info = pp.sums_ridge(F, Y, W, H, seed, lv, pub, noise_seed=_h(name, lv, seed))
            e = (np.nan, np.nan) if pp.is_dp(lv) else cell_exp[lv]
            add(name, lv, m, t0, rounds=1, n_released=info["n_released"], exp_alone=e[0],
                exp_pair=e[1], p=info["p"], lam=info["lam"], sigma=info["sigma"],
                epsilon=float(lv) if pp.is_dp(lv) else np.nan)

    # many-round utility reference and centralized ceiling (treated scored: one fit on all controls)
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    t0 = time.perf_counter()
    hgb = HistGradientBoostingRegressor(random_state=seed % 2**31).fit(X[ctrl], Y[ctrl])
    add("hgb", "L1", hgb.predict(X), t0, rounds=int(hgb.n_iter_ * 31), n_released=np.nan)
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1 / 3,
                               random_state=seed % 2**31, n_jobs=1).fit(X[ctrl], Y[ctrl])
    add("rf", "central", rf.predict(X), t0)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path


def summarize():
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(OUT, "rows"))
             for f in fs if f.endswith(".csv")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = []
    for (fam, cand, lv), g in d.groupby(["family", "candidate", "level"]):
        r = dict(family=fam, candidate=cand, level=lv, datasets=len(g),
                 exp_alone=g.exp_alone.mean() if "exp_alone" in g else np.nan,
                 exp_pair=g.exp_pair.mean() if "exp_pair" in g else np.nan,
                 rounds=g.rounds.median() if "rounds" in g else np.nan,
                 n_released=g.n_released.median() if "n_released" in g else np.nan,
                 runtime=g.runtime.median())
        if fam == "ist":
            for sc, gs in g.groupby("scenario"):
                r[f"brier_{sc}"] = gs.brier_t.mean()
                r[f"auc_{sc}"] = gs.auc_t.mean()
        else:
            if fam == "acic":   # per setting, then mean over settings (as N9/N11)
                r["r2_t"] = g.groupby("scenario").r2_t.mean().mean()
                r["rmse_t"] = g.groupby("scenario").rmse_t.apply(
                    lambda v: np.sqrt(np.mean(v ** 2))).mean()
            else:
                r["r2_t"], r["rmse_t"] = g.r2_t.mean(), np.sqrt(np.mean(g.rmse_t ** 2))
        out.append(r)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500,
                           "display.max_columns", 20):
        print(s.round(4).to_string(index=False))
    return d, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILIES))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        todo = tasks(a.family)[: a.limit]
        t0 = time.time()
        if a.jobs == 1:
            for i, t in enumerate(todo):
                run_one(t)
                print(f"{i + 1}/{len(todo)} {t} {time.time() - t0:.0f}s", flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=a.jobs) as pool:
                futs = {pool.submit(run_one, t): t for t in todo}
                for i, f in enumerate(as_completed(futs)):
                    f.result()
                    el = time.time() - t0
                    print(f"{i + 1}/{len(todo)} {futs[f]} {el:.0f}s, "
                          f"ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
