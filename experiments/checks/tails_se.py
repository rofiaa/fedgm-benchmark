"""docs/fedgm_tails_se.md: long-tailed covariates, treated normal-score scaling, and three
variance formulas for the no-search pipeline.

    python -m experiments.checks.tails_se [longtail ist ihdp acic] [--limit N]
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm

from experiments.configs.prog_e2e_common import FIX, _dataset_seed
from src.estimators import fedgm, fedgm_select
from src.estimators.prognostic_private import control_score_private

OUT, M = "results/checks/tails_se", 4


def datasets(fam):
    if fam == "longtail":
        from experiments.configs.longtail import BASE_SEED, SCENARIOS
        from experiments.harness import data_seed
        return [(fam, s.name, r, int(data_seed(BASE_SEED, s.name, r))) for s in SCENARIOS
                for r in range(100)]
    from experiments.checks.regression_only import _scenarios
    reps = {"ist": range(350, 450), "ihdp": range(100), "acic": range(30, 35)}[fam]
    return [(fam, s.name, r, r) for s in _scenarios(fam)[1] for r in reps]


def make(fam, name, arg):
    if fam == "longtail":
        from experiments.configs.longtail import SCENARIOS
    else:
        from experiments.checks.regression_only import _scenarios
        SCENARIOS = _scenarios(fam)[1]
    return next(s for s in SCENARIOS if s.name == name).generate(arg)


def normal_scores(df, cols):
    """Continuous columns -> normal scores of the treated distribution (mid-rank ECDF)."""
    out, t = df.copy(), df.W.to_numpy() == 1
    n = t.sum()
    for c in cols:
        x = df[c].to_numpy(float)
        if len(np.unique(x)) <= 2:
            continue
        s = np.sort(x[t])
        u = (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / (2 * n)
        out[c] = norm.ppf(np.clip(u, 1 / (2 * n), 1 - 1 / (2 * n)))
    return out


def nn_var(Z, y):
    """L/(L+1) (y - mean of the 4 nearest same-arm units)^2."""
    L = min(4, len(y) - 1)
    _, j = cKDTree(Z).query(Z, k=L + 1)
    nb = np.array([[k for k in row if k != i][:L] for i, row in enumerate(j)])
    return L / (L + 1) * (y - y[nb].mean(1)) ** 2


def one(job):
    fam, name, rep, arg = job
    base, rows = make(fam, name, arg), []
    cols = [c for c in base if c[0] == "X" and c[1:].isdigit()]
    for tr in ("raw", "ns"):
        df = base if tr == "raw" else normal_scores(base, cols)
        seed = _dataset_seed(df)
        out = fedgm_select.estimate_multi(
            df, ["FedMaha", "FedLW"], select="outcome", rule="1se", prognostic=False,
            empty="all", ba_models=("binned_t",), seed=seed, lasso_weights=True, **FIX)
        xc = sorted(cols, key=lambda c: int(c[1:]))
        W, Y, H = df.W.to_numpy(int), df.Y.to_numpy(float), df.H.to_numpy(int)
        m0, _ = control_score_private(df[xc].to_numpy(float), Y, W, H,
                                      int(np.random.SeedSequence(seed).generate_state(3)[1]),
                                      "binned_t", level="L1")
        t, c, r, n1 = W == 1, W == 0, Y - m0, int((W == 1).sum())
        rows.append(dict(arm=f"reg_{tr}", tau=r[t].mean()))
        for est, lab in (("FedMaha", "eq"), ("FedLW", "lw")):
            X = df[out[est]["selected"]].to_numpy(float)
            S, _ = fedgm.normaliser(X[t], X[c], "pooled_diag")
            w = np.array(list(out[est]["fedgm_w"].values()))
            Z = X @ S * np.sqrt(w)
            idx = fedgm.assign(fedgm.distances(X[t] @ S, X[c] @ S, w), M, None)
            K = np.bincount(idx.ravel(), minlength=c.sum())
            ti = r[t] - r[c][idx].mean(1)
            tau = ti.mean()
            v0y, v0r, v1r = nn_var(Z[c], Y[c]), nn_var(Z[c], r[c]), nn_var(Z[t], r[t])
            het = np.sum((ti - tau) ** 2)
            var = dict(prop=het + np.sum((K / M) ** 2 * v0y),
                       pop=het + np.sum(K * (K - 1) / M ** 2 * v0r),
                       cond=v1r.sum() + np.sum((K / M) ** 2 * v0r))
            rows.append(dict(arm=f"{lab}_{tr}", tau=tau,
                             check=abs(tau - out[f"{est}-BA@binned_t"]["tau"]),
                             **{f"se_{k}": np.sqrt(v) / n1 for k, v in var.items()}))
    return [dict(family=fam, scenario=name, rep=rep, tau_true=base.attrs["tau_true"], **x)
            for x in rows]


def z(v):
    v = np.asarray(v, float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))


def report(d):
    d = d.assign(err=d.tau - d.tau_true, sq=(d.tau - d.tau_true) ** 2)
    rows = []
    for (fam, sc), g in d.groupby(["family", d.scenario.where(d.family != "acic", "all")]):
        for arm, a in g.groupby("arm"):
            raw = g[g.arm == arm.split("_")[0] + "_raw"].set_index(["scenario", "rep"]).sq
            a = a.set_index(["scenario", "rep"])
            row = dict(scenario=f"{fam}:{sc}", arm=arm, n=len(a), bias=a.err.mean(),
                       rmse=np.sqrt(a.sq.mean()))
            if arm.endswith("ns"):
                row["z_vs_raw"] = z((a.sq - raw).dropna())
            for k in ("prop", "pop", "cond"):
                s = a.get(f"se_{k}")
                if s is not None and s.notna().all():
                    row[f"cov_{k}"] = (a.err.abs() <= 1.96 * s).mean()
                    row[f"se/sd_{k}"] = s.median() / a.err.std()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fams", nargs="*", default=["longtail", "ist", "ihdp", "acic"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    for fam in a.fams:
        t0 = time.time()
        with Pool(6) as p:
            d = pd.DataFrame([x for r in p.imap_unordered(one, datasets(fam)[:a.limit]) for x in r])
        print(f"{fam}: {time.time() - t0:.0f}s, max re-matching error {d.check.max():.1e}")
        if a.limit is None:
            d.to_csv(os.path.join(OUT, f"{fam}.csv"), index=False)
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(report(d).round(3).to_string(index=False))
