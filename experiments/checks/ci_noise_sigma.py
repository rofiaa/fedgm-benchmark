"""Why is `cond` too wide on ACIC with only the noise redrawn, and does a better noise-variance estimate fix it?
(docs/fedgm_ci.md, G31; part 1 post-hoc 2026-12-06 after ci_noise.py; part 2, the candidate fixes, fixed
2026-12-06 before its run)

Draw d of each setting (the same data as ci_noise.py, binned_t pipeline). `cond` =
sqrt(sum_t s2_1(x_t) + sum_c (K/m)^2 s2_0(x_c)) / n_t.

Part 1: the nearest-neighbour (NN) variance estimates in the matching space vs the true noise variance (1), the
same estimator on the pure noise Y - mu, and `cond` with the true variance plugged in (se_oracle).
Part 2, noise variance of the treated without their treatment-effect heterogeneity, from a model of Y(1) fitted
on the treated alone (shareable under the single-arm setting, so no release by the control sites), cross-fitted
over 5 folds:
  t_ridge   ridge on the binned_t basis + products of the top-10 selected covariates (fitted on the treated)
  t_rf      random forest (200 trees, min leaf 5, max_features 1/3)
  each as the mean squared residual (constant variance) and as the NN estimate on the residual.
For the controls:
  c_full    NN estimate on r_c in all covariates (scaled) instead of the matching covariates
  c_int     NN estimate on the residual of the bt_int10 correction (ba_interactions.py)
Reading rule (part 2): an estimate is adequate if its median is within 0.8-1.25 of the truth (1) and the
resulting `cond` has median spread / SE in 0.9-1.1 (spread from results/checks/ci/acic_noise.csv, same
datasets).

    python -m experiments.checks.ci_noise_sigma [--draws D] [--cpus N]   # -> results/checks/ci/acic_noise_sigma.csv
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from experiments.checks import ci_noise
from experiments.checks.ci_candidates import FIX, M, _dataset_seed
from src.dgps import acic2016
from src.estimators import fedgm, fedgm_select
from src.estimators.match_se import nn_variance
from src.estimators.prognostic_private import (bin_columns, control_score_private, public_info, scale,
                                               sums_ridge)

OUT = "results/checks/ci/acic_noise_sigma.csv"


def _rf_resid(X, y, seed):
    res = np.empty(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=seed % 2**31).split(X):
        f = RandomForestRegressor(200, min_samples_leaf=5, max_features=1 / 3, random_state=seed % 2**31,
                                  n_jobs=1).fit(X[tr], y[tr])
        res[te] = y[te] - f.predict(X[te])
    return res


def one(job):
    warnings.filterwarnings("ignore")
    setting, draw = job
    df = acic2016.load(ci_noise.REP, setting, target="ATT", with_truth=True)
    W = df.W.to_numpy(int)
    mu = np.where(W == 1, df.attrs["mu1"], df.attrs["mu0"])
    rng = np.random.default_rng(np.random.SeedSequence([setting, ci_noise.REP, draw, 20261206]))
    df["Y"] = mu + rng.normal(0, 1, len(df))
    seed = _dataset_seed(df)
    out = fedgm_select.estimate_multi(df, ["FedLW"], select="outcome", rule="1se", prognostic=False, empty="all",
                                      ba_models=("binned_t",), seed=seed, lasso_weights=True, se=True,
                                      target="ATT", **FIX)
    xc = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, Y, H = df[xc].to_numpy(float), df.Y.to_numpy(float), df.H.to_numpy(int)
    t, c = W == 1, W == 0
    fold = int(np.random.SeedSequence(seed).generate_state(3)[1])
    m0, _ = control_score_private(X, Y, W, H, fold, "binned_t", level="L1")
    Zs = df[out["FedLW"]["selected"]].to_numpy(float)
    S, _ = fedgm.normaliser(Zs[t], Zs[c], "pooled_diag")
    w = np.array(list(out["FedLW"]["fedgm_w"].values()))
    V = Zs @ S * np.sqrt(w)
    idx = fedgm.assign(fedgm.distances(Zs[t] @ S, Zs[c] @ S, w), M, None)
    K = np.bincount(idx.ravel(), minlength=c.sum()).astype(float)
    n1, r, e = t.sum(), Y - m0, Y - mu
    kk = np.sum((K / M) ** 2)
    vt, v0 = nn_variance(V[t], r[t]), nn_variance(V[c], r[c])

    # part 2: treated-only model of Y(1), cross-fitted
    pub = public_info(X, W, Y)
    Z = scale(X, pub)
    top = [xc.index(k) for k, _ in sorted(out["FedLW"]["fedgm_w"].items(), key=lambda kv: -kv[1])][:10]
    T, _ = bin_columns(X, pub)
    P = [Z[:, [a]] * Z[:, [b]] for i, a in enumerate(top) for b in top[i + 1:]]
    F = np.column_stack([Z, T, *P, np.ones(len(W))])
    mu1_ridge, _ = sums_ridge(F, Y, 1 - W, H, fold, "L1", pub)        # the treated play the fitted arm
    e1_ridge = (Y - mu1_ridge)[t]
    e1_rf = _rf_resid(Z[t], Y[t], seed)
    sd = X.std(0)
    Zall = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    m0_int, _ = control_score_private(X, Y, W, H, fold, "binned_t", level="L1", interact=top)
    v0_full = nn_variance(Zall[c], r[c])
    v0_int = nn_variance(V[c], (Y - m0_int)[c])

    s2 = dict(t_nn=vt.mean(), c_nn=v0.mean(), t_noise=nn_variance(V[t], e[t]).mean(),
              t_ridge_mse=np.mean(e1_ridge ** 2), t_ridge_nn=nn_variance(V[t], e1_ridge).mean(),
              t_rf_mse=np.mean(e1_rf ** 2), t_rf_nn=nn_variance(V[t], e1_rf).mean(),
              c_full=v0_full.mean(), c_int=v0_int.mean())
    se = lambda st, sc: np.sqrt(st + sc) / n1          # noqa: E731
    ses = dict(se_cond=se(vt.sum(), np.sum((K / M) ** 2 * v0)), se_oracle=se(n1, kk),
               se_t_rf=se(nn_variance(V[t], e1_rf).sum(), np.sum((K / M) ** 2 * v0)),
               se_t_rf_mse=se(n1 * s2["t_rf_mse"], np.sum((K / M) ** 2 * v0)),
               se_t_ridge=se(nn_variance(V[t], e1_ridge).sum(), np.sum((K / M) ** 2 * v0)),
               se_t_rf_c_full=se(nn_variance(V[t], e1_rf).sum(), np.sum((K / M) ** 2 * v0_full)),
               se_t_rf_c_int=se(nn_variance(V[t], e1_rf).sum(), np.sum((K / M) ** 2 * v0_int)),
               se_t_oracle=se(n1, np.sum((K / M) ** 2 * v0)))
    return dict(setting=setting, draw=draw, n_t=int(n1), **{f"s2_{k}": v for k, v in s2.items()}, **ses)


def report(d):
    n = pd.read_csv("results/checks/ci/acic_noise.csv")
    spread = n.groupby("setting").tau.std()
    g = d.groupby("setting").mean(numeric_only=True)
    s2 = g[[c for c in g if c.startswith("s2_")]].median().rename("median variance (truth 1)")
    ratio = {c: (spread / g[c]).median() for c in g if c.startswith("se_")}
    return s2, pd.Series(ratio, name="median spread / SE (right: 0.9-1.1)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    J = [(s, dr) for dr in range(a.draws) for s in range(1, acic2016.N_SETTINGS + 1)][:a.limit]
    with Pool(a.cpus) as p:
        d = pd.DataFrame(p.map(one, J, chunksize=1))
    out = OUT if a.limit is None else OUT.replace(".csv", "_smoke.csv")
    d.to_csv(out, index=False)
    for x in report(d):
        print(x.round(3).to_string(), "\n")
