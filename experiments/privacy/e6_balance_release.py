"""E6: what the balance objective releases, SMD vs binned 1-D Wasserstein (design fixed
2026-12-04, before the run).

Per candidate weighting, secure aggregation reveals only the sums over all sites of the matched
controls: SMD needs one mean per covariate; binned Wasserstein-1 needs the share below each
treated decile (up to 10 per covariate).

Membership game on the matched controls (the ones at risk). The controls are split at random
into A, B, C. The treated are matched (4 nearest, with replacement) within each part. The release
is computed on A. Members = controls matched in A; non-members = controls matched in B, the same
population by symmetry. The attacker knows the treated, the target's record, and C as a reference.
Score, per weighting: the target's deviation from the reference times the release's, with the
reference covariance, weighted by how often the target would be matched in C. Summed over the
weightings. Weightings: equal weights first, then random log10-uniform on [-2, 2], as the search's
first generation. 1 weighting or 100 (one round).

Data: matching on the outcome-LASSO covariates. IST single_arm reps 350-359, IHDP 0-9, ACIC 10
settings (rep 30). A lower bound: stronger attacks may exist.

    python -m experiments.privacy.e6_balance_release    # -> results/privacy/e6_balance_release.csv
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.estimators import fedgm, fedgm_select

M = 4


def matched(Xt, Xc, w):
    """Times each control is among the M nearest of a treated patient; each treated's M-th distance."""
    D = ((Xt ** 2) @ w)[:, None] + (Xc ** 2) @ w - 2 * (Xt * w) @ Xc.T
    near = np.argpartition(D, M - 1, axis=1)[:, :M]
    return np.bincount(near.ravel(), minlength=len(Xc)), np.take_along_axis(D, near, 1).max(1)


def would_match(Xt, X, w, radius):
    D = ((Xt ** 2) @ w)[:, None] + (X ** 2) @ w - 2 * (Xt * w) @ X.T
    return (D <= radius[:, None]).sum(0)


def features(X, Xt, kind):
    if kind == "smd":
        return X
    out = []
    for j in range(X.shape[1]):
        e = np.unique(np.quantile(Xt[:, j], np.linspace(0, 1, 11)))[:-1]
        out.append(X[:, j][:, None] <= e)
    return np.hstack(out).astype(float)


def one(job):
    warnings.filterwarnings("ignore")
    fam, sc, rep = job
    df = sc.generate(rep)
    rng = np.random.default_rng([rep, 20261204])
    s = fedgm_select.estimate_multi(df, ["FedMaha"], select="outcome", rule="1se", prognostic=False,
                                    empty="all", sigma="pooled_diag", smd_den="pooled", m=M, reuse=None,
                                    seed=rep, target="ATT")["FedMaha"]["selected"]
    X, W = df[s].to_numpy(float), df.W.to_numpy()
    sd = fedgm.pooled_sd(X[W == 1], X[W == 0])
    X = X / np.where(sd > 1e-12, sd, 1.0)
    Xt, Xc = X[W == 1], X[W == 0]
    A, B, C = (Xc[i] for i in np.array_split(rng.permutation(len(Xc)), 3))
    if min(map(len, (A, B, C))) <= M:
        return []
    ws = [np.ones(len(s))] + [10 ** rng.uniform(-2, 2, len(s)) for _ in range(99)]
    rows = []
    for kind in ("smd", "w1"):
        fA, fB, fC = (features(Z, Xt, kind) for Z in (A, B, C))
        sA, sB = np.zeros(len(A)), np.zeros(len(B))
        hitA, hitB = np.zeros(len(A), bool), np.zeros(len(B), bool)
        for e, w in enumerate(ws):
            kA, _ = matched(Xt, A, w)
            kB, _ = matched(Xt, B, w)
            kC, rad = matched(Xt, C, w)
            rel, mu = kA @ fA / kA.sum(), kC @ fC / kC.sum()
            Z = fC - mu
            S = (Z * kC[:, None]).T @ Z / kC.sum()
            P = np.linalg.pinv(S + 0.05 * np.trace(S) / len(S) * np.eye(len(S)))
            d = P @ (rel - mu)
            sA += would_match(Xt, A, w, rad) * ((fA - mu) @ d)
            sB += would_match(Xt, B, w, rad) * ((fB - mu) @ d)
            hitA |= kA > 0
            hitB |= kB > 0
            if e + 1 in (1, 100):
                y = np.r_[np.ones(hitA.sum()), np.zeros(hitB.sum())]
                v = np.r_[sA[hitA], sB[hitB]]
                thr = np.quantile(sB[hitB], 0.95, method="higher")
                rows.append(dict(family=fam, scenario=sc.name, rep=rep, release=kind, weightings=e + 1,
                                 p=len(s), numbers=fA.shape[1], n_t=len(Xt), members=int(hitA.sum()),
                                 auroc=roc_auc_score(y, v), tpr_at_5fpr=float((sA[hitA] > thr).mean())))
    return rows


if __name__ == "__main__":
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att
    jobs = [("IST", fedgm_ps_prog.SCENARIOS[0], r) for r in range(350, 360)]
    jobs += [("IST, 50 treated", fedgm_ps_prog.SCENARIOS[1], r) for r in range(350, 380)]   # added after the first run
    jobs += [("IHDP", ihdp_att.SCENARIOS[0], r) for r in range(10)]
    jobs += [("ACIC", s, 30) for s in feddsm_acic_att.SCENARIOS[::8]]
    rows = [x for j in jobs for x in one(j)]
    d = pd.DataFrame(rows)
    d.to_csv("results/privacy/e6_balance_release.csv", index=False)
    print(d.groupby(["family", "release", "weightings"])[["p", "numbers", "n_t", "members", "auroc",
                                                          "tpr_at_5fpr"]].mean().round(3).to_string())
