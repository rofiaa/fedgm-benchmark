"""E4 (check): small cells in the two-way tables that the `binned_t` L1 release contains.

The release is, per fold and summed over sites, F'F, F'y and y'y with F = [scaled X,
threshold indicators kept by the k-rule, 1]. F'F holds, for every pair of indicator
columns (kept thresholds, binary covariates), the joint count; with the 1D counts and the
fold size, inclusion-exclusion gives every two-way table between the discretised
covariates exactly. The k-rule bounds only the 1D bins (>= 10 controls per fold).

This counts, per dataset, the share of controls that are alone (or one of two) in some
cell of some two-way table of their fold: what an attacker learns exactly from the counts
alone. It does not cover F'y (y sums are released only per 1D indicator, not per cell) or
reconstruction from all tables jointly.

    python -m experiments.privacy.e4_bt_pairwise   # -> results/privacy/e4_bt_pairwise.csv
"""

import os

import numpy as np
import pandas as pd

from src.estimators.prognostic_private import (bin_columns, k_rule_columns, public_info)
from src.estimators.prognostic import fold_labels


def discretised(X, W, H, seed, folds=5):
    """Per-control discrete codes, one column per covariate the release discretises:
    continuous columns -> bin between kept thresholds; binary columns -> their value."""
    pub = public_info(X, W, Y=np.zeros(len(W)))
    T, owner = bin_columns(X, pub)
    fold = fold_labels(W, H, 0, seed, folds)
    keep = k_rule_columns(T, owner, fold, W == 0) if T.shape[1] else np.array([], int)
    codes = []
    for j in np.unique(owner[keep]) if len(keep) else []:
        cols = keep[owner[keep] == j]
        codes.append(T[:, cols].sum(1))                      # number of kept thresholds below
    for j in range(X.shape[1]):
        if j not in pub["cont"] and len(np.unique(X[:, j])) == 2:
            codes.append((X[:, j] == X[:, j].max()).astype(float))
    return (np.column_stack(codes) if codes else np.zeros((len(W), 0))), fold, len(keep)


def pairwise_exposure(C, fold, ctrl):
    n = ctrl.sum()
    alone = np.zeros(len(fold), bool)
    pair = np.zeros(len(fold), bool)
    q = C.shape[1]
    for f in np.unique(fold[ctrl]):
        r = np.flatnonzero(ctrl & (fold == f))
        Cf = C[r].astype(np.int64)
        for a in range(q):
            for b in range(a + 1, q):
                key = Cf[:, a] * 1000 + Cf[:, b]
                u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
                alone[r[cnt[inv] == 1]] = True
                pair[r[cnt[inv] == 2]] = True
    return alone[ctrl].mean(), (pair & ~alone)[ctrl].mean(), n


def run(fam, scenarios, reps, gen):
    rows = []
    for s in scenarios:
        for rep in reps:
            df = gen(s, rep)
            X = df[[c for c in df if c[0] == "X" and c[1:].isdigit()]].to_numpy(float)
            W, H = df.W.to_numpy(), df.H.to_numpy()
            C, fold, n_thr = discretised(X, W, H, seed=rep)
            a, p, n = pairwise_exposure(C, fold, W == 0)
            rows.append(dict(family=fam, scenario=s.name, rep=rep, n_controls=n,
                             n_codes=C.shape[1], n_thresholds=n_thr,
                             alone_2way=a, pair_2way=p))
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att

    def g(s, rep):
        return s.generate(rep)
    rows = run("ihdp", ihdp_att.SCENARIOS, range(0, 5), g)
    rows += run("ist", fedgm_ps_prog.SCENARIOS, range(350, 353), g)
    rows += run("acic", feddsm_acic_att.SCENARIOS[::8], [30], g)
    out = pd.DataFrame(rows)
    os.makedirs("results/privacy", exist_ok=True)
    out.to_csv("results/privacy/e4_bt_pairwise.csv", index=False)
    print(out.groupby(["family", "scenario"])[["n_controls", "n_codes", "alone_2way",
                                              "pair_2way"]].mean().round(3))
