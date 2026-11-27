"""E5: membership inference against the `binned_t` prognostic-score release, two versions.

Design (docs/prognostic_privacy.md, "E5"; fixed 2026-11-26 before the run):
- Game: the controls are split at random into members (the site data) and non-members
  (same population, not in the data). Treated rows are public. The release is computed on
  the members only; the attacker holds a target's full record (x, y) and must say whether
  it is a member.
- Release A, full sums (today's L1): per fold, F'F, F'y, y'y summed over sites. Attack
  (from F'F alone): the two-way tables between the discretised covariates (E4). For each
  fold, s_f(x) = sum over covariate pairs of log c_f(cell of x) - log(n_f p_a p_b), with
  p_a, p_b the fold's own 1D shares (likelihood ratio of a member's count 1 + Bin vs a
  non-member's Bin, independent-margins null). c = 0 in any pair: x cannot be in fold f.
  s(x) = max over folds.
- Release B, coefficients only (fix option 1: the ridge solve in secure computation): the
  cross-fitted coefficients beta_-f (sites need them for their controls' scores) and the
  all-controls beta. Attacks: B1 = -(y - F beta)^2 (loss attack); B2 = max_f
  [(y - F beta_-f)^2 - (y - F beta)^2] (a member's own fold-out model fits it worse).
  B3 = max_f gap_f - mean of the other gaps (added before the full run, after the smoke
  test showed B2 below 0.5: the other four fold-out models contain the member).
- Metrics: AUROC, TPR at FPR 1% and 0.1% (threshold from non-members), share of
  non-members excluded with certainty (A only).
Utility is the same for A and B (same coefficients), so B's cost is the secure solve only.

    python -m experiments.privacy.e5_bt_membership   # -> results/privacy/e5_bt_membership.csv
"""

import os

import numpy as np
import pandas as pd

from src.estimators.prognostic import fold_labels
from src.estimators.prognostic_private import (LAMBDAS, _ridge_path, _y_transform,
                                               bin_columns, k_rule_columns, public_info,
                                               scale)
from src.privacy.mia import roc_metrics

FOLDS = 5


def setup(X, Y, W, H, mem, seed):
    """Features, codes and folds as the member dataset's release would build them.
    mem: boolean over rows, True for treated and member controls."""
    pub = public_info(X[mem], W[mem], Y[mem])
    Z = scale(X, pub)
    T, owner = bin_columns(X, pub)
    fold = np.full(len(W), -1)
    fold[mem] = fold_labels(W[mem], H[mem], 0, seed, FOLDS)
    ctrl_m = mem & (W == 0)
    keep = k_rule_columns(T[mem], owner, fold[mem], (W == 0)[mem]) if T.shape[1] else []
    keep = np.asarray(keep, int)
    F = np.column_stack([Z, T[:, keep], np.ones(len(W))])
    codes = [T[:, keep[owner[keep] == j]].sum(1) for j in np.unique(owner[keep])] \
        if len(keep) else []
    for j in range(X.shape[1]):
        if j not in pub["cont"] and len(np.unique(X[mem & (W == 1), j])) == 2:
            codes.append((X[:, j] == X[:, j].max()).astype(float))
    C = np.column_stack(codes).astype(np.int64)
    y, _ = _y_transform(Y, pub, "L1")
    return F, C, fold, ctrl_m, y


def attack_tables(C, fold, ctrl_m, targets):
    q = C.shape[1]
    best = np.full(len(targets), -np.inf)
    for f in range(FOLDS):
        r = ctrl_m & (fold == f)
        n = r.sum()
        s = np.zeros(len(targets))
        marg = []
        for a in range(q):
            u, cnt = np.unique(C[r, a], return_counts=True)
            d = dict(zip(u, cnt))
            marg.append(np.array([d.get(v, 0) for v in C[targets, a]], float) / n)
        for a in range(q):
            for b in range(a + 1, q):
                key = C[:, a] * 100003 + C[:, b]
                u, cnt = np.unique(key[r], return_counts=True)
                idx = np.searchsorted(u, key[targets])
                idx = np.clip(idx, 0, len(u) - 1)
                c = np.where(u[idx] == key[targets], cnt[idx], 0).astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s += np.where(c > 0, np.log(c) - np.log(n * marg[a] * marg[b]), -np.inf)
        best = np.maximum(best, s)
    return best


def attack_coefs(F, y, fold, ctrl_m, targets):
    p = F.shape[1]
    G, g, yy = np.zeros((FOLDS, p, p)), np.zeros((FOLDS, p)), np.zeros(FOLDS)
    for f in range(FOLDS):
        r = ctrl_m & (fold == f)
        G[f], g[f], yy[f] = F[r].T @ F[r], F[r].T @ y[r], y[r] @ y[r]
    Gt, gt = G.sum(0), g.sum(0)
    err, paths = np.zeros(len(LAMBDAS)), []
    for f in range(FOLDS):
        B = _ridge_path(Gt - G[f], gt - g[f], LAMBDAS)
        paths.append(B)
        err += yy[f] - 2 * g[f] @ B + np.sum(B * (G[f] @ B), 0)
    i = int(np.argmin(err))
    beta = _ridge_path(Gt, gt, [LAMBDAS[i]])[:, 0]
    Ft, yt = F[targets], y[targets]
    loss = (yt - Ft @ beta) ** 2
    gaps = np.array([(yt - Ft @ P[:, i]) ** 2 - loss for P in paths])
    # B3: a member's own fold-out model fits it worse, the other four (which contain it
    # with a larger weight) better: the contrast between the largest gap and the rest
    rest = (gaps.sum(0) - gaps.max(0)) / (len(paths) - 1)
    b3 = gaps.max(0) - rest
    return -loss, gaps.max(0), b3, float(LAMBDAS[i])


def one(df, split_seed, data_seed):
    X = df[[c for c in df if c[0] == "X" and c[1:].isdigit()]].to_numpy(float)
    Y, W, H = df.Y.to_numpy(float), df.W.to_numpy(), df.H.to_numpy()
    rng = np.random.default_rng(split_seed)
    ctrl = np.flatnonzero(W == 0)
    inside = rng.permutation(ctrl)[: len(ctrl) // 2]
    mem = W == 1
    mem[inside] = True
    F, C, fold, ctrl_m, y = setup(X, Y, W, H, mem, data_seed)
    members, nonmem = np.flatnonzero(ctrl_m), np.flatnonzero((W == 0) & ~mem)
    targets = np.r_[members, nonmem]
    k = len(members)
    out = dict(n_members=k, n_nonmembers=len(nonmem), p_features=F.shape[1],
               n_codes=C.shape[1])
    sA = attack_tables(C, fold, ctrl_m, targets)
    out["A_certain_nonmember"] = float(np.mean(np.isneginf(sA[k:])))
    sA = np.where(np.isneginf(sA), -1e12, sA)
    out.update({f"A_{m}": v for m, v in roc_metrics(sA[:k], sA[k:]).items()})
    b1, b2, b3, lam = attack_coefs(F, y, fold, ctrl_m, targets)
    out["lambda"] = lam
    out.update({f"B1_{m}": v for m, v in roc_metrics(b1[:k], b1[k:]).items()})
    out.update({f"B2_{m}": v for m, v in roc_metrics(b2[:k], b2[k:]).items()})
    out.update({f"B3_{m}": v for m, v in roc_metrics(b3[:k], b3[k:]).items()})
    # B2 and B3 came out below 0.5 (members score lower): an attacker who calibrates the
    # sign on simulated data uses the negation. Reported as B2n, B3n.
    out.update({f"B2n_{m}": v for m, v in roc_metrics(-b2[:k], -b2[k:]).items()})
    out.update({f"B3n_{m}": v for m, v in roc_metrics(-b3[:k], -b3[k:]).items()})
    return out


if __name__ == "__main__":
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att
    jobs = [("ist", s, r) for s in fedgm_ps_prog.SCENARIOS[:1] for r in (350, 351, 352)]
    jobs += [("ihdp", s, r) for s in ihdp_att.SCENARIOS for r in (0, 1, 2)]
    jobs += [("acic", s, 30) for s in feddsm_acic_att.SCENARIOS[::8]]
    rows = []
    for fam, s, rep in jobs:
        df = s.generate(rep)
        r = dict(family=fam, scenario=s.name, rep=rep, **one(df, split_seed=rep, data_seed=rep))
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("family", "scenario", "rep", "n_members", "p_features", "A_auroc",
                        "A_tpr_at_0.01", "A_tpr_at_0.001", "A_certain_nonmember",
                        "B1_auroc", "B1_tpr_at_0.01", "B2_auroc", "B2_tpr_at_0.01", "B3_auroc", "B3_tpr_at_0.01")},
              flush=True)
    out = pd.DataFrame(rows)
    os.makedirs("results/privacy", exist_ok=True)
    out.to_csv("results/privacy/e5_bt_membership.csv", index=False)
    cols = ["n_members", "p_features", "A_auroc", "A_tpr_at_0.01", "A_tpr_at_0.001",
            "A_certain_nonmember", "B1_auroc", "B1_tpr_at_0.01", "B1_tpr_at_0.001",
            "B2_auroc", "B2_tpr_at_0.01", "B2_tpr_at_0.001",
            "B3_auroc", "B3_tpr_at_0.01", "B3_tpr_at_0.001",
            "B2n_auroc", "B2n_tpr_at_0.01", "B2n_tpr_at_0.001",
            "B3n_auroc", "B3n_tpr_at_0.01", "B3n_tpr_at_0.001"]
    print(out.groupby("family")[cols].agg(["mean", "min", "max"]).T.round(3).to_string())
