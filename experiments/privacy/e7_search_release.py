"""E7: membership inference over a whole genetic search, not one round (design fixed 2026-12-06, before the run;
docs/privacy_e7.md).

E6 (G23) scored the balance releases of one round of 100 random weightings: AUROC 0.52-0.56. The full search
runs about 50-80 rounds of 100 weightings, and the weightings it visits are not random: they move toward the
ones that balance the members' data. E7 replays the search itself.

Game and attack exactly as E6 (`e6_balance_release.py`): controls split at random into A, B, C (same split as
E6); treated matched (4 nearest, with replacement) within each part; the release per weighting is computed on A
(members = controls matched in A at least once, non-members = those matched in B); the attacker knows the
treated, the target's record and C, and sums E6's score over every released weighting. Secure aggregation is
assumed (only sums over sites are seen).

Weightings: the cold-start search (fedgm._search, GA_DEFAULTS: 100 per generation, stop after 10 generations
without improvement, at most 100) run on (treated, A) with the objective that matches the release: max |SMD| for
the mean release ("smd"), binned Wasserstein-1 for the decile-share release ("w1"). Every evaluated weighting is
released, in order. AUROC and TPR at 5% FPR after 1 weighting, 1, 5, 10, 20 and 52 rounds (52 = the median full
search on ACIC) and after the whole search.

Data: E6's (IST single_arm reps 350-359, IST 50 treated reps 350-379, IHDP 0-9, ACIC 10 settings, replication
30) plus the two Pareto cells of the 2x2 data (reps 0-9). Matching on the outcome-LASSO covariates.
Reading rule: the method's membership risk is the AUROC after the whole search; the curve over rounds shows how
fast it grows. Compared with no search (1 weighting) and with E6's one round. A lower bound: one attack.

    python -m experiments.privacy.e7_search_release [--cpus N] [--limit N]   # -> results/privacy/e7_search_release.csv
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.privacy.e6_balance_release import M, features, matched, would_match
from src.estimators import fedgm, fedgm_select

OUT = "results/privacy/e7_search_release.csv"
ROUNDS = (1, 5, 10, 20, 52)
OBJ = {"smd": "max_smd", "w1": "w1_binned"}


def search_path(Xt, A, kind, seed):
    """Every weighting the cold-start search evaluates on (Xt, A), in order; and its generations."""
    den = fedgm.pooled_sd(Xt, A)
    score = fedgm._objective(OBJ[kind], Xt, A, den, "pooled", None, seed)
    path = []

    def fit(g):
        w = 10.0 ** g
        path.append(w)
        return score(fedgm.assign(fedgm.distances(Xt, A, w), M, None).ravel())
    _, _, gens, _ = fedgm._search(fit, Xt.shape[1], np.random.default_rng(seed), **fedgm.GA_DEFAULTS)
    return path, gens


def _scenario(group, name):
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att, tail2x2
    mod = dict(ist=fedgm_ps_prog, ihdp=ihdp_att, acic=feddsm_acic_att, tail=tail2x2)[group]
    return next(s for s in mod.SCENARIOS if s.name == name)


def one(job):
    warnings.filterwarnings("ignore")
    fam, (group, name), rep = job                  # scenarios are rebuilt here: they do not pickle
    sc = _scenario(group, name)
    df = sc.generate(rep)
    rng = np.random.default_rng([rep, 20261204])                     # E6's split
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
    rows = []
    for kind in ("smd", "w1"):
        path, gens = search_path(Xt, A, kind, [rep, 20261206])
        marks = {1: "1 weighting", **{100 * r: f"{r} rounds" for r in ROUNDS if 100 * r < len(path)},
                 len(path): "whole search"}
        fA, fB, fC = (features(Z, Xt, kind) for Z in (A, B, C))
        sA, sB = np.zeros(len(A)), np.zeros(len(B))
        hitA, hitB = np.zeros(len(A), bool), np.zeros(len(B), bool)
        for e, w in enumerate(path):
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
            if e + 1 in marks:
                y = np.r_[np.ones(hitA.sum()), np.zeros(hitB.sum())]
                v = np.r_[sA[hitA], sB[hitB]]
                thr = np.quantile(sB[hitB], 0.95, method="higher")
                rows.append(dict(family=fam, scenario=sc.name, rep=rep, release=kind, mark=marks[e + 1],
                                 weightings=e + 1, generations=gens, p=len(s), numbers=fA.shape[1], n_t=len(Xt),
                                 members=int(hitA.sum()), auroc=roc_auc_score(y, v),
                                 tpr_at_5fpr=float((sA[hitA] > thr).mean())))
    return rows


def jobs():
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att, tail2x2
    j = [("IST", ("ist", fedgm_ps_prog.SCENARIOS[0].name), r) for r in range(350, 360)]
    j += [("IST, 50 treated", ("ist", fedgm_ps_prog.SCENARIOS[1].name), r) for r in range(350, 380)]
    j += [("IHDP", ("ihdp", ihdp_att.SCENARIOS[0].name), r) for r in range(10)]
    j += [("ACIC", ("acic", s.name), 30) for s in feddsm_acic_att.SCENARIOS[::8]]
    j += [("2x2 " + s.name, ("tail", s.name), r) for s in tail2x2.SCENARIOS if s.name.startswith("pareto")
          for r in range(10)]
    return j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    J = jobs()[:a.limit]
    out = OUT if a.limit is None else OUT.replace(".csv", "_smoke.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    with Pool(a.cpus) as p:
        for r in p.imap_unordered(one, J, chunksize=1):
            rows += r
            pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    order = ["1 weighting"] + [f"{r} rounds" for r in ROUNDS] + ["whole search"]
    with pd.option_context("display.width", 250):
        print(d.groupby(["family", "release", "mark"]).auroc.mean().unstack("mark")
              .reindex(columns=[o for o in order if o in set(d.mark)]).round(3).to_string())
