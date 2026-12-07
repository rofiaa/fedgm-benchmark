"""Confidence intervals for the no-search pipeline: which variance, and is a bias allowance needed?
(design fixed 2026-12-05, before the run; docs/fedgm_ci.md)

Diagnosis that prompted it (results/checks/tails_se, FedLW): on ACIC the spread of the estimate within a
setting is 1.12x the proposed SE (se_prop) and the estimate is biased by about +0.35 SE on average; IST is
fine; IHDP's SEs are too large. Pipeline: outcome LASSO among controls (1-SE), FedLW (no search), 4 matches
with replacement, binned_t correction (cross-fitted for controls), ATT.

Variance candidates (r = Y - m0, K = times a control is used, M = 4), all over n_t^2:
  prop, pop, cond   the current formulas (src/estimators/match_se.py)
  lin               Otsu-Rai linearisation: sum_t (r_t - mean_t r)^2 + sum_c (K/M)^2 (r_c - mean_K r)^2
  boot_fixed        bootstrap within site and arm (B = 200), matches and m0 fixed:
                    tau* = mean over treated copies of r - sum over control copies K r / sum K
  boot_refit        the same with m0 refitted on every bootstrap sample (adds the outcome model's variance)
Bias allowance ingredients: the estimate with the other private correction (quad_ridge) and without any
correction; candidate interval tau +- (1.96 se + |tau_binned_t - tau_quad_ridge|).

Data: ACIC reps 30-39 (77 settings, 770 datasets), IHDP 0-99, IST single_arm 350-449 (235 and 50 treated).
Reading rule: an interval is usable if its coverage is 92-98% in every family. Also reported: coverage
after removing each ACIC setting's mean error (variance part only), and within-setting SD / median SE.

    python -m experiments.checks.ci_candidates FAMILY [--cpus N]   # -> results/checks/ci/FAMILY.csv
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.checks.regression_only import _scenarios
from experiments.configs.prog_e2e_common import FIX, _dataset_seed
from src.estimators import fedgm, fedgm_select
from src.estimators.match_se import att_standard_errors
from src.estimators.prognostic_private import control_score_private

OUT, M, B = "results/checks/ci", 4, 200
REPS = {"acic": range(30, 40), "ihdp": range(100), "ist": range(350, 450)}


def jobs(fam):
    return [(fam, s.name, r) for s in _scenarios(fam)[1] for r in REPS[fam]]


def one(job):
    warnings.filterwarnings("ignore")
    fam, name, rep = job
    df = next(s for s in _scenarios(fam)[1] if s.name == name).generate(rep)
    return dict(family=fam, scenario=name, rep=rep, **evaluate(df))


def evaluate(df):
    """Estimate, SE candidates and bias-allowance ingredients on one dataset (truth in df.attrs)."""
    seed = _dataset_seed(df)
    out = fedgm_select.estimate_multi(df, ["FedLW"], select="outcome", rule="1se", prognostic=False,
                                      empty="all", ba_models=("binned_t", "quad_ridge"), seed=seed,
                                      lasso_weights=True, se=True, target="ATT", **FIX)
    xc = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, W, Y, H = df[xc].to_numpy(float), df.W.to_numpy(int), df.Y.to_numpy(float), df.H.to_numpy(int)
    fold = int(np.random.SeedSequence(seed).generate_state(3)[1])
    t, c = W == 1, W == 0
    m0, _ = control_score_private(X, Y, W, H, fold, "binned_t", level="L1")
    Zs = df[out["FedLW"]["selected"]].to_numpy(float)
    S, _ = fedgm.normaliser(Zs[t], Zs[c], "pooled_diag")
    w = np.array(list(out["FedLW"]["fedgm_w"].values()))
    idx = fedgm.assign(fedgm.distances(Zs[t] @ S, Zs[c] @ S, w), M, None)
    K = np.bincount(idx.ravel(), minlength=c.sum()).astype(float)
    r = Y - m0
    rt, rc = r[t], r[c]
    tau = rt.mean() - np.sum(K * rc) / K.sum()
    ref = out["FedLW-BA@binned_t"]
    assert abs(tau - ref["tau"]) < 1e-8, (tau, ref["tau"])
    n1 = t.sum()
    V = Zs @ S * np.sqrt(w)
    se = att_standard_errors(V[t], V[c], idx, rt, rc, Y[c])
    rk = np.sum(K * rc) / K.sum()
    se["se_lin"] = np.sqrt(np.sum((rt - rt.mean()) ** 2) + np.sum((K / M) ** 2 * (rc - rk) ** 2)) / n1

    # bootstrap within site and arm; control copies carry their original K
    rng = np.random.default_rng([seed % 2**32, 20261205])
    strata = [np.flatnonzero((H == h) & (W == a)) for h in np.unique(H) for a in (0, 1)]
    strata = [s for s in strata if len(s)]
    pos_c = np.full(len(W), -1)
    pos_c[c] = np.arange(c.sum())
    fixed, refit = [], []
    for _ in range(B):
        bi = np.concatenate([rng.choice(s, len(s)) for s in strata])
        tb, cb = bi[W[bi] == 1], bi[W[bi] == 0]
        kb = K[pos_c[cb]]
        fixed.append(r[tb].mean() - np.sum(kb * r[cb]) / kb.sum())
        mb, _ = control_score_private(X[bi], Y[bi], W[bi], H[bi], fold, "binned_t", level="L1")
        rb = Y[bi] - mb
        isc = W[bi] == 0
        refit.append(rb[~isc].mean() - np.sum(kb * rb[isc]) / kb.sum())
    se["se_boot_fixed"], se["se_boot_refit"] = np.std(fixed, ddof=1), np.std(refit, ddof=1)
    return dict(tau_true=df.attrs["tau_true"], n_t=int(n1),
                tau=tau, tau_qr=out["FedLW-BA@quad_ridge"]["tau"], tau_noba=out["FedLW"]["tau"],
                boot_refit_mean=float(np.mean(refit)), **se)


def report(d):
    d = d.assign(err=d.tau - d.tau_true, allow=(d.tau - d.tau_qr).abs())
    ses = [c for c in d if c.startswith("se_")]
    rows = []
    for (fam, sc), g in d.groupby(["family", d.scenario.where(d.family != "acic", "all")]):
        row = dict(data=f"{fam}:{sc}", n=len(g), bias=g.err.mean(), sd=g.err.std(),
                   mean_allow=g.allow.mean())
        centred = g.err - g.groupby("scenario").err.transform("mean") if fam == "acic" else None
        for s in ses:
            k = s[3:]
            row[f"cov_{k}"] = (g.err.abs() <= 1.96 * g[s]).mean()
            row[f"covA_{k}"] = (g.err.abs() <= 1.96 * g[s] + g.allow).mean()
            if centred is not None:
                row[f"covC_{k}"] = (centred.abs() * np.sqrt(10 / 9) <= 1.96 * g[s]).mean()
            row[f"sd/se_{k}"] = (np.sqrt(g.groupby("scenario").err.var().mean()) if fam == "acic"
                                 else g.err.std()) / g[s].median()
        rows.append(row)
    return pd.DataFrame(rows).set_index("data").T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fam", choices=list(REPS))
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    with Pool(a.cpus) as p:
        d = pd.DataFrame(p.imap_unordered(one, jobs(a.fam)[:a.limit], chunksize=1))
    os.makedirs(OUT, exist_ok=True)
    if a.limit is None:
        d.to_csv(os.path.join(OUT, f"{a.fam}.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(report(d).round(3).to_string())
