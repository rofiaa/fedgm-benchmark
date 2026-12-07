"""Does a richer bias correction shrink ACIC's bias? (docs/fedgm_ci.md step 2; design fixed 2026-12-06, before
the run)

G31: with the outcome surface fixed, the binned_t-corrected FedLW estimate is biased by a median 1.67 noise SDs
on ACIC. Pipeline as in ci_candidates (outcome LASSO, FedLW, 4 matches with replacement, ATT); only the
correction model m0 differs, on the same matches:
  none         no correction
  binned_t     current (main effects + treated-decile thresholds, ridge from per-fold sums, L1)
  bt_int5      binned_t + pairwise products of the 5 selected covariates with the largest FedLW weights
  bt_int10     the same with the top 10 (45 products)
  quad_ridge   FedDSM's quadratic basis on all covariates (main, squares, all products of continuous ones)
  oracle       the true mu0 (floor: what an exact correction gives on these matches)
Data:
  noise  ACIC replication 30, 77 settings, Y = mu_W + N(0, 1) redrawn 20 times (draws 0-19 = ci_noise.py's)
  acic   ACIC replications 30-39 as generated (770 datasets; step 1's)
Reading rule: (noise) per dataset |mean over draws - truth| / SD over draws, median and quartiles per model,
and the median ratio to binned_t's |bias|; (acic) RMSE and mean error, paired z of squared errors against
binned_t. A model is adopted if it lowers the median |bias| / SD by >= 25% and the ACIC RMSE (z < -2), and is
not worse on IST / IHDP (to be checked before adoption).
Also recorded: the treated-mean score error mean_t(m0 - mu0) and its matched-control counterpart, whose
difference is the correction's contribution to the bias.

    python -m experiments.checks.ba_interactions [--cpus N] [--limit N]   # -> results/checks/ba_interactions.csv
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.checks.ci_noise import REP
from experiments.configs.prog_e2e_common import FIX, _dataset_seed
from src.dgps import acic2016
from src.estimators import fedgm_select
from src.estimators.prognostic_private import control_score_private

OUT = "results/checks/ba_interactions.csv"
R_NOISE = 20
MODELS = ("none", "binned_t", "bt_int5", "bt_int10", "quad_ridge", "oracle")


def jobs():
    return ([("noise", s, REP, d) for d in range(R_NOISE) for s in range(1, acic2016.N_SETTINGS + 1)]
            + [("acic", s, r, -1) for r in range(30, 40) for s in range(1, acic2016.N_SETTINGS + 1)])


def data(fam, setting, rep, draw):
    df = acic2016.load(rep, setting, target="ATT", with_truth=True)
    if fam == "noise":
        W = df.W.to_numpy(int)
        mu = np.where(W == 1, df.attrs["mu1"], df.attrs["mu0"])
        rng = np.random.default_rng(np.random.SeedSequence([setting, rep, draw, 20261206]))
        df["Y"] = mu + rng.normal(0.0, 1.0, len(df))
    return df


def one(job):
    warnings.filterwarnings("ignore")
    fam, setting, rep, draw = job
    df = data(*job)
    seed = _dataset_seed(df)
    out = fedgm_select.estimate_multi(df, ["FedLW"], select="outcome", rule="1se", prognostic=False,
                                      empty="all", ba_models=(), seed=seed, lasso_weights=True, se=False,
                                      target="ATT", **FIX)
    xc = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, W, Y, H = df[xc].to_numpy(float), df.W.to_numpy(int), df.Y.to_numpy(float), df.H.to_numpy(int)
    t, c = W == 1, W == 0
    fold = int(np.random.SeedSequence(seed).generate_state(3)[1])
    uw = out["FedLW"]["unit_weights"].to_numpy()[c]
    tau0 = out["FedLW"]["tau"]
    w = out["FedLW"]["fedgm_w"]
    top = [xc.index(k) for k, _ in sorted(w.items(), key=lambda kv: -kv[1])]
    mu0 = df.attrs["mu0"]
    scores = {"none": np.zeros(len(W)), "oracle": mu0,
              "binned_t": control_score_private(X, Y, W, H, fold, "binned_t")[0],
              "bt_int5": control_score_private(X, Y, W, H, fold, "binned_t", interact=top[:5])[0],
              "bt_int10": control_score_private(X, Y, W, H, fold, "binned_t", interact=top[:10])[0],
              "quad_ridge": control_score_private(X, Y, W, H, fold, "quad_ridge")[0]}
    row = dict(family=fam, setting=setting, rep=rep, draw=draw, tau_true=df.attrs["tau_true"],
               n_t=int(t.sum()), n_selected=len(w))
    for k, m in scores.items():
        adj = m[t].mean() - np.sum(uw * m[c]) / uw.sum()
        e = m - mu0
        row[f"tau_{k}"] = tau0 - adj
        row[f"scoreerr_t_{k}"] = e[t].mean()                       # mean_t (m0 - mu0)
        row[f"scoreerr_c_{k}"] = np.sum(uw * e[c]) / uw.sum()      # matched controls
    return row


def report(d):
    lines = []
    nz = d[d.family == "noise"]
    if len(nz):
        g = nz.groupby("setting")
        res = {}
        for k in MODELS:
            b = (g[f"tau_{k}"].mean() - g.tau_true.first()).abs()
            sd = g[f"tau_{k}"].std()
            res[k] = (b / sd, b)
        base = res["binned_t"][1]
        lines.append(pd.DataFrame({k: {"|bias|/SD q25": v[0].quantile(.25), "median": v[0].median(),
                                       "q75": v[0].quantile(.75), "median |bias|": v[1].median(),
                                       "median |bias| / binned_t's": (v[1] / base).median()}
                                   for k, v in res.items()}).T)
    ac = d[d.family == "acic"]
    if len(ac):
        sq = {k: (ac[f"tau_{k}"] - ac.tau_true) ** 2 for k in MODELS}
        rows = {}
        for k in MODELS:
            diff = sq[k] - sq["binned_t"]
            rows[k] = {"rmse": np.sqrt(sq[k].mean()), "mean err": (ac[f"tau_{k}"] - ac.tau_true).mean(),
                       "z vs binned_t": diff.mean() / (diff.std() / np.sqrt(len(diff))) if k != "binned_t" else 0}
        lines.append(pd.DataFrame(rows).T)
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = OUT if a.limit is None else OUT.replace(".csv", "_smoke.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    J = jobs()
    if a.limit:
        J = J[:a.limit] + J[-a.limit:]
    rows = []
    with Pool(a.cpus) as p:
        for i, r in enumerate(p.imap_unordered(one, J, chunksize=1)):
            rows.append(r)
            if (i + 1) % 200 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        for t in report(d):
            print(t.round(3).to_string(), "\n")
