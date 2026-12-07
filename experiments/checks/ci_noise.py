"""ACIC with the noise redrawn only: is the variance of the interval candidates the right size once
per-dataset bias is held fixed? (design fixed 2026-12-05, before the run; docs/fedgm_ci.md, step 1b)

Why: step 1 (ci_candidates.py, G30) could not separate variance from bias on ACIC, because dgp_2016 draws a
new outcome surface and treatment model in every replication. Here the surface is held fixed.

Data: ACIC replication 30 of each of the 77 settings (the step-1 datasets' first replication). Covariates,
sites, treatment and the noiseless outcomes mu0, mu1 are kept; Y = mu_W + N(0, 1), redrawn R = 40 times
(dgp_2016's own noise: y = rnorm(mu, RSP_SIGMA_Y), residual SD 0.99-1.00 in every setting checked, unrelated
to mu). Truth: the sample ATT from mu (fixed across draws). Each draw runs the whole pipeline
(ci_candidates.evaluate: outcome LASSO, FedLW, 4 matches, binned_t correction, six SE candidates, B = 200).

Reading rule (fixed now). Per dataset d: mean_d and SD_d of tau-hat over the draws; centred error
e = (tau-hat - mean_d) * sqrt(R / (R - 1)); bias_d = mean_d - truth.
  1. Variance: for each candidate, SD(e / se) pooled over all draws and the coverage of e by 1.96 se.
     Right size: SD(e / se) in 0.9-1.1 and coverage 93-97%.
  2. Bias: distribution of |bias_d| / SD_d over datasets; coverage around the truth with and without the
     allowance |tau(binned_t) - tau(quad_ridge)|, as in step 1; Spearman between the dataset's mean allowance
     and |bias_d| (does the allowance track the bias?).

    python -m experiments.checks.ci_noise [--cpus N] [--limit N]   # -> results/checks/ci/acic_noise.csv
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.checks.ci_candidates import evaluate
from src.dgps import acic2016

OUT = "results/checks/ci/acic_noise.csv"
REP, R = 30, 40


def jobs():
    return [(s, d) for d in range(R) for s in range(1, acic2016.N_SETTINGS + 1)]


def one(job):
    warnings.filterwarnings("ignore")
    setting, draw = job
    df = acic2016.load(REP, setting, target="ATT", with_truth=True)
    W = df.W.to_numpy(int)
    mu = np.where(W == 1, df.attrs["mu1"], df.attrs["mu0"])
    rng = np.random.default_rng(np.random.SeedSequence([setting, REP, draw, 20261206]))
    df["Y"] = mu + rng.normal(0.0, 1.0, len(df))
    return dict(setting=setting, draw=draw, **evaluate(df))


def report(d):
    ses = [c for c in d if c.startswith("se_")]
    g = d.groupby("setting").tau
    d = d.assign(mean_d=g.transform("mean"), sd_d=g.transform("std"),
                 n_d=g.transform("size"), allow=(d.tau - d.tau_qr).abs())
    e = (d.tau - d.mean_d) * np.sqrt(d.n_d / (d.n_d - 1))
    err = d.tau - d.tau_true
    rows = {}
    for s in ses:
        rows[s[3:]] = {"sd(e/se)": (e / d[s]).std(), "cov_centred": (e.abs() <= 1.96 * d[s]).mean(),
                       "cov_truth": (err.abs() <= 1.96 * d[s]).mean(),
                       "covA_truth": (err.abs() <= 1.96 * d[s] + d.allow).mean(),
                       "sd_d/mean se": (d.sd_d / d.groupby("setting")[s].transform("mean")).groupby(
                           d.setting).first().median()}
    per = d.groupby("setting").agg(bias=("mean_d", "first"), truth=("tau_true", "first"), sd=("sd_d", "first"),
                                   allow=("allow", "mean"))
    per["abs_bias_sd"] = (per.bias - per.truth).abs() / per.sd
    bias = dict(n_settings=len(per), draws=len(d),
                abs_bias_sd_quartiles=per.abs_bias_sd.quantile([.25, .5, .75]).round(2).tolist(),
                share_abs_bias_gt_1sd=(per.abs_bias_sd > 1).mean(),
                spearman_allow_absbias=per.allow.corr((per.bias - per.truth).abs(), method="spearman"),
                mean_allow_over_mean_absbias=per.allow.mean() / (per.bias - per.truth).abs().mean())
    return pd.DataFrame(rows).T, bias


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = OUT if a.limit is None else OUT.replace(".csv", "_smoke.csv")
    rows = []
    with Pool(a.cpus) as p:
        for i, r in enumerate(p.imap_unordered(one, jobs()[:a.limit], chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    t, b = report(d)
    with pd.option_context("display.width", 200):
        print(t.round(3).to_string())
    print(b)
