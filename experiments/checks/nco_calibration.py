"""Negative-control-outcome (NCO) calibration after matching (design fixed 2026-12-05, before the run).

Question: should FLAT-WHITE's NCO calibration step (Tong et al., npj Health Systems 2026, Stage C;
Schuemie et al. 2014/2018) be added after Fed-GenMatch on POG, as a debiasing step or as a check?

Method under test. The matches are made once, for the main outcome Y (outcome LASSO among controls,
1-SE, pooled-SD scaling, FedLW = LASSO-slope distance weights, no search; 4 matches with replacement,
ATT). The same matches give an ATT for each of L negative controls N_l (true effect 0), with or
without the bias correction (binned_t, refit per outcome), SE = se_prop. Empirical null: tau_l ~
N(b, sigma^2 + se_l^2), fitted by maximum likelihood. Calibrated estimate tau_0 - b, SE
sqrt(se_0^2 + sigma^2) (FLAT-WHITE's formula). "Flag" = |b| > 1.96 se(b), the check's alarm.

Data: 20 Normal covariates, a hidden Normal U; about 235 treated and 2,000 controls; sites H in 0..3.
  treatment logit  0.4 (X1 + ... + X6) + gamma U          (X1-X4 confounders, X5-X6 treatment only)
  Y   = 0.5 (X1 + X2 + X3 + X4 + X7 + X8) + 0.5 U + W + e  (true ATT 1)
  N_l = sum_j a_lj X_j + beta_l U + e_l,  a_lj = 0.5 Uniform(0.5, 1.5) on the scenario's covariates
Scenarios:
  none   gamma = 0 (no hidden confounding); beta_l ~ U(0, 1); N on Y's covariates
  exch   gamma = 0.8; beta_l ~ U(0, 1) (mean 0.5 = Y's); N on Y's covariates: the favourable case
  weak   gamma = 0.8; beta_l ~ U(0, 0.5): negative controls less sensitive to U than Y
  other  gamma = 0.8; beta_l ~ U(0, 1); N on X5, X6, X9, X10: confounders of N that Y's selection
         drops, so the matches leave them unbalanced
L = 20 (all) and L = 5 (the first five). 200 datasets per scenario.
Reading: calibration helps as debiasing if it lowers RMSE and brings coverage near 0.95 in exch,
without hurting none; "weak" and "other" show what a broken exchangeability assumption costs.

    python -m experiments.checks.nco_calibration    # -> results/checks/nco_calibration.csv
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from src.dgps.longtail import _intercept
from src.estimators import fedgm, fedgm_select
from src.estimators.match_se import att_standard_errors
from src.estimators.prognostic_private import control_score_private

P, NC, NT, L, M = 20, 2000, 235, 20, 4
SCEN = {"none": (0.0, 1.0, [0, 1, 2, 3, 6, 7]), "exch": (0.8, 1.0, [0, 1, 2, 3, 6, 7]),
        "weak": (0.8, 0.5, [0, 1, 2, 3, 6, 7]), "other": (0.8, 1.0, [4, 5, 8, 9])}
KW = dict(select="outcome", rule="1se", prognostic=False, empty="all", sigma="pooled_diag",
          smd_den="pooled", m=M, reuse=None, lasso_weights=True, ba_models=("binned_t",),
          target="ATT")


def generate(scen, seed):
    gamma, bmax, ncov = SCEN[scen]
    rng = np.random.default_rng([seed, list(SCEN).index(scen), 20261205])
    n = NC + NT
    X, U = rng.standard_normal((n, P)), rng.standard_normal(n)
    s = 0.4 * X[:, :6].sum(1) + gamma * U
    W = (rng.random(n) < expit(_intercept(s, NT / n) + s)).astype(int)
    df = pd.DataFrame(X, columns=[f"X{j + 1}" for j in range(P)])
    df["H"], df["W"] = rng.integers(0, 4, n), W
    df["Y"] = 0.5 * X[:, [0, 1, 2, 3, 6, 7]].sum(1) + 0.5 * U + W + rng.standard_normal(n)
    a = 0.5 * rng.uniform(0.5, 1.5, (L, len(ncov)))
    beta = rng.uniform(0, bmax, L)
    N = X[:, ncov] @ a.T + U[:, None] * beta + rng.standard_normal((n, L))
    return df, N


def empirical_null(tau, se):
    """ML fit of tau_l ~ N(b, sigma^2 + se_l^2): (b, sigma, se of b)."""
    def nll(p):
        v = np.exp(2 * p[1]) + se ** 2
        return 0.5 * np.sum(np.log(v) + (tau - p[0]) ** 2 / v)
    r = minimize(nll, [tau.mean(), np.log(tau.std() + 1e-3)], method="Nelder-Mead",
                 options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
    b, sig = r.x[0], np.exp(r.x[1])
    return b, sig, 1 / np.sqrt(np.sum(1 / (sig ** 2 + se ** 2)))


def one(job):
    warnings.filterwarnings("ignore")
    scen, seed = job
    df, N = generate(scen, seed)
    o = fedgm_select.estimate_multi(df, ["FedLW"], seed=seed, se=True, **KW)
    ref = o["FedLW-BA@binned_t"]
    _, s_fold, _ = np.random.SeedSequence(seed).generate_state(3)
    x_cols = [f"X{j + 1}" for j in range(P)]
    X, W, H = df[x_cols].to_numpy(float), df.W.to_numpy(), df.H.to_numpy()
    t = W == 1
    Zm = df[o["FedLW"]["selected"]].to_numpy(float)
    S, _ = fedgm.normaliser(Zm[t], Zm[~t], "pooled_diag")
    w = np.array(list(o["FedLW"]["fedgm_w"].values()))
    idx = fedgm.assign(fedgm.distances(Zm[t] @ S, Zm[~t] @ S, w), M, None)
    V = Zm @ S * np.sqrt(w)
    est = {}
    for name, y in [("Y", df.Y.to_numpy())] + [(f"N{l + 1}", N[:, l]) for l in range(L)]:
        for ba in (False, True):
            m = control_score_private(X, y, W, H, int(s_fold), "binned_t", level="L1")[0] if ba \
                else np.zeros(len(y))
            r = y - m
            tau = float(np.mean(r[t] - r[~t][idx].mean(1)))
            se = att_standard_errors(V[t], V[~t], idx, r[t], r[~t], y[~t])["se_prop"]
            est[name, ba] = (tau, se)
    assert abs(est["Y", True][0] - ref["tau"]) < 1e-8 and abs(est["Y", True][1] - ref["se_prop"]) < 1e-8
    rows = []
    for ba in (False, True):
        t0, s0 = est["Y", ba]
        rows.append(dict(scenario=scen, seed=seed, ba=ba, method="uncalibrated", n_nco=0, err=t0 - 1,
                         se=s0, b=np.nan, sigma=np.nan, flag=np.nan, p=len(o["FedLW"]["selected"])))
        for k in (L, 5):
            tl = np.array([est[f"N{l + 1}", ba][0] for l in range(k)])
            sl = np.array([est[f"N{l + 1}", ba][1] for l in range(k)])
            b, sig, seb = empirical_null(tl, sl)
            rows.append(dict(scenario=scen, seed=seed, ba=ba, method="calibrated", n_nco=k,
                             err=t0 - b - 1, se=np.sqrt(s0 ** 2 + sig ** 2), b=b, sigma=sig,
                             flag=float(abs(b) > 1.96 * seb), p=len(o["FedLW"]["selected"])))
    return rows


if __name__ == "__main__":
    jobs = [(s, r) for s in SCEN for r in range(200)]
    with Pool(7) as pool:
        d = pd.DataFrame([x for r in pool.imap_unordered(one, jobs, chunksize=4) for x in r])
    d.to_csv("results/checks/nco_calibration.csv", index=False)
    d["cover"] = (d.err.abs() <= 1.96 * d.se).astype(float)
    d["width"] = 2 * 1.96 * d.se
    g = d.groupby(["scenario", "ba", "method", "n_nco"], sort=False)
    t = g.agg(bias=("err", "mean"), rmse=("err", lambda v: np.sqrt(np.mean(v ** 2))),
              coverage=("cover", "mean"), width=("width", "mean"), b=("b", "mean"),
              sigma=("sigma", "mean"), flag=("flag", "mean")).round(3)
    with pd.option_context("display.width", 200):
        print(t.to_string())
