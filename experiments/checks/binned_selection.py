"""Outcome LASSO on binned covariates: does it keep curved / tail covariates? (design fixed 2026-12-05,
before the run; the "group" arm, a group LASSO with one penalty per covariate, added after the first
run (G26), same data and rule)

Ours: 1-SE LASSO of Y on the standardized covariates among controls. Binned: the same LASSO on the bias
correction's basis (prognostic_private: each covariate scaled to the treated range, plus 1{x_j > c} at the
treated deciles); a covariate is kept if any of its columns has a non-zero coefficient.

Data:
  roles_linear  selection_roles.py, rho 0.5, 235 treated, linear outcome (100 seeds): instruments and noise
  roles_curved  the same with curved confounder effects (its stress test; ours keeps 1%) (100 seeds)
  2x2 cells     heavytail.generate_2x2, the four cells, reps 0-49: retention of the five TAIL covariates
Estimate: no search, equal weights (FedMaha), 4 matches, binned_t correction, on each selection.
Reading: binned rescues selection if strong-confounder retention under curved effects >= 80% while
instruments and noise stay <= 10% in roles_linear, and RMSE is not worse (paired z <= 2) anywhere.

    python -m experiments.checks.binned_selection   # -> results/checks/binned_selection.csv
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.checks import selection_roles as sr
from src.dgps import heavytail
from src.estimators import fedgm_select, prognostic
from src.estimators.group_lasso import group_lasso_select
from src.estimators.prognostic_private import bin_columns, public_info, scale

KW = dict(select="outcome", rule="1se", prognostic=False, empty="all", sigma="pooled_diag",
          smd_den="pooled", m=4, reuse=None, ba_models=("binned_t",), target="ATT")
_orig = prognostic.lasso_select


def binned_select(df, group=False):
    """lasso_select replacement: the LASSO on the binned basis, mapped back to covariates."""
    cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, W, Y = df[cols].to_numpy(float), df.W.to_numpy(int), df.Y.to_numpy(float)
    pub = public_info(X, W, Y)
    B, owner = bin_columns(X, pub)
    F = np.column_stack([scale(X, pub), B])
    own = np.r_[np.arange(X.shape[1]), owner]

    def sel(Xc, yc, kind, seed, rule="1se", **_):
        c = W == 0
        assert len(yc) == c.sum()
        if group:
            return np.array(sorted(group_lasso_select(F[c], yc, own, seed=seed, rule=rule)), int)
        j = _orig(F[c], yc, kind, seed=seed, rule=rule)
        return np.array(sorted(set(own[j])), int)
    return sel


def run(df, arm, seed):
    if arm != "ours":
        fedgm_select.lasso_select = binned_select(df, group=arm == "group")
    try:
        o = fedgm_select.estimate_multi(df, ["FedMaha"], seed=seed, **KW)
    finally:
        fedgm_select.lasso_select = _orig
    return o["FedMaha-BA@binned_t"], o["FedMaha"]["selected"]


def one(job):
    warnings.filterwarnings("ignore")
    fam, cell, seed = job
    if fam == "roles":
        df = sr.generate(seed, 235, 0.5, sr.NC, curved=(cell == "curved"))
        truth, r = 1.0, sr.roles()
    else:
        t, s = cell.split("_")
        df = heavytail.generate_2x2(seed, t, s)
        truth = df.attrs["tau_true"]
    rows = []
    for arm in ("ours", "binned", "group"):
        res, kept = run(df, arm, seed)
        row = dict(family=fam, cell=cell, seed=seed, arm=arm, n_selected=len(kept),
                   err=res["tau"] - truth)
        if fam == "roles":
            k = {int(c[1:]) - 1 for c in kept}
            row.update({role: np.mean([j in k for j in range(sr.P) if r[j] == role]) for role in sr.ROLES})
        else:
            row.update({f"keep_{v}": float(v in kept) for v in heavytail.TAIL})
        rows.append(row)
    return rows


if __name__ == "__main__":
    jobs = [("roles", c, s) for c in ("linear", "curved") for s in range(100)]
    jobs += [("2x2", f"{t}_{s}", r) for t in heavytail.TAILS_2X2 for s in heavytail.SHAPES_2X2
             for r in range(50)]
    with Pool(7) as pool:
        d = pd.DataFrame([x for r in pool.imap_unordered(one, jobs, chunksize=1) for x in r])
    d.to_csv("results/checks/binned_selection.csv", index=False)
    d["sq"] = d.err ** 2
    with pd.option_context("display.width", 250):
        for fam, g in d.groupby("family"):
            keep = list(sr.ROLES) if fam == "roles" else [f"keep_{v}" for v in heavytail.TAIL]
            t = g.groupby(["cell", "arm"])[keep + ["n_selected"]].mean().round(2)
            t["rmse"] = g.groupby(["cell", "arm"]).sq.mean().pow(0.5).round(4)
            w = g.pivot(index=["cell", "seed"], columns="arm", values="sq")
            t["z_vs_ours"] = None
            for arm in ("binned", "group"):
                for cell, v in (w[arm] - w.ours).groupby(level=0):
                    t.loc[(cell, arm), "z_vs_ours"] = round(v.mean() / (v.std(ddof=1) / np.sqrt(len(v))), 1)
            print(t.to_string())
