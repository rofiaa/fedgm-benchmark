"""Tests of docs/fedgm_calibration.md: entropy balancing, alone (EB) and as a calibration
of the matched controls (FedMaha-EB), against the matching reference FedMaha-BA@binned_t.
P1 = FedMaha-EB-BA@sel@binned_t, P2 = EB-BA@all@binned_t; the rest descriptive.
ACIC: log RMSE ratio over the 77 settings; IST, IHDP: paired squared errors.

    python -m experiments.compare_fedgm_calibration   # -> results/fedgm_calibration_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

REF = "FedMaha-BA@binned_t"
ARMS = ["FedMaha-EB-BA@sel@binned_t", "EB-BA@all@binned_t",              # P1, P2
        "FedMaha-EB-BA@all@binned_t", "EB-BA@sel@binned_t",
        "FedMaha", "FedMaha-EB@sel", "FedMaha-EB@all", "EB@all", "EB@sel"]
KEY = ["scenario", "rep"]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def compare(fam):
    d = load(f"fedgm_calibration_{fam}")
    ref = d[d.estimator == REF].set_index(KEY)
    rows = []
    for arm in ARMS:
        a = d[d.estimator == arm].set_index(KEY)
        m = a.join(ref[["sq", "max_smd"]], how="inner", rsuffix="_r")
        groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
        for sc, g in groups:
            r = dict(family=fam, arm=arm, scenario=sc, n=len(g),
                     max_smd=g.max_smd.mean(), max_smd_ref=g.max_smd_r.mean(),
                     not_converged=(g.eb_converged.astype(str) == "False").mean()
                     if "eb_converged" in g and g.eb_converged.notna().any() else np.nan,
                     infeasible=(g.eb_feasible.astype(str) == "False").mean()
                     if "eb_feasible" in g and g.eb_feasible.notna().any() else np.nan,
                     iterations=g.eb_iterations.median() if "eb_iterations" in g else np.nan,
                     n_eff=g.ctrl_n_eff.median() if "ctrl_n_eff" in g else np.nan)
            if fam == "acic":
                per = g.groupby(level=0)[["sq", "sq_r"]].mean().pipe(np.sqrt)
                lr = np.log(per.sq / per.sq_r)
                r.update(n_settings=len(per), rmse=per.sq.mean(), rmse_ref=per.sq_r.mean(),
                         ratio=np.exp(lr.mean()), z=_z(lr), better_in=int((lr < 0).sum()))
            else:
                r.update(rmse=np.sqrt(g.sq.mean()), rmse_ref=np.sqrt(g.sq_r.mean()),
                         z=_z(g.sq - g.sq_r))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_calibration_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_calibration_{fam}")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(f"\n== {fam} ==")
                print(compare(fam).round(4).to_string(index=False))
