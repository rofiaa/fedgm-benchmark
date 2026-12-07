"""Which patients should the outcome LASSO use: controls (ours), treated, or all?
(design fixed 2026-12-04, before the run)

"All" = one LASSO on both arms after centring X and Y within each arm, so the treatment's own
effect does not drive the selection. Same 1-SE rule, seed, matching (no search, equal weights, 4
matches with replacement) and binned_t correction for every arm; only the selection sample differs.
ACIC 77 settings x reps 30-34, IST two cohorts x reps 350-449, IHDP 0-99. Paired tests against
controls (ACIC: log RMSE ratio over settings; others: squared errors); z > 0 = worse.

    python -m experiments.checks.selection_sample   # -> results/checks/selection_sample.csv
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att
from src.estimators import fedgm_select

KW = dict(rule="1se", prognostic=False, empty="all", sigma="pooled_diag", smd_den="pooled", m=4,
          reuse=None, ba_models=("binned_t",), target="ATT")
FAMS = {"ACIC": (feddsm_acic_att.SCENARIOS, range(30, 35)),
        "IST": (fedgm_ps_prog.SCENARIOS, range(350, 450)),
        "IHDP": (ihdp_att.SCENARIOS, range(100))}


def one(job):
    warnings.filterwarnings("ignore")
    fam, i, rep = job
    sc = FAMS[fam][0][i]
    df = sc.generate(rep)
    xc = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, Y, W = df[xc].to_numpy(float).copy(), df.Y.to_numpy(float).copy(), df.W.to_numpy(int)
    for a in (0, 1):
        X[W == a] -= X[W == a].mean(0)
        Y[W == a] -= Y[W == a].mean()
    orig, rows = fedgm_select.lasso_select, []
    for arm, sel in (("controls", "outcome"), ("treated", "outcome_treated"), ("all", "outcome")):
        if arm == "all":
            fedgm_select.lasso_select = lambda _x, _y, fam_, **k: orig(X, Y, fam_, **k)
        try:
            o = fedgm_select.estimate_multi(df, ["FedMaha"], select=sel, seed=rep, **KW)
        finally:
            fedgm_select.lasso_select = orig
        r = o["FedMaha-BA@binned_t"]
        rows.append(dict(family=fam, scenario=sc.name, rep=rep, arm=arm, n_selected=r["n_selected"],
                         empty=bool(r["selection_empty"]), err=r["tau"] - df.attrs["tau_true"]))
    return rows


def z(v):
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))


if __name__ == "__main__":
    jobs = [(f, i, r) for f, (s, reps) in FAMS.items() for i in range(len(s)) for r in reps]
    with Pool(7) as p:
        d = pd.DataFrame([x for r in p.imap_unordered(one, jobs, chunksize=2) for x in r])
    d.to_csv("results/checks/selection_sample.csv", index=False)
    d["sq"] = d.err ** 2
    for (fam, sc), g in d.groupby(["family", d.scenario.where(d.family != "ACIC", "all 77")]):
        w = g.pivot(index=["scenario", "rep"], columns="arm", values="sq").dropna()
        for arm in ("controls", "treated", "all"):
            h = g[g.arm == arm]
            if fam == "ACIC":
                rm = w.groupby(level=0).mean().pow(0.5)
                lr = np.log(rm[arm] / rm.controls)
                rmse, zz = rm[arm].mean(), z(lr) if arm != "controls" else np.nan
            else:
                rmse, zz = np.sqrt(w[arm].mean()), z(w[arm] - w.controls) if arm != "controls" else np.nan
            print(f"{fam:5s} {sc:16s} {arm:9s} n={len(w):4d} RMSE {rmse:.4f}  z {zz:+.1f}  kept {h.n_selected.median():.0f}  none kept {h['empty'].mean():.0%}")
