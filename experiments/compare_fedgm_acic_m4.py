"""Summary for experiments/configs/fedgm_acic_m4.py (findings_fedgm G7).

Metrics, as N9 (FedDSM on ACIC): RMSE per setting, then the mean over settings. Paired
test across all datasets on the squared error divided by FedDSM's MSE in that setting
(so every setting counts on the same scale): z > 0 = worse than the reference. Also the
number of settings where the arm's RMSE is below FedDSM's, and a paired z over the 77
settings on the per-setting RMSE (z_settings_vs_FedDSM; added 2026-11-22). R GenMatch (rep 0 only)
is compared on rep 0.

Fallback (fixed 2026-11-22, before reps 10-19 were scored): where a selection arm selects
no covariate (undefined_reason "nothing selected"; docs/findings_fedgm.md G7), its row
takes the all-covariates arm's estimate (fam_fix_m4, same estimand, same dataset). The
selection arms are thus scored on every dataset; `fallback` counts the filled rows.

    python experiments/compare_fedgm_acic_m4.py   # -> results/fedgm_acic_m4/summary.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

ROOT = "results"
FALLBACK_FROM = "fam_fix_m4"
SELECTION_ARMS = ("fam_oal_m4", "fam_out1se_m4")


def with_fallback(d):
    """Fill the selection arms' "nothing selected" rows from FALLBACK_FROM."""
    d = d.copy()
    d["fallback"] = False
    src = d[d.config_id == FALLBACK_FROM].set_index(["scenario", "rep", "estimator"])
    hit = d.config_id.isin(SELECTION_ARMS) & (d.undefined_reason == "nothing selected")
    key = pd.MultiIndex.from_frame(d.loc[hit, ["scenario", "rep", "estimator"]])
    for col in ("tau", "sq", "n_evals"):
        d.loc[hit, col] = src[col].reindex(key).to_numpy()
    d.loc[hit, "runtime"] += src["runtime"].reindex(key).to_numpy()  # selection + all-X run
    d.loc[hit, "fallback"] = d.loc[hit, "tau"].notna()
    return d


def main():
    d = with_fallback(load("fedgm_acic_m4"))
    dsm = load("feddsm_acic_att")
    gm = load("gm_acic_att")
    ref = dsm[dsm.label == "feddsm_x/FedDSM"]
    scale = ref.groupby("scenario").sq.mean().rename("ref_mse")
    reps = set(map(tuple, d[["scenario", "rep"]].drop_duplicates().to_numpy()))
    keep = lambda x: x[[(s, r) in reps for s, r in zip(x.scenario, x.rep)]]  # noqa: E731
    allr = pd.concat([d, keep(dsm), keep(gm)], ignore_index=True)
    allr = allr[allr.tau.notna()].join(scale, on="scenario")
    allr["rel"] = allr.sq / allr.ref_mse
    refrel = allr[allr.label == "feddsm_x/FedDSM"].set_index(["scenario", "rep"]).rel
    rows = []
    for lab, g in allr.groupby("label"):
        per = g.groupby("scenario").sq.mean() ** 0.5
        dsm_per = ref[ref.scenario.isin(per.index)].groupby("scenario").sq.mean() ** 0.5
        m = g.set_index(["scenario", "rep"]).rel.to_frame().join(refrel.rename("r0"),
                                                                 how="inner")
        diff = m.rel - m.r0
        sd = per - dsm_per.loc[per.index]          # per-setting RMSE, arm − FedDSM
        rows.append(dict(label=lab, datasets=len(g), settings=per.size,
                         mean_setting_rmse=per.mean(),
                         z_settings_vs_FedDSM=sd.mean() / (sd.std(ddof=1) / np.sqrt(len(sd)))
                         if len(sd) > 1 and lab != "feddsm_x/FedDSM" else np.nan,
                         settings_better_than_FedDSM=int((per < dsm_per.loc[per.index]).sum()),
                         rel_mse=m.rel.mean(),
                         z_vs_FedDSM=diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
                         if len(diff) > 1 and lab != "feddsm_x/FedDSM" else np.nan,
                         median_n_evals=g.n_evals.median() if "n_evals" in g else np.nan,
                         median_runtime_s=g.runtime.median(),
                         infeasible=int(d[d.label == lab].tau.isna().sum())
                         if lab in set(d.label) else 0,
                         fallback=int(d[d.label == lab].fallback.sum())
                         if lab in set(d.label) else 0))
    s = pd.DataFrame(rows).sort_values("rel_mse")
    s.to_csv(os.path.join(ROOT, "fedgm_acic_m4", "summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()


CONFIRM = [  # (test, arm, reference); all FedGM-BA with the fallback (G7's rule)
    ("1. OAL vs FedDSM", "fam_oal_m4/FedGM-BA", "feddsm_x/FedDSM"),
    ("1. strict LASSO vs FedDSM", "fam_out1se_m4/FedGM-BA", "feddsm_x/FedDSM"),
    ("2. OAL vs all X", "fam_oal_m4/FedGM-BA", "fam_fix_m4/FedGM-BA"),
    ("2. strict LASSO vs all X", "fam_out1se_m4/FedGM-BA", "fam_fix_m4/FedGM-BA"),
    ("3. all X vs FedDSM", "fam_fix_m4/FedGM-BA", "feddsm_x/FedDSM"),
    ("(extra) OAL vs FedDSM-binned", "fam_oal_m4/FedGM-BA", "feddsm_binned/FedDSM"),
    ("(extra) strict vs FedDSM-binned", "fam_out1se_m4/FedGM-BA", "feddsm_binned/FedDSM"),
]


def confirmation(reps=range(10, 20)):
    """G7's confirmation table on `reps`: relative-MSE z (scale: FedDSM's MSE per setting
    over reps 0-19, as main() and the interim table), per-setting RMSE z and log-ratio z over settings (added
    2026-11-24 to finish the interim table of 2026-11-22)."""
    binned = load("feddsm_acic_binned_att")          # labelled feddsm_x/... there too
    binned["label"] = binned.label.str.replace("feddsm_x/", "feddsm_binned/")
    d = pd.concat([with_fallback(load("fedgm_acic_m4")), load("feddsm_acic_att"), binned],
                  ignore_index=True)
    d = d[d.tau.notna()]
    sq = d.set_index(["label", "scenario", "rep"]).sq
    scale = sq.loc["feddsm_x/FedDSM"].groupby(level=0).mean()   # over reps 0-19, as main()
    d = d[d.rep.isin(list(reps))]
    sq = d.set_index(["label", "scenario", "rep"]).sq
    z = lambda v: v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))  # noqa: E731
    rows = []
    for name, a, b in CONFIRM:
        m = pd.concat([sq.loc[a].rename("a"), sq.loc[b].rename("b")], axis=1, join="inner")
        per = m.groupby(level=0).mean() ** 0.5
        rel = (m.a - m.b) / scale.reindex(m.index.get_level_values(0)).to_numpy()
        rows.append(dict(test=name, datasets=len(m), z_relmse=z(rel), z_setting=z(per.a - per.b),
                         z_logratio=z(np.log(per.a / per.b)), rmse_a=per.a.mean(),
                         rmse_b=per.b.mean(), better_in=int((per.a < per.b).sum()),
                         settings=len(per)))
    return pd.DataFrame(rows)
