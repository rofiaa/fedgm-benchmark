"""Tests of docs/fedgm_normaliser.md: each normaliser vs nm_pdiag (pooled diagonal).

First checks that nm_pdiag reproduces phase 2's fgms_sel (results/prog_e2e_<fam>_search).
ACIC: per-setting RMSE, z of the paired log ratio over the 77 settings (also per-setting
difference and relative MSE, scale = nm_pdiag's MSE per setting); diagnostics as setting
means paired over settings. IST, IHDP: paired over datasets per scenario.
z < 0 = the arm is lower than nm_pdiag.

    python experiments/compare_fedgm_normaliser.py   # -> results/fedgm_normaliser_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

ARMS = ("nm_traw", "nm_tshrunk", "nm_pwithin")
ESTS = ("FedGM-BA@binned_t", "FedMaha-BA@binned_t")
DIAG = ("diag_vr_out", "diag_ks_max", "diag_ks_mean", "max_smd")


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def reproduction(fam):
    new, old = load(f"fedgm_normaliser_{fam}"), load(f"prog_e2e_{fam}_search")
    new = new[new.config_id == "nm_pdiag"].assign(config_id="fgms_sel")
    m = new.merge(old, on=["scenario", "rep", "config_id", "estimator"], suffixes=("", "_old"))
    return float((m.tau - m.tau_old).abs().max()), len(m), len(new)


def tests(fam):
    d = load(f"fedgm_normaliser_{fam}")
    d = d[d.tau.notna()]
    rows = []
    for est in ESTS:
        base = d[d.label == f"nm_pdiag/{est}"].set_index(["scenario", "rep"])
        for arm in ARMS:
            a = d[d.label == f"{arm}/{est}"].set_index(["scenario", "rep"])
            m = a.join(base, how="inner", lsuffix="_a", rsuffix="_b")
            groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
            for sc, g in groups:
                r = dict(family=fam, estimand=est, arm=arm, scenario=sc, n=len(g),
                         rank_a=g.sigma_rank_a.median(),
                         p_match=g.n_selected_a.where(g.n_selected_a > 0).median())
                if fam == "acic":
                    per = g.groupby(level=0)[["sq_a", "sq_b"]].mean()
                    rm = np.sqrt(per)
                    rel = (g.sq_a - g.sq_b) / per.sq_b.reindex(g.index.get_level_values(0)).to_numpy()
                    r.update(rmse_a=rm.sq_a.mean(), rmse_b=rm.sq_b.mean(),
                             z=_z(np.log(rm.sq_a / rm.sq_b)), z_setting=_z(rm.sq_a - rm.sq_b),
                             z_relmse=_z(rel))
                    for c in DIAG:
                        p = g.groupby(level=0)[[f"{c}_a", f"{c}_b"]].mean()
                        r.update({f"{c}_a": p[f"{c}_a"].mean(), f"{c}_b": p[f"{c}_b"].mean(),
                                  f"z_{c}": _z(p[f"{c}_a"] - p[f"{c}_b"])})
                else:
                    r.update(rmse_a=np.sqrt(g.sq_a.mean()), rmse_b=np.sqrt(g.sq_b.mean()),
                             z=_z(g.sq_a - g.sq_b))
                    for c in DIAG:
                        r.update({f"{c}_a": g[f"{c}_a"].mean(), f"{c}_b": g[f"{c}_b"].mean(),
                                  f"z_{c}": _z(g[f"{c}_a"] - g[f"{c}_b"])})
                r["z_log_evals"] = _z(np.log(g.n_evals_a) - np.log(g.n_evals_b)) \
                    if est.startswith("FedGM") else np.nan
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_normaliser_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if not os.path.isdir(os.path.join("results", f"fedgm_normaliser_{fam}")):
            continue
        print(f"\n== {fam} == reproduction of fgms_sel: max |diff|, rows matched, rows =",
              reproduction(fam))
        t = tests(fam)
        with pd.option_context("display.width", 300, "display.max_columns", 40):
            print(t.round(3).to_string(index=False))
