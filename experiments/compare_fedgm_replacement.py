"""Tests of docs/fedgm_replacement.md: 1 or 4 matches, with or without replacement.

Baseline (m = 4 with replacement) = phase 2's fgms_sel: results/prog_e2e_<fam>_search for
ACIC and IST; for IHDP that run has no FedMaha rows, so its exact reproduction nm_pdiag
(results/fedgm_normaliser_ihdp) is used. Tests (z < 0 = the first arm is lower):
1. rp_m4_wor vs base (replacement at m = 4);
2. rp_m1_wr vs base (m = 1 vs m = 4, with replacement);
3. rp_m1_wor vs rp_m1_wr (replacement at m = 1).
ACIC: log RMSE ratio over settings where both arms have rows; IST, IHDP: paired over datasets.

    python -m experiments.compare_fedgm_replacement   # -> results/fedgm_replacement_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

ESTS = ("FedGM-BA@binned_t", "FedMaha-BA@binned_t")
TESTS = (("rp_m4_wor", "base"), ("rp_m1_wr", "base"), ("rp_m1_wor", "rp_m1_wr"))
COLS = ["scenario", "rep", "config_id", "estimator", "tau", "sq", "max_smd", "diag_ks_max",
        "n_distinct_controls", "n_evals", "error"]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def data(fam):
    new = load(f"fedgm_replacement_{fam}")
    if (new.config_id == "fgms_sel").any():          # a run with its own baseline (ist_local)
        new = new.assign(config_id=new.config_id.replace("fgms_sel", "base"))
        return new.reindex(columns=COLS)
    if fam == "ihdp":
        base = load("fedgm_normaliser_ihdp")
        base = base[base.config_id == "nm_pdiag"]
    else:
        base = load(f"prog_e2e_{fam}_search")
        base = base[base.config_id == "fgms_sel"]
    base = base.assign(config_id="base")
    d = pd.concat([new.reindex(columns=COLS), base.reindex(columns=COLS)], ignore_index=True)
    return d


def feasibility(d):
    """Datasets with an estimate per arm (without replacement is infeasible when n_c < m n_t)."""
    g = d[d.estimator == "FedGM-BA@binned_t"]
    n_all = d.groupby("config_id")[["scenario", "rep"]].apply(lambda x: len(x.drop_duplicates()))
    ok = g[g.tau.notna()].groupby("config_id").size()
    return pd.DataFrame({"datasets": n_all, "with_estimate": ok}).fillna(0).astype(int)


def tests(fam):
    d = data(fam)
    d = d[d.tau.notna()]
    rows = []
    for est in ESTS:
        e = d[d.estimator == est]
        for a, b in TESTS:
            A = e[e.config_id == a].set_index(["scenario", "rep"])
            B = e[e.config_id == b].set_index(["scenario", "rep"])
            m = A.join(B, how="inner", lsuffix="_a", rsuffix="_b")
            groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
            for sc, g in groups:
                r = dict(family=fam, estimand=est, arm=a, ref=b, scenario=sc, n=len(g),
                         distinct_a=g.n_distinct_controls_a.median(),
                         distinct_b=g.n_distinct_controls_b.median(),
                         max_smd_a=g.max_smd_a.mean(), max_smd_b=g.max_smd_b.mean(),
                         z_max_smd=_z(g.max_smd_a - g.max_smd_b),
                         ks_a=g.diag_ks_max_a.mean(), ks_b=g.diag_ks_max_b.mean(),
                         z_ks=_z(g.diag_ks_max_a - g.diag_ks_max_b))
                if fam == "acic":
                    per = g.groupby(level=0)[["sq_a", "sq_b"]].mean()
                    rm = np.sqrt(per)
                    r.update(n_settings=len(per), rmse_a=rm.sq_a.mean(), rmse_b=rm.sq_b.mean(),
                             z=_z(np.log(rm.sq_a / rm.sq_b)), z_setting=_z(rm.sq_a - rm.sq_b))
                else:
                    r.update(rmse_a=np.sqrt(g.sq_a.mean()), rmse_b=np.sqrt(g.sq_b.mean()),
                             z=_z(g.sq_a - g.sq_b))
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_replacement_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ist_local", "ihdp"):
        if not os.path.isdir(os.path.join("results", f"fedgm_replacement_{fam}")):
            continue
        print(f"\n== {fam} ==")
        print(feasibility(data(fam)))
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(tests(fam).round(3).to_string(index=False))
