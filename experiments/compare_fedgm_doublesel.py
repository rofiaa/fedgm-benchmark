"""docs/fedgm_selection.md, Part IV: double selection and the outcome-adaptive LASSO vs the
outcome LASSO (ds_out), equal weights, with and without the bias adjustment.

    python -m experiments.compare_fedgm_doublesel   # -> results/fedgm_doublesel_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

KEY = ["scenario", "rep"]


def _z(v):
    v = np.asarray(v, float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))


def compare(fam):
    d, rows = load(f"fedgm_doublesel_{fam}"), []
    for est in ("FedMaha-BA@binned_t", "FedMaha"):
        e = d[d.estimator == est]
        ref = e[e.config_id == "ds_out"].set_index(KEY)
        for arm in ("ds_double", "ds_oal"):
            m = e[e.config_id == arm].set_index(KEY).join(ref, rsuffix="_r", how="inner")
            for sc, g in ([("all", m)] if fam == "acic" else list(m.groupby(level=0))):
                r = dict(family=fam, estimator=est, arm=arm, scenario=sc, n=len(g),
                         n_sel=g.n_selected.median(), n_sel_ref=g.n_selected_r.median(),
                         empty=g.selection_empty.mean(), max_smd=g.max_smd.mean(),
                         max_smd_ref=g.max_smd_r.mean())
                if fam == "acic":
                    s = g.groupby(level=0)[["sq", "sq_r"]].mean().pipe(np.sqrt)
                    lr = np.log(s.sq / s.sq_r)
                    r.update(rmse=s.sq.mean(), rmse_ref=s.sq_r.mean(), ratio=np.exp(lr.mean()),
                             z=_z(lr), better_in=int((lr < 0).sum()))
                else:
                    r.update(rmse=np.sqrt(g.sq.mean()), rmse_ref=np.sqrt(g.sq_r.mean()),
                             z=_z(g.sq - g.sq_r))
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_doublesel_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_doublesel_{fam}", "rows")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(compare(fam).round(4).to_string(index=False), "\n")
