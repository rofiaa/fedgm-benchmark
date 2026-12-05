"""Tests of docs/fedgm_selection.md, Part III: covariate selection by the outcome LASSO
among the treated (sel_t: 1-SE; sel_t_min: min-loss) vs among the controls (sel_c), equal
weights, FedMaha-BA@binned_t. ACIC: log RMSE ratio over settings; IST, IHDP: paired.

    python -m experiments.compare_fedgm_seltreated   # -> results/fedgm_seltreated_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

E = "FedMaha-BA@binned_t"
KEY = ["scenario", "rep"]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def _jaccard(a, b):
    a, b = (set(str(x).split(";")) - {"", "nan"} for x in (a, b))
    return len(a & b) / len(a | b) if a | b else np.nan


def compare(fam):
    d = load(f"fedgm_seltreated_{fam}")
    d = d[(d.estimator == E) & d.tau.notna()]
    ref = d[d.config_id == "sel_c"].set_index(KEY)
    rows = []
    for arm in ("sel_t", "sel_t_min"):
        a = d[d.config_id == arm].set_index(KEY)
        m = a.join(ref, how="inner", rsuffix="_c")
        m["jac"] = [_jaccard(x, y) for x, y in zip(m.selected, m.selected_c)]
        groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
        for sc, g in groups:
            r = dict(family=fam, arm=arm, scenario=sc, n=len(g),
                     n_sel=g.n_selected.median(), n_sel_c=g.n_selected_c.median(),
                     empty=g.selection_empty.astype(bool).mean(),
                     empty_c=g.selection_empty_c.astype(bool).mean(),
                     jaccard=g.jac.median(), max_smd=g.max_smd.mean(),
                     max_smd_c=g.max_smd_c.mean())
            if fam == "acic":
                per = g.groupby(level=0)[["sq", "sq_c"]].mean().pipe(np.sqrt)
                r.update(n_settings=len(per), rmse=per.sq.mean(), rmse_c=per.sq_c.mean(),
                         ratio=np.exp(np.log(per.sq / per.sq_c).mean()),
                         z=_z(np.log(per.sq / per.sq_c)))
            else:
                r.update(rmse=np.sqrt(g.sq.mean()), rmse_c=np.sqrt(g.sq_c.mean()),
                         z=_z(g.sq - g.sq_c))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_seltreated_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_seltreated_{fam}")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(f"\n== {fam} ==")
                print(compare(fam).round(4).to_string(index=False))
