"""Tests of docs/fedgm_capped_search.md: the search capped at G generations vs the full
search and vs equal weights, FedGM-BA@binned_t (equal weights = FedMaha-BA@binned_t of the
baseline run). Baselines (same machine as the caps):
  ist  results/fedgm_replacement_ist_local, fgms_sel (local)
  ihdp results/fedgm_normaliser_ihdp, nm_pdiag (local)
  acic results/prog_e2e_acic_search, fgms_sel (Narval)
Reproduction check: where the full search stopped at or before G, cap G must give the
same estimate. ACIC: log RMSE ratio over settings; IST, IHDP: paired squared errors.

    python -m experiments.compare_fedgm_capped   # -> results/fedgm_capped_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

E, EQ = "FedGM-BA@binned_t", "FedMaha-BA@binned_t"
BASE = {"ist": ("fedgm_replacement_ist_local", "fgms_sel"),
        "ihdp": ("fedgm_normaliser_ihdp", "nm_pdiag"),
        "acic": ("prog_e2e_acic_search", "fgms_sel")}
KEY = ["scenario", "rep"]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def compare(fam):
    caps = load(f"fedgm_capped_{fam}")
    folder, cid = BASE[fam]
    b = load(folder)
    b = b[b.config_id == cid]
    full = b[b.estimator == E].set_index(KEY)
    eq = b[b.estimator == EQ].set_index(KEY)
    rows = []
    for g, c in caps[caps.estimator == E].groupby("config_id"):
        G = int(g.split("g")[1])
        c = c.set_index(KEY)
        m = c.join(full, how="inner", rsuffix="_f").join(eq[["sq"]], rsuffix="_e")
        done = m[m.generations_f <= G]
        repro = float(np.max(np.abs(done.tau - done.tau_f))) if len(done) else np.nan
        r = dict(family=fam, cap=G, n=len(m), repro_n=len(done), repro_max_abs=repro,
                 evals=m.n_evals.median(), evals_full=m.n_evals_f.median(),
                 max_smd=m.max_smd.mean(), max_smd_full=m.max_smd_f.mean())
        if fam == "acic":
            per = m.groupby(level=0)[["sq", "sq_f", "sq_e"]].mean().pipe(np.sqrt)
            r.update(rmse=per.sq.mean(), rmse_full=per.sq_f.mean(), rmse_equal=per.sq_e.mean(),
                     z_vs_full=_z(np.log(per.sq / per.sq_f)),
                     z_vs_equal=_z(np.log(per.sq / per.sq_e)),
                     retained=(per.sq_e.mean() - per.sq.mean())
                     / (per.sq_e.mean() - per.sq_f.mean()))
            rows.append(r)
        else:
            for sc, s in m.groupby(level=0):
                rows.append(dict(r, scenario=sc, n=len(s), repro_n=int((s.generations_f <= G).sum()),
                                 evals=s.n_evals.median(), evals_full=s.n_evals_f.median(),
                                 max_smd=s.max_smd.mean(), max_smd_full=s.max_smd_f.mean(),
                                 rmse=np.sqrt(s.sq.mean()), rmse_full=np.sqrt(s.sq_f.mean()),
                                 rmse_equal=np.sqrt(s.sq_e.mean()),
                                 z_vs_full=_z(s.sq - s.sq_f), z_vs_equal=_z(s.sq - s.sq_e)))
    out = pd.DataFrame(rows).sort_values([c for c in ("scenario", "cap") if c in rows[0]])
    out.to_csv(os.path.join("results", f"fedgm_capped_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_capped_{fam}")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(f"\n== {fam} ==")
                print(compare(fam).round(4).to_string(index=False))
