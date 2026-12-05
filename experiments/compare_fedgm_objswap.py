"""Tests of docs/fedgm_objective_swap.md: each search objective vs max |SMD| (ob_max),
FedGM-BA@binned_t; O5 = ob_max's no-search FedLW-BA@binned_t. Secondary: without BA.
ACIC: log RMSE ratio over the 77 settings; IST, IHDP: paired squared errors.
Reproduction: ob_max vs phase 2's fgms_sel (results/prog_e2e_<fam>_search), same machine.

    python -m experiments.compare_fedgm_objswap   # -> results/fedgm_objswap_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

KEY = ["scenario", "rep"]
REF = ("ob_max", "FedGM-BA@binned_t")
ARMS = [("ob_mean", "FedGM-BA@binned_t"), ("ob_wsmd", "FedGM-BA@binned_t"),
        ("ob_w1", "FedGM-BA@binned_t"), ("ob_mmd", "FedGM-BA@binned_t"),
        ("ob_max", "FedLW-BA@binned_t"), ("ob_max", "FedMaha-BA@binned_t")]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def _pick(d, cid, est):
    return d[(d.config_id == cid) & (d.estimator == est)].set_index(KEY)


def compare(fam):
    d = load(f"fedgm_objswap_{fam}")
    rows = []
    for ba in (True, False):
        sfx = "-BA@binned_t" if ba else ""
        ref = _pick(d, REF[0], "FedGM" + sfx)
        for cid, est in ARMS:
            est = est.replace("-BA@binned_t", sfx)
            a = _pick(d, cid, est)
            m = a.join(ref[["sq", "max_smd", "n_evals"]], how="inner", rsuffix="_r")
            groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
            for sc, g in groups:
                r = dict(family=fam, bias_adjusted=ba, arm=f"{cid}/{est}", scenario=sc,
                         n=len(g), max_smd=g.max_smd.mean(), max_smd_ref=g.max_smd_r.mean(),
                         ks_max=g.diag_ks_max.mean() if "diag_ks_max" in g else np.nan,
                         evals=g.n_evals.median(), evals_ref=g.n_evals_r.median())
                if fam == "acic":
                    per = g.groupby(level=0)[["sq", "sq_r"]].mean().pipe(np.sqrt)
                    lr = np.log(per.sq / per.sq_r)
                    r.update(rmse=per.sq.mean(), rmse_ref=per.sq_r.mean(),
                             ratio=np.exp(lr.mean()), z=_z(lr), better_in=int((lr < 0).sum()))
                else:
                    r.update(rmse=np.sqrt(g.sq.mean()), rmse_ref=np.sqrt(g.sq_r.mean()),
                             z=_z(g.sq - g.sq_r))
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_objswap_{fam}", "tests.csv"), index=False)
    base = load(f"prog_e2e_{fam}_search")
    if len(base):
        b = _pick(base, "fgms_sel", "FedGM-BA@binned_t")
        j = _pick(d, *REF)[["tau"]].join(b[["tau"]], rsuffix="_b", how="inner")
        print(f"reproduction vs fgms_sel: {len(j)} datasets, identical share "
              f"{(j.tau == j.tau_b).mean():.3f}, max |diff| {(j.tau - j.tau_b).abs().max():.3g}")
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_objswap_{fam}")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(f"\n== {fam} ==")
                print(compare(fam).round(4).to_string(index=False))
