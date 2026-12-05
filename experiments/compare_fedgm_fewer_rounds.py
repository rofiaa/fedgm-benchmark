"""Tests of docs/fedgm_fewer_rounds.md: each arm vs the cold-start search (ob_max FedGM in
results/fedgm_objswap_<fam>) and vs the no-search FedLW, -BA@binned_t (secondary: without
BA). ACIC: log RMSE ratio over the 77 settings; IST, IHDP: paired squared errors.
Pairing check: fr's FedLW-BA@binned_t equals ob_max's exactly.

    python -m experiments.compare_fedgm_fewer_rounds   # -> results/fedgm_fewer_rounds_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load
from experiments.configs.prog_e2e_common import GAMMA_GRID

KEY = ["scenario", "rep"]
ARMS = {"A warm GA": ("fr", "FedGM"), "B gamma grid": ("fr", "FedGrid"),
        "C site search": ("fr", "FedSite"), "A-W1 warm GA, W1": ("fr_w1", "FedGM")}


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def _pick(d, cid, est):
    return d[(d.config_id == cid) & (d.estimator == est)].set_index(KEY)


def _rounds(cid, est, g):
    return g.generations + 1 if est == "FedGM" else pd.Series(1, index=g.index)


def _test(fam, a, r):
    m = a[["sq"]].join(r[["sq"]], rsuffix="_r", how="inner")
    if fam == "acic":
        per = m.groupby(level=0)[["sq", "sq_r"]].mean().pipe(np.sqrt)
        lr = np.log(per.sq / per.sq_r)
        return dict(n=len(m), rmse=per.sq.mean(), rmse_ref=per.sq_r.mean(),
                    ratio=np.exp(lr.mean()), z=_z(lr), better_in=int((lr < 0).sum()))
    return dict(n=len(m), rmse=np.sqrt(m.sq.mean()), rmse_ref=np.sqrt(m.sq_r.mean()),
                z=_z(m.sq - m.sq_r))


def compare(fam):
    d = load(f"fedgm_fewer_rounds_{fam}")
    o = load(f"fedgm_objswap_{fam}")
    lw_new, lw_old = _pick(d, "fr", "FedLW-BA@binned_t"), _pick(o, "ob_max", "FedLW-BA@binned_t")
    j = lw_new[["tau"]].join(lw_old[["tau"]], rsuffix="_o", how="inner")
    print(f"pairing check (FedLW-BA vs ob_max): {len(j)} datasets, identical share "
          f"{(j.tau == j.tau_o).mean():.3f}, max |diff| {(j.tau - j.tau_o).abs().max():.3g}")
    rows = []
    for ba in (True, False):
        sfx = "-BA@binned_t" if ba else ""
        refs = {"search": _pick(o, "ob_max", "FedGM" + sfx), "FedLW": _pick(d, "fr", "FedLW" + sfx)}
        ref_rounds = (refs["search"].generations + 1).median()
        for name, (cid, est) in ARMS.items():
            a = _pick(d, cid, est + sfx)
            if not len(a):
                continue
            groups = [("all", a)] if fam == "acic" else list(a.groupby(level=0))
            for sc, g in groups:
                for rname, ref in refs.items():
                    rr = ref if sc == "all" else ref.loc[[sc]]
                    r = dict(family=fam, bias_adjusted=ba, arm=name, vs=rname, scenario=sc,
                             rounds=_rounds(cid, est, g).median(), rounds_ref=ref_rounds,
                             evals=g.n_evals.median(), max_smd=g.max_smd.mean(),
                             **_test(fam, g, rr))
                    if est == "FedGrid":
                        gam = np.asarray(GAMMA_GRID)[g.cand_index.astype(int)]
                        r.update(gamma_median=np.median(gam), gamma_q10=np.quantile(gam, .1),
                                 gamma_q90=np.quantile(gam, .9))
                    if est == "FedSite":
                        r.update(site_proposals=g.site_proposals.median(),
                                 local_evals=g.site_local_evals.median())
                    rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_fewer_rounds_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("acic", "ist", "ihdp"):
        if os.path.isdir(os.path.join("results", f"fedgm_fewer_rounds_{fam}")):
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(f"\n== {fam} ==")
                print(compare(fam).round(4).to_string(index=False))
