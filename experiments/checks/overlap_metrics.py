"""Measured overlap of every simulated-treatment scenario, from the TRUE propensity score.

    python experiments/checks/overlap_metrics.py   # -> results/checks/overlap_metrics.csv

Post-hoc characterisation (the scenario parameters were fixed before any run, in
docs/ist_design.md and src/dgps/authors.py); it does not change any scenario.

Metrics, computed over all patients ("global") and within each site ("worst site" = the
site with the smallest overlap coefficient):
  treated      mean e(x): expected treated share
  out_10_90    share of patients with e < 0.1 or e > 0.9
  ovl          overlap coefficient of the treated and control covariate distributions,
               sum_i min(e_i / sum e, (1 - e_i) / sum (1 - e)): 1 = identical arms, 0 = disjoint
  ess_att_c    expected Kish effective sample size of the controls under ATT odds weights
               e/(1-e), as a share of the expected number of controls
  ess_ate      the same for ATE weights (1/e, 1/(1-e)), the smaller of the two arms
IST: the 14,231-patient population, true e(x, country) (sites = 9 countries; single_arm
uses the country sites, before the treated are moved to the trial site). Khellaf et al.:
global e*(x) = sum_k omega*_k(x) e*_k(x) (their target propensity; the site is not a
confounder), within site k its own model e*_k(x) (what their overlap levels vary); a
controls-only site has no treated (ovl 0); mean over 5 generated datasets.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.dgps import ist
from src.dgps.authors import OVERLAPS, dgp_a_params, dgp_b_params, generate

ROOT = Path(__file__).resolve().parents[2]


def metrics(e):
    e = np.asarray(e, float)
    if e.max() < 1e-9:  # a controls-only site: no treated, no overlap
        return dict(treated=0.0, out_10_90=1.0, ovl=0.0, ess_att_c=0.0, ess_ate=0.0)
    e = np.clip(e, 1e-12, 1 - 1e-12)
    c = 1 - e

    def ess(w, p):  # expected Kish ESS share of the arm with membership probability p
        return (w * p).sum() ** 2 / ((w ** 2) * p).sum() / p.sum()

    return dict(treated=e.mean(), out_10_90=((e < 0.1) | (e > 0.9)).mean(),
                ovl=np.minimum(e / e.sum(), c / c.sum()).sum(),
                ess_att_c=ess(e / c, c), ess_ate=min(ess(1 / e, e), ess(1 / c, c)))


def by_site(e, h, e_local=None):
    """e: propensity given what the analysis adjusts for (global); e_local: each patient's
    own site's treatment model (defaults to e)."""
    glob = metrics(e)
    e_local = e if e_local is None else e_local
    sites = {k: metrics(e_local[h == k]) for k in np.unique(h)}
    worst = min(sites, key=lambda k: sites[k]["ovl"])
    w = sites[worst]
    row = {f"global_{k}": v for k, v in glob.items()}
    row.update({f"worst_site_{k}": v for k, v in w.items()})
    row["worst_site"] = int(worst)
    row["site_treated_min"] = min(s["treated"] for s in sites.values())
    row["site_treated_max"] = max(s["treated"] for s in sites.values())
    return row


def main():
    rows = []
    pop = ist.population()
    X, H = pop[ist.COVARIATES], pop["H"].to_numpy()
    for sc in ist.SCENARIOS:
        rows.append(dict(benchmark="IST", scenario=sc, **by_site(ist.propensity(X, H, sc), H)))
    for dgp, make in (("A", dgp_a_params), ("B", dgp_b_params)):
        for ov in OVERLAPS:
            reps = []
            for seed in range(5):
                df = generate(make(ov), dgp, seed)[1]
                o, h = df.attrs["oracle"], df["H"].to_numpy()
                e_local = o[[f"e_star_{k}" for k in range(h.max() + 1)]].to_numpy()[np.arange(len(h)), h]
                reps.append(by_site(o["e_star"].to_numpy(), h, e_local))
            r = pd.DataFrame(reps).mean(numeric_only=True).to_dict()
            r["worst_site"] = int(pd.DataFrame(reps)["worst_site"].mode()[0])
            rows.append(dict(benchmark="Khellaf et al.", scenario=f"DGP {dgp}, {ov} local overlap", **r))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "checks" / "overlap_metrics.csv", index=False)
    with pd.option_context("display.width", 250):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
