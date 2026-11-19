"""Covariate balance after matching / weighting, every method incl. both GenMatch versions.

    python -m experiments.checks.balance_table   # -> results/checks/balance_table.csv

IST (30 datasets per setting, those GenMatch ran on): max |SMD| over the same 31 patient
covariates for every method, denominator the pooled SD of the unweighted sample
(results/checks/ist_balance_rows.csv, experiments/checks/ist_balance.py), plus Bret's
Fed-GenMatch from its runs (its max_smd key: the same definition on X1..X31; its
max_smd_bret, the GA objective, uses the treated SD). Fed-GenMatch is ATT only; the IST
multi-site ATT run is in progress (n is reported). Long tails: the runs' max_smd key
(10 covariates, same definition, all methods). Per (setting, method): datasets, median
max |SMD| (pooled SD), median with the treated SD, share of datasets with max |SMD| < 0.1.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
LT = {"feddsm_x/FedDSM": "FedDSM", "fedgm_raw/FedGM": "Fed-GenMatch (Bret)",
      "fedgm_raw/FedMaha": "Fed-Mahalanobis (Bret, W = I)",
      "pooled_logistic/ATT-IPW-Hajek_pooled": "Pooled PS IPW", "flex_ref/DSM-RF": "Forest DSM"}
RENAME = {"GenMatch": "GenMatch (centralized)", "Fed-IPW (paper, FedAvg)": "Fed-IPW (Khellaf, FedAvg)"}


def _rows(name):
    d = pd.concat((pd.read_csv(f) for f in sorted((RES / name / "rows").glob("*/*.csv"))),
                  ignore_index=True)
    d["label"] = d.config_id + "/" + d.estimator
    return d


def main():
    b = pd.read_csv(RES / "checks" / "ist_balance_rows.csv")
    b["setting"] = b.run.str.replace("_cc", "") + "/" + b.scenario
    b["method"] = b.method.replace(RENAME)
    b["err"] = b.abs_err_pp  # pp; only its square is used
    parts = [b[["setting", "rep", "method", "max_smd_pooled", "max_smd_treated", "err"]]]
    f = _rows("fedgm_ist_att")
    f = f[f.estimator == "FedGM"].assign(setting="ist_att/" + f.scenario)
    a = _rows("fedgm_ablation")
    a = a[(a.scenario == "single_arm") & (a.label == "fedgm_treated_raw/FedGM") & (a.rep < 30)]
    a = a.assign(setting="ist_single_arm/single_arm")
    for g in (f, a):
        parts.append(pd.DataFrame({"setting": g.setting, "rep": g.rep,
                                   "method": "Fed-GenMatch (Bret)", "max_smd_pooled": g.max_smd,
                                   "max_smd_treated": g.max_smd_bret,
                                   "err": 100 * (g.tau - g.tau_true)}))
    lt = _rows("longtail")
    lt = lt[lt.label.isin(LT)]
    parts.append(pd.DataFrame({"setting": "longtail/" + lt.scenario, "rep": lt.rep,
                               "method": lt.label.map(LT), "max_smd_pooled": lt.max_smd,
                               "max_smd_treated": float("nan"), "err": lt.tau - lt.tau_true}))
    d = pd.concat(parts, ignore_index=True)
    out = (d.groupby(["setting", "method"])
           .agg(n=("rep", "size"), median_max_smd=("max_smd_pooled", "median"),
                median_max_smd_treated_sd=("max_smd_treated", "median"),
                share_below_0_1=("max_smd_pooled", lambda x: (x < 0.1).mean()),
                rmse=("err", lambda x: float(np.sqrt((x ** 2).mean()))))
           .reset_index())
    out.to_csv(RES / "checks" / "balance_table.csv", index=False)
    with pd.option_context("display.width", 250):
        for col in ("median_max_smd", "rmse", "n"):
            print(out.pivot(index="setting", columns="method", values=col).round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
