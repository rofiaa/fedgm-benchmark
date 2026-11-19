"""Every method on every benchmark, paired with FedDSM on the same datasets.

    python experiments/checks/all_methods_table.py   # -> results/checks/all_methods_table.csv

One row per (benchmark, estimand, setting, method): RMSE, bias, and the paired z against
FedDSM (the setting's primary propensity score: "site" for IHDP and IST obs_site, else "x").
z = mean(e^2 - e_FedDSM^2) / SE over the shared datasets (> 2: FedDSM more accurate).
ACIC 2016: RMSE is the mean of the 77 per-setting RMSEs (20 replications each, as in N9),
and z is the paired z of the per-setting RMSE differences over the 77 settings.
Undefined estimates (Meta-SW with no local overlap) leave the cell empty with n_undefined.

Sources:
  Khellaf et al. DGPs A and B (no / poor / good local overlap): ATE results/ps_mc_v2 +
      feddsm_authors; ATT feddsm_authors_att (100 replications each).
  IHDP: ihdp_mc + feddsm_ihdp (ATE), ihdp_att_cc + feddsm_ihdp_att (ATT).
  ACIC 2016: feddsm_acic(_att), feddsm_acic_flex(_att), feddsm_acic_dsmrf(_att).
  IST: ist, ist_att, ist_single_arm (100 datasets per setting).
Accuracy only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"

METHODS = {  # column name -> label pattern ({t} = "" for ATE, "ATT-" for ATT; {dsm} = FedDSM config)
    "FedDSM": "{dsm}/FedDSM",
    "Fed-AIPW FedAvg": "fed_fedavg/{t}AIPW",
    "Fed-AIPW NN": "fed_nn/{t}AIPW",
    "Meta-SW AIPW": "meta_logistic/{t}AIPW",
    "Pooled IPW": "pooled_logistic/{t}IPW-Hajek_pooled",
    "Pooled AIPW": "pooled_logistic/{t}AIPW",
    "Forest DSM": "flex_ref/DSM-RF",
    "Forest AIPW": "flex_ref/AIPW-RF-rfps",
    "Oracle AIPW": "oracle/{t}AIPW",
}

BENCH = [  # (benchmark, estimand, runs, FedDSM config per scenario)
    ("Khellaf et al.", "ATE", ["ps_mc_v2", "feddsm_authors"], {}),
    ("Khellaf et al.", "ATT", ["feddsm_authors_att"], {}),
    ("IHDP", "ATE", ["ihdp_mc", "feddsm_ihdp"], {"*": "feddsm_site"}),
    ("IHDP", "ATT", ["ihdp_att_cc", "feddsm_ihdp_att"], {"*": "feddsm_site"}),
    ("ACIC 2016", "ATE", ["feddsm_acic", "feddsm_acic_flex", "feddsm_acic_dsmrf"], {}),
    ("ACIC 2016", "ATT", ["feddsm_acic_att", "feddsm_acic_flex_att", "feddsm_acic_dsmrf_att"], {}),
    ("IST", "ATE", ["ist"], {"obs_site": "feddsm_site"}),
    ("IST", "ATT", ["ist_att", "ist_single_arm"], {"obs_site": "feddsm_site"}),
]


def _load(names):
    d = pd.concat(pd.read_csv(f) for n in names for f in sorted((RES / n / "rows").glob("*/*.csv")))
    d["label"] = d.config_id + "/" + d.estimator
    d["err"] = d.tau - d.tau_true
    return d.drop_duplicates(["scenario", "rep", "label"])


def _z(diff):
    sd = diff.std(ddof=1)
    return diff.mean() / (sd / np.sqrt(len(diff))) if sd > 0 else np.nan


def main():
    rows = []
    for bench, est, runs, dsm_map in BENCH:
        d = _load(runs)
        t = "" if est == "ATE" else "ATT-"
        groups = [("77 settings", d)] if bench == "ACIC 2016" else list(d.groupby("scenario"))
        for sc, g in groups:
            dsm = dsm_map.get(sc, dsm_map.get("*", "feddsm_x"))
            e = g.pivot_table(index=["scenario", "rep"], columns="label", values="err",
                              aggfunc="first", dropna=False)
            ref_lab = f"{dsm}/FedDSM"
            for name, pat in METHODS.items():
                lab = pat.format(t=t, dsm=dsm)
                if lab not in e:
                    continue
                x, ref = e[lab], e[ref_lab]
                n_undef = int(x.isna().sum())
                row = dict(benchmark=bench, estimand=est, setting=sc, method=name, label=lab,
                           n=int(x.notna().sum()), n_undefined=n_undef)
                if n_undef == 0:
                    if bench == "ACIC 2016":
                        r = (x ** 2).groupby(level="scenario").mean() ** 0.5
                        r0 = (ref ** 2).groupby(level="scenario").mean() ** 0.5
                        row.update(rmse=r.mean(), bias=x.mean(),
                                   z_vs_feddsm=_z(r - r0) if name != "FedDSM" else np.nan)
                    else:
                        row.update(rmse=np.sqrt((x ** 2).mean()), bias=x.mean(),
                                   z_vs_feddsm=_z(x ** 2 - ref ** 2) if name != "FedDSM" else np.nan)
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "checks" / "all_methods_table.csv", index=False)
    wide = out.pivot_table(index=["benchmark", "estimand", "setting"], columns="method",
                           values="rmse", sort=False)[list(METHODS)]
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
