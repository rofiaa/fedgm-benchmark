"""Summary for docs/fedgm_match_step.md: Fed-GenMatch with 4 matches with replacement
and bias adjustment, paired with the draft and FedDSM rows of results/fedgm_ps_prog.

    python experiments/compare_fedgm_match_step.py   # -> results/fedgm_match_step/summary.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load, paired

ROOT = "results"


def main():
    d = load("fedgm_match_step")
    ref = load("fedgm_ps_prog")
    refs = {"draft": ref[ref.label == "fedgm_treated_raw/FedGM"],
            "FedDSM": ref[ref.label == "feddsm_x/FedDSM"]}
    out = []
    for (sc, lab), g in d.groupby(["scenario", "label"]):
        cfg, est = lab.split("/")
        row = dict(scenario=sc, config=cfg, estimator=est, n=len(g),
                   bias_pp=100 * (g.tau - g.tau_true).mean(),
                   rmse_pp=100 * np.sqrt(g.sq.mean()),
                   median_n_evals=g.n_evals.median(),
                   median_presearch_rounds=g.presearch_rounds.median(),
                   median_runtime_s=g.runtime.median(),
                   median_distinct_controls=g.n_distinct_controls.median())
        for name, r in refs.items():
            rd, z, _ = paired(g, r[r.scenario == sc])
            row[f"rmse_diff_vs_{name}_pp"], row[f"z_vs_{name}"] = rd, z
        if est.endswith("-BA"):                       # BA effect, same matches
            b = d[(d.scenario == sc) & (d.label == lab[:-3])]
            row["z_BA_vs_noBA"] = paired(g, b)[1]
        if "_m4/" in lab:                             # m = 4 effect, same estimator
            b = d[(d.scenario == sc) & (d.label == lab.replace("_m4/", "_m1/"))]
            row["z_m4_vs_m1"] = paired(g, b)[1]
        if est.startswith("FedGM"):                   # does the search add anything?
            b = d[(d.scenario == sc) & (d.label == lab.replace("FedGM", "FedMaha"))]
            row["z_GM_vs_Maha"] = paired(g, b)[1]
        out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(ROOT, "fedgm_match_step", "summary.csv"), index=False)
    cols = ["scenario", "config", "estimator", "bias_pp", "rmse_pp", "z_vs_draft",
            "z_vs_FedDSM", "z_BA_vs_noBA", "z_m4_vs_m1", "z_GM_vs_Maha", "median_n_evals",
            "median_distinct_controls"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s[cols].round(2).to_string(index=False))
    for sc in ("single_arm", "single_arm_nt50"):
        for lab in ("fedgm_treated_raw/FedGM", "feddsm_x/FedDSM", "feddsm_x/FedDSM-noBA"):
            r = ref[(ref.scenario == sc) & (ref.label == lab)]
            print(sc, lab, "RMSE %.2f pp, bias %.2f pp" % (100 * np.sqrt(r.sq.mean()),
                                                         100 * (r.tau - r.tau_true).mean()))


if __name__ == "__main__":
    main()
