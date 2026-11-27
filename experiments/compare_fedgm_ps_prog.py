"""Summary for docs/fedgm_ps_prog.md (PS and prognostic models in Fed-GenMatch).

Per arm and scenario: RMSE, bias, paired squared-error z against the centre
(fpp_x_quad_logit; scores-only arms also against fpp_s_quad_logit), the draft
(fedgm_treated_raw/FedGM) and FedDSM; runtime and rounds (presearch_rounds + n_evals).

    python experiments/compare_fedgm_ps_prog.py   # -> results/fedgm_ps_prog/summary.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load, paired

ROOT = "results"
FOLDER = "fedgm_ps_prog"


def main():
    d = load(FOLDER)
    d["rounds"] = d.get("presearch_rounds", 0).fillna(0) + d.n_evals.fillna(0)
    refs = {"centre": "fpp_x_quad_logit/FedGM", "draft": "fedgm_treated_raw/FedGM",
            "FedDSM": "feddsm_x/FedDSM", "noPS": "fpp_x_quad_none/FedGM",
            "s_centre": "fpp_s_quad_logit/FedGM"}
    out = []
    for (sc, lab), g in d.groupby(["scenario", "label"]):
        row = dict(scenario=sc, label=lab, n=len(g),
                   bias_pp=100 * (g.tau - g.tau_true).mean(),
                   rmse_pp=100 * np.sqrt(g.sq.mean()),
                   median_runtime_s=g.runtime.median(),
                   median_presearch_rounds=g.presearch_rounds.median()
                   if "presearch_rounds" in g else np.nan,
                   median_n_evals=g.n_evals.median() if "n_evals" in g else np.nan,
                   median_rounds=g.rounds.median(), median_max_smd=g.max_smd.median())
        for name, ref in refs.items():
            if name == "s_centre" and "/fpp_s_" not in "/" + lab:
                continue
            r = d[(d.scenario == sc) & (d.label == ref)]
            if len(r) and ref != lab:
                rd, z, n = paired(g, r)
                row[f"rmse_diff_vs_{name}_pp"], row[f"z_vs_{name}"] = rd, z
        out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(ROOT, FOLDER, "summary.csv"), index=False)
    show = s[s.label.str.endswith(("/FedGM", "/FedDSM"))]
    cols = ["scenario", "label", "n", "bias_pp", "rmse_pp", "z_vs_centre", "z_vs_s_centre",
            "z_vs_noPS", "z_vs_draft", "z_vs_FedDSM", "median_runtime_s",
            "median_presearch_rounds", "median_n_evals", "median_max_smd"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(show[[c for c in cols if c in show]].round(3).to_string(index=False))
        maha = s[s.label.str.endswith("/FedMaha")]
        print("\nFedMaha (w = 1):")
        print(maha[["scenario", "label", "rmse_pp", "z_vs_draft", "z_vs_FedDSM"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
