"""Fed-GenMatch with replacement / reuse cap (docs/fedgm_protocol_options.md, experiment 1):
the reuse arms of results/fedgm_reuse, paired by rep with the draft's 1:1 assignment
without replacement (fedgm_ablation's fedgm_treated_raw, reuse = 1) and FedDSM.

    python experiments/checks/fedgm_reuse_summary.py
        -> results/fedgm_reuse/paired.csv

Same paired rule as fedgm_ablation_summary.py (z on the paired squared-error difference).
FedGM rows are compared with reuse-1 FedGM, FedMaha rows with reuse-1 FedMaha. Accuracy
and balance only.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fedgm_ablation_summary import ABL, ROOT, _paired, _rows  # noqa: E402

REUSE = ROOT / "results" / "fedgm_reuse"
BASE = "fedgm_treated_raw"


def main():
    abl = _rows(ABL)
    abl = abl[abl.config_id.isin([BASE, "feddsm_x"])]
    new = _rows(REUSE)
    assert (abl.groupby(["scenario", "rep"]).tau_true.first()
            .reindex(new.groupby(["scenario", "rep"]).tau_true.first().index)
            .sub(new.groupby(["scenario", "rep"]).tau_true.first()).abs().max() < 1e-12)
    d = pd.concat([abl, new], ignore_index=True)
    d["reuse_cap"] = d.config_id.map({BASE: "1 (draft)", f"{BASE}_reuse2": "2",
                                      f"{BASE}_reuse4": "4", f"{BASE}_reuseinf": "none"})
    out = []
    for (sc, lab), g in d.groupby(["scenario", "label"]):
        g = g.set_index("rep").sort_index()
        row = {"scenario": sc, "label": lab, "reuse_cap": g.reuse_cap.iloc[0], "n": len(g),
               "bias_pp": 100 * g.err.mean(), "rmse_pp": 100 * (g.err ** 2).mean() ** 0.5,
               "mc_se_bias_pp": 100 * g.err.std(ddof=1) / len(g) ** 0.5,
               "median_max_smd_bret": g.max_smd_bret.median(),
               "median_max_smd": g.max_smd.median(),
               "median_n_evals": g.n_evals.median(), "median_runtime_s": g.runtime.median()}
        if "n_distinct_controls" in g and g.n_distinct_controls.notna().any():
            row["median_distinct_controls"] = g.n_distinct_controls.median()
        est = lab.split("/")[1]
        refs = {"reuse1": d[d.label == f"{BASE}/{est}"],
                "FedDSM": d[d.label == "feddsm_x/FedDSM"]}
        for name, r in refs.items():
            r = r[r.scenario == sc].set_index("rep").err.reindex(g.index)
            if r.notna().all() and not lab.startswith(("feddsm", f"{BASE}/") if name == "reuse1"
                                                        else "feddsm"):
                diff, z = _paired(g.err, r)
                row[f"rmse_diff_vs_{name}_pp"], row[f"z_vs_{name}"] = 100 * diff, z
        out.append(row)
    res = pd.DataFrame(out).sort_values(["scenario", "label"])
    res.to_csv(REUSE / "paired.csv", index=False)
    cols = ["scenario", "label", "n", "bias_pp", "rmse_pp", "rmse_diff_vs_reuse1_pp",
            "z_vs_reuse1", "rmse_diff_vs_FedDSM_pp", "z_vs_FedDSM", "median_max_smd_bret",
            "median_max_smd", "median_distinct_controls", "median_runtime_s"]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(res[[c for c in cols if c in res]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
