"""Paired comparison for docs/fedgm_selection.md (Part 1 and Part 2).

Each arm's FedGM / FedMaha is paired by (scenario, rep) with a reference row:
  - the ablation's fedgm_treated_raw (baseline), feddsm_x/FedDSM (reference),
  - for Part 2's *_fix arms, also the same arm in Part 1.
z = mean paired difference in squared error / its SE (|z| > 2: a difference).

    python experiments/compare_fedgm_select.py
    # -> results/fedgm_select{,_fix}/paired.csv, results/fedgm_select_fix/ablation.csv
"""

import glob
import os

import numpy as np
import pandas as pd

ROOT = "results"
EXTRA = ["max_smd", "max_smd_bret", "objective", "n_evals", "n_selected", "runtime"]


def load(folder):
    files = glob.glob(os.path.join(ROOT, folder, "rows", "*", "rep*.csv"))
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["label"] = d.config_id + "/" + d.estimator
    d["sq"] = (d.tau - d.tau_true) ** 2
    return d


def paired(a, b):
    """Rows of arm a and reference b on the same (scenario, rep): RMSE difference (pp) and z."""
    m = a.merge(b[["scenario", "rep", "sq"]], on=["scenario", "rep"], suffixes=("", "_ref"))
    diff = m.sq - m.sq_ref
    if len(m) < 2:
        return np.nan, np.nan, len(m)
    rd = 100 * (np.sqrt(m.sq.mean()) - np.sqrt(m.sq_ref.mean()))
    return rd, diff.mean() / (diff.std(ddof=1) / np.sqrt(len(m))), len(m)


def summarize(d, refs):
    out = []
    for (sc, lab), g in d.groupby(["scenario", "label"]):
        row = dict(scenario=sc, label=lab, n=len(g), bias_pp=100 * (g.tau - g.tau_true).mean(),
                   rmse_pp=100 * np.sqrt(g.sq.mean()))
        for c in EXTRA:
            if c in g and g[c].notna().any():
                row[f"median_{c}"] = g[c].median()
        for name, ref in refs(lab).items():
            r = ref[ref.scenario == sc]
            if len(r):
                rd, z, n = paired(g, r)
                row[f"rmse_diff_vs_{name}_pp"], row[f"z_vs_{name}"] = rd, z
        out.append(row)
    return pd.DataFrame(out)


def main():
    abl = load("fedgm_ablation")
    base = abl[abl.label == "fedgm_treated_raw/FedGM"]
    dsm = abl[abl.label == "feddsm_x/FedDSM"]
    p1, p2 = load("fedgm_select"), load("fedgm_select_fix")

    def refs1(lab):
        return {"baseline": base, "FedDSM": dsm}

    def refs2(lab):
        r = refs1(lab)
        twin = lab.replace("_fix/", "/")
        if twin != lab and len(p1):
            r["part1"] = p1[p1.label == twin]
        return r

    for d, refs, folder in [(p1, refs1, "fedgm_select"), (p2, refs2, "fedgm_select_fix")]:
        if len(d):
            s = summarize(d, refs)
            s.to_csv(os.path.join(ROOT, folder, "paired.csv"), index=False)
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(folder)
                print(s.round(3).to_string(index=False))


# Ablation table (selection × m̂0 × corrections), FedGM only, from the paired.csv files.
FACTORS = {  # label: (selection, m̂0, corrections)
    "fedgm_treated_raw": ("none", "no", "none"),
    "fgs_den_all": ("none", "no", "denominator"),
    "fgs_fix_all": ("none", "no", "both"),
    "fgs_all_prog": ("none", "yes", "none"),
    "fgs_double_min": ("double, CV min", "no", "none"),
    "fgs_double_min_prog": ("double, CV min", "yes", "none"),
    "fgs_double_1se_prog": ("double, 1-SE", "yes", "none"),
    "fgs_outcome_1se_prog": ("outcome, 1-SE", "yes", "none"),
}
FACTORS.update({f"{k}_fix": (s, p, "both") for k, (s, p, c) in FACTORS.items()
                if k.startswith("fgs_") and c == "none"})


def ablation():
    abl = pd.read_csv(os.path.join(ROOT, "fedgm_ablation", "paired.csv"))
    abl = abl[abl.scenario.isin(["single_arm", "single_arm_nt50"])]
    abl = abl.rename(columns={"median_max_smd_bret": "median_objective",
                              "median_runtime_s": "median_runtime"})
    parts = [abl] + [pd.read_csv(os.path.join(ROOT, f, "paired.csv"))
                     for f in ("fedgm_select", "fedgm_select_fix")]
    d = pd.concat(parts, ignore_index=True)
    d = d[d.label.str.endswith("/FedGM")]
    d["config"] = d.label.str.replace("/FedGM", "", regex=False)
    d = d[d.config.isin(FACTORS)]
    draft = d[d.config == "fedgm_treated_raw"].set_index("scenario").rmse_pp
    d["rel_rmse"] = d.rmse_pp / d.scenario.map(draft)
    w = d.pivot(index="config", columns="scenario",
                values=["rmse_pp", "z_vs_baseline", "rel_rmse", "median_n_evals"])
    w.columns = [f"{a}_{'235' if b == 'single_arm' else '50'}" for a, b in w.columns]
    w["mean_rel_rmse"] = w[["rel_rmse_235", "rel_rmse_50"]].mean(axis=1)
    f = pd.DataFrame(FACTORS, index=["selection", "m0", "corrections"]).T
    w = f.join(w, how="inner").sort_values("mean_rel_rmse")
    w.to_csv(os.path.join(ROOT, "fedgm_select_fix", "ablation.csv"), index_label="config")
    cols = ["selection", "m0", "corrections", "rmse_pp_235", "z_vs_baseline_235",
            "rmse_pp_50", "z_vs_baseline_50", "mean_rel_rmse", "median_n_evals_235"]
    with pd.option_context("display.width", 250):
        print(w[cols].round(3).to_string())


if __name__ == "__main__":
    main()
    ablation()
