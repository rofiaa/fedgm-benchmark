"""Coverage of FedDSM's plug-in IF SE (docs/feddsm_inference.md, candidate A) on every
dataset family: results/feddsm_se/<config>/ from experiments/feddsm_se_runs.sh.

    python experiments/checks/feddsm_se_summary.py
        -> results/feddsm_se/coverage.csv

Per (family, scenario, PS, estimand, estimator): reps, bias, empirical SD of the error,
mean SE / SD, 95% IF-CI coverage (with its binomial MC SE) and width. Errors use each
row's tau_true: the sample ATE/ATT per replication for IHDP, ACIC and IST (simulated
effect), the population truth for Khellaf's DGPs and the long-tailed scenarios, and the
trial's estimate for ist_rct (a noisy reference, SE 0.62-0.71 pp, shared by every
replication: coverage there is not a check of the SE, so it is flagged).
Also -> results/feddsm_se/coverage_by_family.csv: rows pooled per family (ACIC's 77
scenarios x 20 reps are too few per scenario): coverage, mean width, and the median and
range over scenarios of SE / SD.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.summarize import Z95, load_rows, summarize  # noqa: E402

OUT = ROOT / "results" / "feddsm_se"
ESTIMATORS = ("FedDSM", "FedDSM-noBA")
NOISY_TRUTH = {"ist_rct", "ist_rct_att"}


def main():
    parts, fam = [], []
    for d in sorted(p for p in OUT.iterdir() if (p / "rows").is_dir()):
        rows = load_rows(d)
        rows = rows[rows.estimator.isin(ESTIMATORS) & np.isfinite(rows.tau)]
        s = summarize(rows)
        s.insert(0, "family", d.name)
        parts.append(s)
        for (cfg, est), g in rows.groupby(["config_id", "estimator"]):
            half = Z95 * g.se
            cov = ((g.tau - half <= g.tau_true) & (g.tau_true <= g.tau + half)).mean()
            r = s[(s.config_id == cfg) & (s.estimator == est)]
            fam.append({"family": d.name, "config_id": cfg, "estimator": est,
                        "n_scenarios": len(r), "n_rows": len(g), "cov_if": cov,
                        "cov_mcse": np.sqrt(cov * (1 - cov) / len(g)),
                        "width_if": (2 * half).mean(),
                        "se_sd_median": r.se_if_ratio.median(),
                        "se_sd_min": r.se_if_ratio.min(), "se_sd_max": r.se_if_ratio.max(),
                        "noisy_truth": d.name in NOISY_TRUTH})
    fam = pd.DataFrame(fam)
    fam.to_csv(OUT / "coverage_by_family.csv", index=False)
    res = pd.concat(parts, ignore_index=True)
    res["cov_mcse"] = np.sqrt(res.cov_if * (1 - res.cov_if) / res.n_reps)
    res["bias_over_sd"] = res.bias / res.emp_sd
    res["noisy_truth"] = res.family.isin(NOISY_TRUTH)
    keep = ["family", "scenario", "config_id", "estimator", "n_reps", "n_undefined",
            "tau_true", "bias", "emp_sd", "bias_over_sd", "mean_se_if", "se_if_ratio",
            "cov_if", "cov_mcse", "width_if", "noisy_truth"]
    res = res[keep]
    res.to_csv(OUT / "coverage.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20,
                           "display.max_rows", 500):
        small = res[(res.estimator == "FedDSM") & ~res.family.str.contains("acic")]
        print(small.drop(columns=["estimator", "noisy_truth"]).round(3).to_string(index=False))
        print()
        print(fam.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
