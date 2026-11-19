"""ACIC 2016 results broken down by the competition's design knobs.

    python experiments/checks/acic_by_knob.py   # -> results/checks/acic_by_knob.csv

The 77 settings vary six knobs (aciccomp2016::parameters_2016): treatment model, % treated,
overlap (full, or violated along one term), response model, alignment, effect heterogeneity.
Per setting: RMSE over its 20 replications (as in N9). Per knob level: the mean of the
per-setting RMSEs and the number of settings where the method beats FedDSM. Same runs as
all_methods_table.py. Accuracy only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.checks.all_methods_table import METHODS, _load
from src.dgps import acic2016

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"ATE": ["feddsm_acic", "feddsm_acic_flex", "feddsm_acic_dsmrf"],
        "ATT": ["feddsm_acic_att", "feddsm_acic_flex_att", "feddsm_acic_dsmrf_att"]}
KNOBS = {"overlap.trt": "overlap", "model.trt": "treatment model", "model.rsp": "response model",
         "root.trt": "% treated", "te.hetero": "effect heterogeneity"}


def main():
    s = acic2016.settings()
    rows = []
    for est, runs in RUNS.items():
        d = _load(runs)
        t = "" if est == "ATE" else "ATT-"
        labs = {name: pat.format(t=t, dsm="feddsm_x") for name, pat in METHODS.items()}
        labs = {k: v for k, v in labs.items() if v in set(d.label)}
        r = (d[d.label.isin(labs.values())].assign(e2=lambda x: x.err ** 2)
             .groupby(["scenario", "label"]).e2.mean() ** 0.5).unstack()
        r = r.rename(columns={v: k for k, v in labs.items()})
        r.index = r.index.str.extract(r"(\d+)$", expand=False).astype(int)  # "acic07" -> 7
        r = r.join(s.set_index("setting"))
        for knob, kname in KNOBS.items():
            for level, g in r.groupby(knob):
                for m in labs:
                    rows.append(dict(estimand=est, knob=kname, level=str(level), method=m,
                                     settings=len(g), mean_rmse=g[m].mean(),
                                     beats_feddsm=int((g[m] < g["FedDSM"]).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "checks" / "acic_by_knob.csv", index=False)
    wide = out.pivot_table(index=["estimand", "knob", "level", "settings"], columns="method",
                           values="mean_rmse", sort=False)
    with pd.option_context("display.width", 250, "display.max_rows", 80):
        print(wide[[m for m in METHODS if m in wide]].round(3).to_string())


if __name__ == "__main__":
    main()
