"""LaLonde illustration for docs/fedgm_heavytail.md: NSW-DW treated vs PSID-1 or CPS-1
controls, controls split into 5 sites by pre-treatment earnings. One estimate per method;
benchmark $1,794 (SE $671), so it cannot rank methods (findings N6).

    python -m experiments.checks.lalonde_heavytail DW_DIR
"""

import sys

import numpy as np
import pandas as pd

from experiments.checks.lalonde_ps import BENCHMARK, BENCHMARK_SE, _frame, _load
from experiments.configs.heavytail_common import proposal_and_ours, references

if __name__ == "__main__":
    raw, rows = _load(sys.argv[1]), []
    nsw = raw["nsw_dw"]
    for name in ("psid_controls", "cps_controls"):
        df = _frame(pd.concat([nsw[nsw.treat == 1], raw[name]], ignore_index=True))
        prior = (df.X7 + df.X8).rank(method="first", pct=True)
        df["H"] = np.where(df.W == 1, 0, 1 + np.minimum((prior * 5).astype(int), 4))
        for cfg in proposal_and_ours() + references():
            for est, r in cfg.run(df, 1, 0).items():
                rows.append(dict(controls=name[:4], config=cfg.config_id, estimator=est, tau=r["tau"],
                                 se_prop=r.get("se_prop"), se_pop=r.get("se_pop"),
                                 n_selected=r.get("n_selected"), generations=r.get("generations")))
    d = pd.DataFrame(rows)
    d["z_vs_benchmark"] = (d.tau - BENCHMARK) / np.sqrt(BENCHMARK_SE ** 2 + d.se_pop.astype(float).fillna(0) ** 2)
    d.to_csv("results/checks/lalonde_heavytail.csv", index=False)
    keep = d[~d.estimator.isin(["FedGM", "FedLW", "FedMaha"])]
    print(keep.round(2).to_string(index=False))
