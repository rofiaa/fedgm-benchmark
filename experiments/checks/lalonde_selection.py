"""LaLonde arms of docs/fedgm_selection.md Part V (design fixed 2026-12-06, before the run): does a different selection
keep age / black / married, and does the w1_binned objective balance the zero-earnings mass?

Layouts psid_rand and cps_rand (docs/lalonde_case.md), seeds 0-19, ATT on re78, 4 matches with replacement,
binned_t correction. Arms (label: selection, objective):
  cur        outcome LASSO 1-SE, max |SMD|          FedGM (full search), FedMaha   (reference)
  smd05      (a) cur ∪ raw |SMD| > 0.5, max |SMD|   FedGM, FedMaha
  min        (c) outcome LASSO min loss, max |SMD|  FedGM, FedMaha
  w1         (b) outcome LASSO 1-SE, w1_binned      FedGM
  all        all 8, max |SMD|                       FedGM-all                      (reference for (b))
  all_w1     (b) all 8, w1_binned                   FedGM-all

    python -m experiments.checks.lalonde_selection DW_DIR [--cpus N] [--limit N]
  -> results/checks/lalonde_case/selection.csv
"""

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from experiments.checks.lalonde_case import BA, OUT, _ci, _init, balance, frame

LAYOUTS = ("psid_rand", "cps_rand")
SEEDS = range(20)
SEL = dict(select="outcome", rule="1se", prognostic=False, empty="all", target="ATT")
ARMS = {"cur": (dict(SEL), ["FedGM", "FedMaha"]),
        "smd05": (dict(SEL, smd_union=0.5), ["FedGM", "FedMaha"]),
        "min": (dict(SEL, rule="min"), ["FedGM", "FedMaha"]),
        "w1": (dict(SEL, objective="w1_binned"), ["FedGM"]),
        "all": (dict(SEL, select="none"), ["FedGM"]),
        "all_w1": (dict(SEL, select="none", objective="w1_binned"), ["FedGM"])}


def one(job):
    from experiments.configs.prog_e2e_common import FIX
    from src.estimators import fedgm_select
    layout, seed = job
    df = frame(layout)
    rows = []
    for arm, (cfg, est) in ARMS.items():
        out = fedgm_select.estimate_multi(df, est, **cfg, **FIX, ba_models=(BA,), se=True, seed=seed)
        for e in est:
            r, rb = out[e], out[f"{e}-BA@{BA}"]
            bal = balance(df, r["unit_weights"].to_numpy(), r.get("selected") if cfg["select"] != "none" else None)
            rows.append(_ci(dict(layout=layout, outcome="re78", seed=seed, arm=arm, method=e, tau_noba=r["tau"],
                                 tau=rb["tau"], se=rb["se_cond"], se_pop=rb["se_pop"], n_selected=r.get("n_selected"),
                                 selected=" ".join(r.get("selected") or []),
                                 union_added=" ".join(r.get("union_added") or []),
                                 generations=r.get("generations"), runtime=r.get("runtime"), **bal)))
    return rows


def report(d):
    names = ["age", "education", "black", "hispanic", "married", "nodegree", "re74", "re75", "u74", "u75"]
    g = d.groupby(["layout", "arm", "method"], sort=False)
    t = g[["max_smd", "max_ks", "max_logvr", "smd_u74", "smd_u75"]].median()
    t[["smd_u74", "smd_u75"]] = t[["smd_u74", "smd_u75"]].abs()
    t["n_sel"] = g.n_selected.median()
    t["tau"], t["sd_tau"], t["se"] = g.tau.median(), g.tau.std(), g.se.median()
    print("Medians over seeds\n", t.round(3).to_string(), "\n")
    print("Median |SMD| per covariate\n",
          g[[f"smd_{n}" for n in names]].median().abs().round(2).to_string(), "\n")
    print("Selections (count over seeds)\n",
          d[d.method == "FedMaha"].groupby(["layout", "arm"]).selected.agg(lambda s: s.value_counts().to_dict())
          .to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dw_dir")
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    path = f"{OUT}/selection{'' if a.limit is None else '_smoke'}.csv"
    if a.report:
        report(pd.read_csv(path))
        raise SystemExit
    from experiments.checks.lalonde_ps import _load
    raw = _load(a.dw_dir)
    J = [(lay, s) for s in SEEDS for lay in LAYOUTS][:a.limit]
    rows = []
    with mp.get_context("spawn").Pool(a.cpus, initializer=_init, initargs=(raw,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, J, chunksize=1)):
            rows += r
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{i + 1}/{len(J)}", flush=True)
    report(pd.DataFrame(rows))
