"""E2d: does pooling FedDSM's prognostic sums across sites protect them? (the protection
for D2; docs/feddsm_protocol.md v1)

The cross-fitted prognostic fit needs only each fold's sums totalled over the control
sites (the fit for fold f uses the other folds' totals). Under secure aggregation those
5 totals (about 550 patients each on IST) are all the coordinator learns, instead of
the 45 per-(site, fold) cells. E2b's tracing attack (src/privacy/mia.py) is run on both
releases, on E2b's 10 datasets, seeds, reference and non-member pools.

Record reconstruction (D2) is not rerun on the totals: cells over 150 patients already
exceed its time budget, so a time-out would say nothing about the totals' safety.

    python experiments/privacy/e2d_feddsm_pooled_folds.py --jobs 5
        -> results/privacy/e2d_feddsm_pooled_folds/rows.csv, summary.csv
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.configs.ist import BASE_SEED as IST_BASE  # noqa: E402
from experiments.harness import config_seed  # noqa: E402
from experiments.privacy.e2b_feddsm import REPS, _mia_row, _outsiders  # noqa: E402
from src.dgps import ist  # noqa: E402
from src.privacy import feddsm_attacks as fa, mia  # noqa: E402

OUT = ROOT / "results" / "privacy" / "e2d_feddsm_pooled_folds"


def run_rep(rep):
    df = ist.load(rep, "single_arm", target="ATT")
    R = fa.releases(df, config_seed(IST_BASE, "single_arm", rep, "feddsm_x"))
    X = df[[f"X{i}" for i in range(1, 32)]].to_numpy(float)
    W, H, Y = df.W.to_numpy(), df.H.to_numpy(), df.Y.to_numpy(float)
    XY = np.column_stack([X, Y])
    ref, pool = _outsiders(rep, df)
    att = mia.TracingAttack(ref, fa.prognostic_features(R["quad"], R["interactions"]))
    rows = []
    for f in range(5):
        fold = (W == 0) & (R["fold"] == f)
        rows.append(_mia_row(att, XY[fold], pool, rep=rep, release="fold_total",
                             site=-1, fold=f))
        for k in sorted(set(H[W == 0])):
            rows.append(_mia_row(att, XY[fold & (H == k)], pool, rep=rep,
                                 release="site_fold_cell", site=k, fold=f))
    print(f"rep {rep} done", flush=True)
    return pd.DataFrame(rows)


def summarize(d):
    d = d.copy()
    d["band"] = np.where(d.release == "fold_total", "fold total (all sites)",
                         pd.cut(d.n, [0, 30, 150, 1000],
                                labels=["cell <= 30", "cell 31-150", "cell > 150"]).astype(str))
    met = ["auroc", "tpr_at_0.01", "tpr_at_0.001", "advantage", "eps_lb_at_0.01",
           "auroc_pred", "tpr_at_0.01_pred", "D_eff"]
    g = d.groupby("band")
    s = g[met].median()
    s["releases"], s["n_min"], s["n_max"] = g.size(), g.n.min(), g.n.max()
    s["auroc_max"], s["tpr_at_0.01_max"] = g.auroc.max(), g["tpr_at_0.01"].max()
    s.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        with Pool(a.jobs) as p:
            d = pd.concat(p.map(run_rep, list(REPS), chunksize=1))
        d.to_csv(OUT / "rows.csv", index=False)
    summarize(pd.read_csv(OUT / "rows.csv"))


if __name__ == "__main__":
    main()
