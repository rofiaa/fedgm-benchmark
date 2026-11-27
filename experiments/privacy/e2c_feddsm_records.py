"""E2c: record reconstruction from FedDSM's per-(site, fold) prognostic sums, IST single-arm
(closes the gap left by N19: "solving the per-fold B'B for records is untested").

Threat model as E2b (docs/privacy_e2b.md): the attacker sees a cell's B'B and B'Y
(FedDSM v0 releases them per control site and fold) and knows the IST population's
covariates (public trial data), not who is in the dataset or the cell.
1. Members: integer program over the site's population patients,
   sum z_i vech(b_i b_i') = vech(B'B) (src/privacy/feddsm_attacks.cell_membership).
2. Outcomes: with the members found, sum y_i b_i = B'Y with y binary (cell_outcomes).
Cells above 80 patients are attempted in datasets 0-1 only (a 116-patient cell took 13 min,
a 233-patient cell was not solved in 20 min in the pilot); a time-out counts as not solved.
Evaluation only (uses the truth): uniqueness, by maximizing the disagreement with the
true answer under the same constraints (0 = the released sums allow no other answer).

    python experiments/privacy/e2c_feddsm_records.py --jobs 2
        -> results/privacy/e2c_feddsm_records/rows/rep<NN>.csv (resumable), cells.csv
    python experiments/privacy/e2c_feddsm_records.py --retry-infeasible
        (the first run predates the no-presolve retry in _milp_equal: 40 cells came back
        falsely 'infeasible'; this redoes only those)
"""

import argparse
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.configs.ist_single_arm import BASE_SEED as IST_BASE  # noqa: E402
from experiments.harness import config_seed  # noqa: E402
from src.dgps import ist  # noqa: E402
from src.estimators import feddsm  # noqa: E402
from src.privacy import feddsm_attacks as fa  # noqa: E402

OUT = ROOT / "results" / "privacy" / "e2c_feddsm_records"
REPS = range(5)
LARGE, LARGE_REPS = 80, range(2)   # cells above 80 patients: datasets 0-1 only (cost)
TIME_LIMIT, CHECK_LIMIT = 900, 300  # s: finding the members; each uniqueness check


def _dataset_index(rep, n):
    """Population rows of the dataset (the loader's draw, reproduced)."""
    rng = np.random.default_rng(np.random.SeedSequence([rep, ist._SCEN_ID["single_arm"], 1995]))
    return np.sort(rng.choice(len(ist.population()), size=n, replace=False))


def _context(rep):
    df = ist.load(rep, "single_arm", target="ATT")
    R = fa.releases(df, config_seed(IST_BASE, "single_arm", rep, "feddsm_x"))
    pop = ist.population()
    idx = _dataset_index(rep, len(df))
    Xp = pop[ist.COVARIATES].to_numpy(float)
    assert np.array_equal(Xp[idx], df[[f"X{i}" for i in range(1, 32)]].to_numpy(float))
    Bp = feddsm._basis(Xp, R["quad"], None, interactions=R["interactions"])
    return dict(df=df, R=R, idx=idx, Xp=Xp, Hp=pop.H.to_numpy(), Yp=pop.Y0.to_numpy(float),
                Bp=Bp)


def attack_cell(c, rep, k, f):
    df, R, idx, Xp, Bp, Yp = c["df"], c["R"], c["idx"], c["Xp"], c["Bp"], c["Yp"]
    W, H, Y = df.W.to_numpy(), df.H.to_numpy(), df.Y.to_numpy(float)
    cand = np.flatnonzero(c["Hp"] == k)
    n_dup = len(cand) - len(np.unique(Xp[cand], axis=0))
    cell = np.flatnonzero((W == 0) & (H == k) & (R["fold"] == f))
    members = idx[cell]
    Bc = R["B"][cell]
    BtB, BtY = Bc.T @ Bc, Bc.T @ Y[cell]
    row = dict(rep=rep, site=k, fold=f, n=len(cell), n_candidates=len(cand),
               candidate_duplicate_rows=n_dup, n_basis=Bc.shape[1],
               deaths=int(Y[cell].sum()))
    if len(cell) > LARGE and rep not in LARGE_REPS:
        row["attempted"] = False
        return row
    row["attempted"] = True
    z, status, sec = fa.cell_membership(Bp[cand], BtB, time_limit=TIME_LIMIT)
    row.update(member_status=status, member_seconds=sec, solved=z is not None)
    if z is not None:
        found = cand[z]
        row["members_exact"] = set(found) == set(members)
        row["records_exact"] = (sorted(map(tuple, Xp[found]))
                                == sorted(map(tuple, Xp[members])))
        truth = np.isin(cand, members).astype(float)
        z2, st2, _ = fa.cell_membership(Bp[cand], BtB, time_limit=CHECK_LIMIT,
                                        objective=-(1 - 2 * truth))
        row["members_max_disagreement"] = (int((z2 != truth.astype(bool)).sum())
                                           if z2 is not None else np.nan)
        row["members_unique_status"] = st2
        y, st3, sec3 = fa.cell_outcomes(Bp[found], BtY, time_limit=CHECK_LIMIT)
        row.update(outcome_status=st3, outcome_seconds=sec3)
        if y is not None and row["members_exact"]:
            yt = Yp[found]
            row["outcomes_correct"] = int((y == yt.astype(bool)).sum())
            y2, st4, _ = fa.cell_outcomes(Bp[found], BtY, time_limit=CHECK_LIMIT,
                                          objective=-(1 - 2 * yt))
            row["outcomes_max_disagreement"] = (int((y2 != yt.astype(bool)).sum())
                                                if y2 is not None else np.nan)
    print(f"rep {rep} site {k} fold {f}: n={len(cell)} status={status} "
          f"{sec:.1f}s exact={row.get('members_exact')}", flush=True)
    return row


def run_rep(rep):
    path = OUT / "rows" / f"rep{rep:02d}.csv"
    if path.exists():
        return path
    warnings.simplefilter("ignore")
    c = _context(rep)
    df = c["df"]
    sites = sorted(set(df.H.to_numpy()[df.W.to_numpy() == 0]))
    rows = [attack_cell(c, rep, k, f) for k in sites for f in range(5)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def retry_infeasible(rep):
    """Redo the cells recorded as 'infeasible' (status 2) before _milp_equal retried
    without presolve; the other rows are kept."""
    path = OUT / "rows" / f"rep{rep:02d}.csv"
    d = pd.read_csv(path)
    redo = d.index[d.member_status == 2]
    if len(redo) == 0:
        return path
    warnings.simplefilter("ignore")
    c = _context(rep)
    new = [attack_cell(c, rep, int(d.site[i]), int(d.fold[i])) for i in redo]
    d = d.drop(index=redo)
    d = pd.concat([d, pd.DataFrame(new)]).sort_values(["site", "fold"])
    d["retried_without_presolve"] = d.set_index(["site", "fold"]).index.isin(
        [(r["site"], r["fold"]) for r in new])
    d.to_csv(path, index=False)
    return path


def summarize():
    d = pd.concat(pd.read_csv(f) for f in sorted((OUT / "rows").glob("*.csv")))
    d = d[d.attempted]
    d["size_band"] = pd.cut(d.n, [0, 38, 80, 150, 1000],
                            labels=["<= 38 (basis size)", "39-80", "81-150", "> 150"])
    d["members_unique"] = d.members_max_disagreement == 0
    d["outcomes_unique"] = d.outcomes_max_disagreement == 0
    g = d.groupby("size_band", observed=True)
    cells = pd.DataFrame({
        "cells": g.size(), "patients": g.n.sum(),
        "solved_share": g.solved.mean(),
        "members_exact_share": g.members_exact.apply(lambda s: s.fillna(False).mean()),
        "members_unique_share": g.members_unique.mean(),
        "outcomes_exact_share_of_patients": g.apply(
            lambda x: x.outcomes_correct.where(x.outcomes_max_disagreement == 0, 0)
            .fillna(0).sum() / x.n.sum(), include_groups=False),
        "median_member_seconds": g.member_seconds.median()})
    cells.to_csv(OUT / "cells.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(cells.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--retry-infeasible", action="store_true",
                    help="redo cells recorded as infeasible (status 2), keep the rest")
    a = ap.parse_args()
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        with Pool(a.jobs) as pool:
            fn = retry_infeasible if a.retry_infeasible else run_rep
            for p in pool.imap_unordered(fn, REPS):
                print("wrote", p.name, flush=True)
    summarize()


if __name__ == "__main__":
    main()
