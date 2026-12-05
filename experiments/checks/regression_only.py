"""Does matching add anything beyond the outcome model? tau = mean over treated of
Y - m0(x), with m0 the same cross-fitted binned_t score as Fed-GenMatch's bias adjustment
(no matching), paired with the no-search pipeline (sel_c FedMaha-BA@binned_t, same machine).

    python -m experiments.checks.regression_only [acic ist ihdp] [--limit N]
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load
from experiments.configs.prog_e2e_common import _dataset_seed
from src.estimators.prognostic_private import control_score_private

OUT = "results/checks/regression_only"


def _scenarios(fam):
    if fam == "acic":
        from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS
    elif fam == "ist":
        from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS
    else:
        from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS
    return BASE_SEED, SCENARIOS


def one(job):
    fam, name, rep = job
    _, scen = _scenarios(fam)
    s = next(x for x in scen if x.name == name)
    df = s.generate(rep)
    X = df[[f"X{i}" for i in range(1, sum(c[0] == "X" and c[1:].isdigit() for c in df) + 1)]].to_numpy(float)
    W, Y, H = df.W.to_numpy(int), df.Y.to_numpy(float), df.H.to_numpy(int)
    fold = int(np.random.SeedSequence(_dataset_seed(df)).generate_state(3)[1])
    m0, _ = control_score_private(X, Y, W, H, fold, "binned_t", level="L1")
    return dict(family=fam, scenario=name, rep=rep, tau_reg=float((Y - m0)[W == 1].mean()),
                tau_check=df.attrs["tau_true"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fams", nargs="*", default=["acic", "ist", "ihdp"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    for fam in a.fams:
        ref = load(f"fedgm_seltreated_{fam}")
        ref = ref[(ref.config_id == "sel_c") & ref.estimator.isin(["FedMaha-BA@binned_t", "FedMaha"])]
        jobs = [(fam, s, int(r)) for s, r in ref[["scenario", "rep"]].drop_duplicates().to_numpy()]
        jobs, t0 = jobs[:a.limit], time.time()
        with Pool(a.jobs) as p:
            d = pd.DataFrame(p.map(one, jobs, chunksize=1))
        print(fam, len(d), f"{time.time() - t0:.0f}s")
        if a.limit is None:
            d.to_csv(os.path.join(OUT, f"{fam}.csv"), index=False)
        w = ref[ref.estimator == "FedMaha-BA@binned_t"][["scenario", "rep", "tau", "tau_true"]]
        m = d.merge(w, on=["scenario", "rep"])
        print("truth mismatch (max):", (m.tau_check - m.tau_true).abs().max())
        m["a"], m["b"] = (m.tau_reg - m.tau_true) ** 2, (m.tau - m.tau_true) ** 2
        for sc, g in ([("all", m)] if fam == "acic" else list(m.groupby("scenario"))):
            if fam == "acic":
                s = g.groupby("scenario")[["a", "b"]].mean().pipe(np.sqrt)
                v, r1, r2 = np.log(s.a / s.b), s.a.mean(), s.b.mean()
                extra = f"ratio {np.exp(v.mean()):.3f}, regression better in {(v < 0).sum()}/{len(v)}"
            else:
                v, r1, r2, extra = g.a - g.b, np.sqrt(g.a.mean()), np.sqrt(g.b.mean()), ""
            print(f"{fam} {sc}: regression only {r1:.4f} vs matching + correction {r2:.4f}, "
                  f"z {v.mean() / (v.std(ddof=1) / np.sqrt(len(v))):+.2f} {extra}")
