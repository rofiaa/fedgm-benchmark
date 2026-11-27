"""Is FedDSM's IF SE right on ACIC 2016, conditional on the dataset? (follow-up to D1)

ACIC draws a new response surface (mu0, mu1) in every replication, so the spread of
the error over replications mixes each surface's own matching bias with sampling noise.
This check holds one replication fixed (X, sites, W, mu0, mu1, cross-fitting folds) and
redraws only the outcome noise: Y* = mu_W + e*, e* resampled with replacement from the
replication's own noise y - mu_W. The truth (noiseless SATE / SATT) does not change.
Per (setting, rep, target): the conditional bias and SD of tau-hat over the redraws,
and the mean IF SE. If SE / conditional SD is about 1, the SE is right for the noise,
and undercoverage over replications comes from per-dataset bias.

Settings 1, 8, ..., 71 (every 7th), replications 0-3, 50 redraws, ATT and ATE.

    python experiments/checks/feddsm_acic_conditional.py --jobs 6
        -> results/checks/feddsm_acic_conditional/rows/<target>_s<SS>_r<R>.csv
        -> results/checks/feddsm_acic_conditional/summary.csv

Resumable: (target, setting, rep) files already written are skipped.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "checks" / "feddsm_acic_conditional"
SETTINGS = list(range(1, 78, 7))
REPS = range(4)
DRAWS = 50
TARGETS = ("ATT", "ATE")
Z95 = 1.959963984540054


def _noise_draws(setting, rep):
    """The replication's noiseless surfaces and its own noise vector."""
    from src.dgps import acic2016
    _, acic, inp, _ = acic2016._r()
    sim = acic.dgp_2016(inp, int(setting), int(rep) + 1)
    get = lambda k: np.asarray(sim.rx2(k), dtype=float)  # noqa: E731
    w, y, mu0, mu1 = get("z").astype(int), get("y"), get("mu.0"), get("mu.1")
    return w, mu0, mu1, y - np.where(w == 1, mu1, mu0)


def task(target, setting, rep):
    from src.dgps import acic2016
    from src.estimators import feddsm
    df = acic2016.load(rep, setting, target)
    w, mu0, mu1, eps = _noise_draws(setting, rep)
    assert (w == df.W.to_numpy()).all()
    mu_w = np.where(w == 1, mu1, mu0)
    truth = df.attrs["tau_true"]
    seed = int(np.random.SeedSequence([setting, rep, 20261120]).generate_state(1)[0])
    rows = []
    for draw in range(-1, DRAWS):  # -1: the competition's own outcome
        d = df.copy()
        if draw >= 0:
            rng = np.random.default_rng([setting, rep, draw, 20261120])
            d["Y"] = mu_w + rng.choice(eps, size=len(eps), replace=True)
        res = feddsm.estimate_multi(d, ["FedDSM", "FedDSM-noBA"], target=target, ps="x",
                                    seed=seed)
        for est, r in res.items():
            rows.append(dict(target=target, setting=setting, rep=rep, draw=draw,
                             estimator=est, tau=r["tau"], se=r["se"], tau_true=truth,
                             noise_sd=float(eps.std()), runtime=r["runtime"]))
    path = OUT / "rows" / f"{target}_s{setting:02d}_r{rep}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def summarize():
    d = pd.concat(pd.read_csv(f) for f in sorted((OUT / "rows").glob("*.csv")))
    d["err"] = d.tau - d.tau_true
    d["covers"] = (d.err.abs() <= Z95 * d.se)
    redraw = d[d.draw >= 0]
    g = redraw.groupby(["target", "estimator", "setting", "rep"])
    per = g.agg(cond_bias=("err", "mean"), cond_sd=("err", "std"), mean_se=("se", "mean"),
                cov_redraws=("covers", "mean"), noise_sd=("noise_sd", "first")).reset_index()
    per["se_over_cond_sd"] = per.mean_se / per.cond_sd
    per["bias_over_cond_sd"] = per.cond_bias / per.cond_sd
    orig = d[d.draw == -1].set_index(["target", "estimator", "setting", "rep"])
    per = per.join(orig[["err", "se", "covers"]].rename(columns={
        "err": "orig_err", "se": "orig_se", "covers": "orig_covers"}),
        on=["target", "estimator", "setting", "rep"])
    per.to_csv(OUT / "summary.csv", index=False)
    agg = per.groupby(["target", "estimator"]).agg(
        datasets=("rep", "size"), median_se_over_cond_sd=("se_over_cond_sd", "median"),
        min_se_over_cond_sd=("se_over_cond_sd", "min"),
        max_se_over_cond_sd=("se_over_cond_sd", "max"),
        median_abs_bias_over_cond_sd=("bias_over_cond_sd", lambda s: s.abs().median()),
        cov_redraws=("cov_redraws", "mean"), cov_orig=("orig_covers", "mean"))
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(agg.round(3).to_string())
    return per, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        todo = [(t, s, r) for t in TARGETS for s in SETTINGS for r in REPS
                if not (OUT / "rows" / f"{t}_s{s:02d}_r{r}.csv").exists()]
        print(f"{len(todo)} (target, setting, rep) tasks of {DRAWS + 1} fits", flush=True)
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futs = [pool.submit(task, *x) for x in todo]
            for i, f in enumerate(as_completed(futs), 1):
                print(f"[{i}/{len(todo)}] wrote {f.result().name}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
