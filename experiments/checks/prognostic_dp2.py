"""DP step 1 (docs/prognostic_privacy.md, "DP step 1", fixed 2026-11-27 before the run):
the prognostic score under DP with smaller releases.

Same datasets, seeds and metrics as phase 1 (experiments/checks/prognostic_screen.py):
ACIC reps 20-29 (770), IHDP 0-99, IST single_arm / single_arm_nt50 reps 300-349.
Variants (Gaussian noise on the per-fold sums, (ε, 1e-6)-DP per control; L1 = no noise,
minimum count 10 per bin and fold):
- bt_all_cons: binned_t, all covariates, deciles, phase 1's conservative sensitivity
  (reproduction: must equal the screen's binned_t rows exactly, same noise seeds);
- bt_all: the same with the tight sensitivity;
- bt_selc_q: covariates of the strict outcome LASSO among the controls (1-SE; all-X
  fallback), cut-points at the treated quartiles, tight. The selection itself releases
  sums of the controls (not protected here): a reference for what selection buys;
- bt_selt_q: covariates of the outcome LASSO among the treated (min-loss rule; free),
  treated quartiles, tight;
- main_selc, main_selt: main effects only on the same two selections, tight;
- <variant>_psd for the five tight variants: the same noise draw, each fold's noisy F'F
  projected to the nearest PSD matrix (post-processing; added after the smoke test, which
  showed blow-ups that were not monotone in ε).

    python experiments/checks/prognostic_dp2.py --jobs 2         # all families
    python experiments/checks/prognostic_dp2.py --summarize      # -> summary.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.checks.prognostic_screen import FAMILIES, _h, _metrics, load, tasks  # noqa: E402

OUT = "results/checks/prognostic_dp2"
LEVELS = ("L1", 10.0, 3.0, 1.0)
BASE = ("bt_all", "bt_selc_q", "bt_selt_q", "main_selc", "main_selt")
VARIANTS = ("bt_all_cons",) + BASE + tuple(v + "_psd" for v in BASE)


def features(X, W, Y, H, fold, pub10, pub4, cols, binned, level):
    from src.estimators import prognostic_private as pp
    pub = pub10 if cols is None else pub4
    Z = pp.scale(X, pub)
    idx = np.arange(X.shape[1]) if cols is None else np.asarray(cols, int)
    parts = [Z[:, idx]]
    if binned:
        T, owner = pp.bin_columns(X, pub)
        sel = np.isin(owner, idx)
        T, owner = T[:, sel], owner[sel]
        if level == "L1" and T.shape[1]:
            T = T[:, pp.k_rule_columns(T, owner, fold, W == 0)]
        parts.append(T)
    return np.column_stack(parts + [np.ones(len(W))])


def run_one(task):
    family, scenario, rep = task
    path = os.path.join(OUT, "rows", family, f"{scenario}_rep{rep:03d}.csv")
    if os.path.exists(path):
        return path
    from src.estimators import prognostic_private as pp
    from src.estimators.prognostic import fold_labels, lasso_select

    df, truth = load(family, scenario, rep)
    x_cols = [c for c in df.columns if c.startswith("X")]
    X = df[x_cols].to_numpy(float)
    W, H, Y = df.W.to_numpy(int), df.H.to_numpy(int), df.Y.to_numpy(float)
    ss = np.random.SeedSequence([2026, 11, 22, FAMILIES[family], _h(scenario), rep])
    seed = int(ss.generate_state(1)[0])          # the screen's dataset seed
    fold = fold_labels(W, H, 0, seed)
    pub10, pub4 = pp.public_info(X, W, Y), pp.public_info(X, W, Y, bins=4)
    t0 = time.perf_counter()
    selc = lasso_select(X[W == 0], Y[W == 0], "linear", seed=seed % 2**31, rule="1se")
    selt = lasso_select(X[W == 1], Y[W == 1], "linear", seed=seed % 2**31, rule="min")
    t_sel = time.perf_counter() - t0
    sel = {"c": list(selc) or list(range(X.shape[1])), "t": list(selt) or list(range(X.shape[1]))}
    spec = {"bt_all_cons": (None, True, "conservative"), "bt_all": (None, True, "tight"),
            "bt_selc_q": (sel["c"], True, "tight"), "bt_selt_q": (sel["t"], True, "tight"),
            "main_selc": (sel["c"], False, "tight"), "main_selt": (sel["t"], False, "tight")}
    spec.update({v + "_psd": spec[v] for v in BASE})
    rows = []
    for v in VARIANTS:
        cols, binned, sens = spec[v]
        for lv in LEVELS:
            t0 = time.perf_counter()
            F = features(X, W, Y, H, fold, pub10, pub4, cols, binned, lv)
            # bt_all_cons uses the screen's noise seed for binned_t (reproduction)
            ns = _h("binned_t" if v == "bt_all_cons" else v, lv, seed)
            # a _psd variant shares its base's noise draw: the repair is the only difference
            ns = _h(v[:-4], lv, seed) if v.endswith("_psd") else ns
            m, info = pp.sums_ridge(F, Y, W, H, seed, lv, pub10, noise_seed=ns, sens=sens,
                                    psd=v.endswith("_psd"))
            r = dict(family=family, scenario=scenario, rep=rep, variant=v, level=str(lv),
                     p=info["p"], n_released=info["n_released"], sigma=info["sigma"],
                     lam=info["lam"], n_cov=len(cols) if cols is not None else X.shape[1],
                     n_selc=len(selc), n_selt=len(selt), t_select=t_sel,
                     runtime=time.perf_counter() - t0)
            r.update(_metrics(family, m, truth, W))
            rows.append(r)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def summarize():
    import glob
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f"{OUT}/rows/*/*.csv")], ignore_index=True)
    agg = {"datasets": ("rep", "size"), "p": ("p", "median"), "n_cov": ("n_cov", "median")}
    for c in ("r2_t", "brier_t", "auc_t"):
        if c in d:
            agg[c + "_median"] = (c, "median")
            agg[c + "_mean"] = (c, "mean")
    s = d.groupby(["family", "variant", "level"]).agg(**agg).reset_index()
    s.to_csv(f"{OUT}/summary.csv", index=False)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILIES), action="append")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(summarize().round(3).to_string(index=False))
        sys.exit()
    todo = [t for f in (a.family or list(FAMILIES)) for t in tasks(f)]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for p in pool.imap_unordered(run_one, todo):
                print("wrote", p, flush=True)
    else:
        for t in todo:
            print("wrote", run_one(t), flush=True)
