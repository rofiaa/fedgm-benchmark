"""E3: does protocol option O1 (local matching; sites send each treated unit's minimum
distance) leak the controls? (docs/fedgm_protocol_options.md, experiment 2)

IST single-arm, the draft's treated-raw normaliser, the GA run with replacement (O1).
The coordinator sees, per evaluation, each site's n_t minimum squared distances and the
weights w. Attack (src/privacy/fedgm_attacks.py): blind recovery of the linear pieces
of each (site, treated) series -> |z_t - z_c| per whitened coordinate; controls that are
nearest to two treated units are solved exactly by sign agreement; the others get each
sign from the population mean (the attacker's prior, as in E2). The attacker recovers
whitened rows z = x S; x itself only on the range of S (treated_raw is rank-deficient
when some covariate is constant among the treated), so exactness is scored on both.

    python experiments/privacy/e3_fedgm_o1.py --jobs 2
        -> results/privacy/e3_fedgm_o1/rows/*.csv (one per dataset, resumable), cells.csv
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dgps import ist  # noqa: E402
from src.privacy import fedgm_attacks as fa  # noqa: E402

OUT = ROOT / "results" / "privacy" / "e3_fedgm_o1"
BASE = 20261120
REPS = range(5)
NTS = (None, 50)          # None = all treated (~235)
GS = (100, 1000, None)    # evaluations seen; None = the whole search
SIGMA = "treated_raw"


def _seed(*key):
    return int(np.random.SeedSequence([BASE, *key]).generate_state(1)[0])


def attack(Tt, Tc, S, site, ws, delta2, arg, Xc, mu, sd, binary, rng):
    G, p = len(ws), Tt.shape[1]
    Wm, nbrs = np.asarray(ws), fa.log_w_neighbours(ws, p + 3)
    S_pinv = np.linalg.pinv(S, rcond=1e-10)
    mu_z = mu @ S
    sites = np.unique(site)
    n_pieces = n_correct = 0
    exposed, exact, exact_z = set(), set(), set()
    n_groups = n_groups_mixed = 0
    prior_rows, prior_true = [], []
    for k, s in enumerate(sites):
        zt, mags, true_c = [], [], []
        for i in range(len(Tt)):
            for d, ok in fa.recover_pieces(delta2[:G, k, i], Wm, nbrs, rng):
                cs = np.unique(arg[:G, k, i][ok])
                c = cs[0] if len(cs) == 1 else -1
                good = c >= 0 and np.allclose(d, (Tt[i] - Tc[c]) ** 2,
                                              atol=1e-6 * (1 + d.max()))
                n_pieces += 1
                n_correct += good
                if good:
                    exposed.add(c)
                zt.append(Tt[i]), mags.append(np.sqrt(d)), true_c.append(c if good else -1)
        if not zt:
            continue
        zt, mags, true_c = np.array(zt), np.array(mags), np.array(true_c)
        groups, zs = fa.link_pieces(zt, mags)
        linked = np.zeros(len(zt), bool)
        for g, z in zip(groups, zs):
            n_groups += 1
            linked[g] = True
            cs = set(true_c[g])
            if len(cs) != 1 or -1 in cs:
                n_groups_mixed += 1
                continue
            c = cs.pop()
            if np.allclose(z, Tc[c], atol=1e-6 * (1 + np.abs(Tc[c]).max())):
                exact_z.add(c)       # the whitened row: exact up to the null space of S
            if np.all(np.abs((z @ S_pinv - Xc[c]) / sd) < 1e-6):
                exact.add(c)
        # magnitudes only: sign per coordinate from the population mean
        for i in np.flatnonzero(~linked & (true_c >= 0)):
            c2 = np.stack([zt[i] + mags[i], zt[i] - mags[i]])
            z = c2[np.argmin(np.abs(c2 - mu_z), axis=0), np.arange(p)]
            prior_rows.append(z @ S_pinv)
            prior_true.append(true_c[i])
    out = dict(G=G, pieces=n_pieces, pieces_correct=n_correct,
               controls_exposed=len(exposed), controls_exact_z=len(exact_z),
               controls_exact=len(exact), groups=n_groups, groups_mixed=n_groups_mixed)
    if prior_rows:
        Xh, c = np.array(prior_rows), np.array(prior_true)
        err = (Xh - Xc[c]) / sd
        out["prior_std_err_median"] = float(np.median(np.sqrt((err ** 2).mean(1))))
        out["prior_std_err_baseline"] = float(np.median(np.sqrt((((mu - Xc[c]) / sd) ** 2)
                                                               .mean(1))))
        if binary.any():
            out["prior_binary_acc"] = float(np.mean((Xh[:, binary] > 0.5) == Xc[c][:, binary]))
            out["prior_binary_acc_baseline"] = float(np.mean((mu[binary] > 0.5)
                                                             == Xc[c][:, binary]))
        hits = 0
        for row, cc in zip(Xh, c):
            k = np.flatnonzero(site == site[cc])
            hits += k[np.argmin((((Xc[k] - row) / sd) ** 2).sum(1))] == cc
        out["prior_reid_share"] = hits / len(c)
    return out


def run_task(task):
    rep, nt = task
    tag = f"rep{rep:02d}_nt{nt or 'all'}"
    path = OUT / "rows" / f"{tag}.csv"
    if path.exists():
        return path
    t0 = time.time()
    df = ist.load(rep, "single_arm", target="ATT", n_treated=nt)
    cols = [c for c in df if c[0] == "X" and c[1:].isdigit()]
    X, W = df[cols].to_numpy(float), df.W.to_numpy()
    Xt, Xc, site = X[W == 1], X[W == 0], df.H.to_numpy()[W == 0]
    S, info, log = fa.recorded_search(Xt, Xc, SIGMA, seed=_seed(rep, nt or 0), reuse=None)
    ws = [w for w, _ in log]
    Tt, Tc = Xt @ S, Xc @ S
    delta2, arg = fa.o1_messages(Tt, Tc, site, ws)
    mu, sd = Xc.mean(0), Xc.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    binary = np.all((Xc == 0) | (Xc == 1), axis=0)
    common = dict(rep=rep, n_t=len(Xt), n_t_label=nt or "all", sigma=SIGMA,
                  sigma_rank=info["sigma_rank"], n_controls=len(Xc), evals_total=len(ws))
    rows = []
    for G in GS:
        G = len(ws) if G is None else G
        if G > len(ws):
            continue
        rng = np.random.default_rng(_seed(rep, nt or 0, G))
        rows.append(dict(common, **attack(Tt, Tc, S, site, ws[:G], delta2, arg, Xc, mu, sd,
                                          binary, rng)))
    for r in rows:
        r["runtime_s"] = time.time() - t0
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def summarize():
    d = pd.concat(pd.read_csv(f) for f in sorted((OUT / "rows").glob("*.csv")))
    d["G_label"] = np.where(d.G == d.evals_total, "all", d.G.astype(str))
    for c in ("pieces_correct", "controls_exposed", "controls_exact_z", "controls_exact"):
        base = "pieces" if c == "pieces_correct" else "n_controls"
        d[c + "_share"] = d[c] / d[base]
    cols = [c for c in d if c.endswith("_share") or c.startswith("prior_")] + ["groups_mixed", "sigma_rank"]
    cells = d.groupby(["n_t_label", "G_label"])[cols + ["n_t", "evals_total"]].median()
    cells["datasets"] = d.groupby(["n_t_label", "G_label"]).size()
    cells.to_csv(OUT / "cells.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cells.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        tasks = [(r, nt) for nt in NTS for r in REPS]
        with Pool(a.jobs) as pool:
            for p in pool.imap_unordered(run_task, tasks):
                print("wrote", p.name, flush=True)
    summarize()


if __name__ == "__main__":
    main()
