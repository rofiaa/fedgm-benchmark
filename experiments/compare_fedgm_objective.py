"""Tests of docs/fedgm_objective.md (Q1-Q3 and the trigger for a variance penalty).

Part I  results/fedgm_objective (IST reps 0-99, Bret's design): A = fedgm_treated_raw,
        B = fgs_den_all, references FedMaha (w = 1, B's config) and FedDSM (feddsm_x).
        First checks that every estimate equals the stored one (results/fedgm_ablation,
        results/fedgm_select_fix): the rerun must only add the diag_* extras.
Part II results/prog_e2e_{ist,acic}_search: A' = fgms_sel_dm, B' = fgms_sel (estimand
        FedGM-BA@binned_t; the diagnostics are those of the FedGM match), references
        FedMaha (w = 1, in fgms_sel) and FedDSM-bt (dsm_bt).
IST: paired over datasets per scenario. ACIC: mean per setting, paired over the 77
settings; accuracy as the log RMSE ratio over settings. z < 0 = the first arm is lower.

    python experiments/compare_fedgm_objective.py   # -> results/fedgm_objective/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

DIAG = ["diag_vr_logmean", "diag_vr_out", "log_vr_worst", "diag_ks_max", "diag_ks_mean"]
P1 = dict(A="fedgm_treated_raw/FedGM", B="fgs_den_all/FedGM", W1="fgs_den_all/FedMaha",
          DSM="feddsm_x/FedDSM")
P2 = dict(A="fgms_sel_dm/FedGM-BA@binned_t", B="fgms_sel/FedGM-BA@binned_t",
          W1="fgms_sel/FedMaha-BA@binned_t", DSM="dsm_bt/FedDSM")
PAIRS = [("Q1 A vs B", "A", "B"), ("Q2 B vs w=1", "B", "W1"), ("Q2 B vs FedDSM", "B", "DSM")]


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def reproduction():
    """Max |tau difference| between Part I and the stored runs (must be 0)."""
    new = load("fedgm_objective")
    old = pd.concat([load("fedgm_ablation"), load("fedgm_select_fix")], ignore_index=True)
    m = new.merge(old, on=["scenario", "rep", "config_id", "estimator"], suffixes=("", "_old"))
    return float((m.tau - m.tau_old).abs().max()), len(m), len(new)


def _frame(d, arms):
    d = d.assign(log_vr_worst=np.log(d.diag_vr_worst))
    return {k: d[d.label == v].set_index(["scenario", "rep"]) for k, v in arms.items()}


def tests(d, arms, acic):
    f = _frame(d, arms)
    rows = []
    for name, a, b in PAIRS + [("Q3 accuracy A vs B", "A", "B")]:
        if a not in f or b not in f or f[a].empty or f[b].empty:
            continue
        m = f[a].join(f[b], how="inner", lsuffix="_a", rsuffix="_b")
        cols = ["sq"] if name.startswith("Q3") else DIAG
        groups = [("all", m)] if acic else list(m.groupby(level=0))
        for sc, g in groups:
            for c in cols:
                if acic:
                    per = g.groupby(level=0)[[f"{c}_a", f"{c}_b"]].mean()
                    if c == "sq":
                        r = np.sqrt(per)
                        z, ma, mb = _z(np.log(r[f"{c}_a"] / r[f"{c}_b"])), *r.mean()
                    else:
                        z, ma, mb = _z(per[f"{c}_a"] - per[f"{c}_b"]), *per.mean()
                else:
                    z = _z(g[f"{c}_a"] - g[f"{c}_b"])
                    ma, mb = (np.sqrt(g[f"{c}_a"].mean()), np.sqrt(g[f"{c}_b"].mean())) \
                        if c == "sq" else (g[f"{c}_a"].mean(), g[f"{c}_b"].mean())
                rows.append(dict(test=name, scenario=sc, metric="rmse" if c == "sq" else c,
                                 a=arms[a], b=arms[b], n=len(g), mean_a=ma, mean_b=mb, z=z))
    return pd.DataFrame(rows)


def trigger(t):
    """docs/fedgm_objective.md: C only if, on ACIC, B' is worse than both references on
    diag_vr_out with z > +2 and a mean difference >= 0.05."""
    r = t[(t.family == "acic") & (t.metric == "diag_vr_out") & t.test.str.startswith("Q2")]
    if len(r) < 2:
        return None
    return bool(((r.z > 2) & (r.mean_a - r.mean_b >= 0.05)).all())


P3 = dict(T="fgms_td/FedGM-BA@binned_t", B="fgms_sel/FedGM-BA@binned_t")


def part3(fam):
    """Part III: T' (treated SD) vs B' (pooled SD), paired with the phase-2 search run;
    accuracy, diagnostics and log search rounds."""
    parts = [load(f) for f in (f"fedgm_treated_sd_{fam}", f"prog_e2e_{fam}_search")
             if os.path.isdir(os.path.join("results", f))]
    if len(parts) < 2:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = d[d.tau.notna() & d.label.isin(P3.values())].assign(log_evals=lambda x: np.log(x.n_evals))
    f = _frame(d, P3)
    m = f["T"].join(f["B"], how="inner", lsuffix="_a", rsuffix="_b")
    rows = []
    groups = [("all", m)] if fam == "acic" else list(m.groupby(level=0))
    for sc, g in groups:
        for c in ["sq"] + DIAG + ["log_evals"]:
            if f"{c}_a" not in g or g[f"{c}_a"].isna().all():
                continue
            if fam == "acic":
                per = g.groupby(level=0)[[f"{c}_a", f"{c}_b"]].mean()
                if c == "sq":
                    per = np.sqrt(per)
                    z = _z(np.log(per[f"{c}_a"] / per[f"{c}_b"]))
                else:
                    z = _z(per[f"{c}_a"] - per[f"{c}_b"])
                ma, mb = per.mean()
            else:
                z = _z(g[f"{c}_a"] - g[f"{c}_b"])
                ma, mb = ((np.sqrt(g[f"{c}_a"].mean()), np.sqrt(g[f"{c}_b"].mean()))
                          if c == "sq" else (g[f"{c}_a"].mean(), g[f"{c}_b"].mean()))
            rows.append(dict(test="Part III T vs B", family=fam, scenario=sc,
                             metric="rmse" if c == "sq" else c, n=len(g),
                             mean_a=ma, mean_b=mb, z=z, a=P3["T"], b=P3["B"]))
    return pd.DataFrame(rows)


def main():
    out = []
    if os.path.isdir("results/fedgm_objective"):
        diff, n, n_new = reproduction()
        print(f"Part I reproduction: max |tau - stored| = {diff:.2e} over {n} of {n_new} rows")
        out.append(tests(load("fedgm_objective"), P1, False).assign(family="ist_partI"))
    for fam in ("ist", "acic"):
        f = f"prog_e2e_{fam}_search"
        if os.path.isdir(os.path.join("results", f)):
            d = load(f)
            out.append(tests(d[d.tau.notna()], P2, fam == "acic").assign(family=fam))
    out += [part3(fam) for fam in ("acic", "ist", "ihdp")]
    t = pd.concat(out, ignore_index=True)
    os.makedirs("results/fedgm_objective", exist_ok=True)
    t.to_csv("results/fedgm_objective/tests.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(t.drop(columns=["a", "b"]).round(3).to_string(index=False))
    print("trigger for a variance penalty (ACIC):", trigger(t))


if __name__ == "__main__":
    main()
