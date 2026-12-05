"""docs/fedgm_stopping.md: choose a stopping rule on half of the data, confirm on the other.

    python -m experiments.compare_fedgm_stopping   # -> results/fedgm_stopping_<fam>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

KEY = ["scenario", "rep"]
BA = "-BA@binned_t"
CONFIRM_FROM = {"acic": 60, "ist": 500, "ihdp": 10**9}     # reps from here on confirm


def _z(v):
    v = np.asarray(v, float)
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    return v.mean() / (sd / np.sqrt(len(v))) if sd > 0 else 0.0


def tests(fam, ref=("sr_cold", "FedGM")):
    d = load(f"fedgm_stopping_{fam}")
    if not len(d):
        return pd.DataFrame()
    d = d[d.estimator.str.endswith(BA)]
    r = d[(d.config_id == ref[0]) & (d.estimator == ref[1] + BA)].set_index(KEY)[["sq"]]
    rows = []
    for (cid, est), a in d.groupby(["config_id", "estimator"]):
        m = a.set_index(KEY)[["sq", "generations"]].join(r, rsuffix="_r", how="inner").reset_index()
        m["half"] = np.where(m.rep >= CONFIRM_FROM[fam], "confirm", "choose")
        for (half, sc), g in m.groupby(["half", "scenario" if fam != "acic" else np.full(len(m), "all")]):
            out = dict(family=fam, half=half, scenario=sc, config=cid, arm=est.removesuffix(BA),
                       n=len(g), rounds=g.generations.median() + 1,
                       at_ceiling=(g.generations >= 100).mean())
            if fam == "acic":
                s = g.groupby("scenario")[["sq", "sq_r"]].mean().pipe(np.sqrt)
                lr = np.log(s.sq / s.sq_r)
                out.update(rmse=s.sq.mean(), ratio=np.exp(lr.mean()), z=_z(lr))
            else:
                out.update(rmse=np.sqrt(g.sq.mean()), ratio=np.nan, z=_z(g.sq - g.sq_r))
            rows.append(out)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"fedgm_stopping_{fam}", "tests.csv"), index=False)
    return out


def keeps(t, half):
    """(config, arm) -> does it keep the search's accuracy on this half (the fixed rule)?"""
    g = t[t.half == half]
    ok = (g.z <= 2) & (g.ratio.isna() | (g.ratio <= 1.01))
    return ok.groupby([g.config, g.arm]).all()


if __name__ == "__main__":
    t = pd.concat([tests(f) for f in ("acic", "ist", "ihdp")], ignore_index=True)
    ac = t[(t.family == "acic") & t.arm.str.startswith("Stop")]
    pick = ac[ac.half == "choose"].set_index(["config", "arm"])
    pick = pick[keeps(t, "choose").reindex(pick.index).fillna(False).astype(bool)]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(ac[ac.half == "choose"].sort_values("rounds").round(3).to_string(index=False))
        if len(pick):
            best = pick.sort_values(["rounds", "rmse"]).index[0]
            done = set(t[t.half == "confirm"].family) >= {"acic", "ist"}
            n_conf = t[(t.half == "confirm") & (t.family == "acic")].n.max()
            print("\nchosen:", best, "| confirmed:",
                  bool(keeps(t, "confirm").get(best, False)) if done and n_conf == 770
                  else f"PENDING (ACIC confirming datasets: {n_conf} of 770)")
            print(t[(t.config == best[0]) & (t.arm == best[1])].round(4).to_string(index=False))
        else:
            print("\nno rule keeps the accuracy on the choosing data")
