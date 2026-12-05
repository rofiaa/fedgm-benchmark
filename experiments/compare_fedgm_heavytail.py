"""docs/fedgm_heavytail.md: the proposed heavy-tail pipeline vs ours, and SE coverage.

    python -m experiments.compare_fedgm_heavytail   # -> results/fedgm_heavytail_summary/*.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

KEY = ["scenario", "rep"]
BT, HU = "-BA@binned_t", "-BA@huber_ridge"
ARMS = {"proposal, normal scores": ("ht_ns", "FedGM" + HU),
        "proposal, IQR scaling": ("ht_iqr", "FedGM" + HU),
        "normal scores + our correction": ("ht_ns", "FedGM" + BT),
        "IQR scaling + our correction": ("ht_iqr", "FedGM" + BT),
        "ours, short search": ("ht_cur", "FedGM" + BT),
        "ours, equal weights": ("ht_cur", "FedMaha" + BT),
        "current full search": ("ht_full", "FedGM" + BT),
        "outcome model alone": ("ht_reg", "Reg"),
        "FedDSM": ("ht_dsm", "FedDSM"),
        "pooled weighting (IPW)": ("ht_ps", "ATT-IPW-Hajek_pooled"),
        "pooled AIPW": ("ht_ps", "ATT-AIPW")}
REF = ("ht_cur", "FedLW" + BT)          # ours, no search
DATA = ("acicht", "longtail", "acic", "ist", "ihdp")


def _z(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 and v.std() > 0 else np.nan


def rows_of(d, arm):
    return d[(d.config_id == arm[0]) & (d.estimator == arm[1])].set_index(KEY)


def accuracy(data):
    d = load(f"fedgm_heavytail_{data}")
    d = d[d.tau.notna()]
    if data in ("acic", "ist", "ihdp"):            # the full search, from the same machine
        o = load(f"fedgm_objswap_{data}")
        o = o[(o.config_id == "ob_max") & (o.estimator == "FedGM" + BT)].assign(config_id="ht_full")
        d = pd.concat([d, o])
    ref, out = rows_of(d, REF), []
    for name, arm in {"ours, no search": REF, **ARMS}.items():
        a = rows_of(d, arm)
        if not len(a):
            continue
        m = a[["sq"]].join(ref[["sq"]], rsuffix="_r", how="inner")
        for sc, g in ([("all settings", m)] if data == "acic" else list(m.groupby(level=0))):
            r = dict(data=data, scenario=sc, arm=name, n=len(g))
            if data == "acic":
                s = g.groupby(level=0).mean().pipe(np.sqrt)
                lr = np.log(s.sq / s.sq_r)
                r.update(rmse=s.sq.mean(), ratio=np.exp(lr.mean()), z=_z(lr))
            else:
                r.update(rmse=np.sqrt(g.sq.mean()), ratio=np.sqrt(g.sq.mean() / g.sq_r.mean()),
                         z=_z(g.sq - g.sq_r))
            out.append(r)
    return pd.DataFrame(out)


def coverage(data):
    d, out = load(f"fedgm_heavytail_{data}"), []
    if "se_pop" not in d:
        return pd.DataFrame()
    for name, arm in {"ours, no search": REF, **ARMS}.items():
        a = rows_of(d, arm)
        if not len(a) or a.se_pop.isna().all():
            continue
        for sc, g in ([("all settings", a)] if data == "acic" else list(a.groupby(level=0))):
            e = (g.tau - g.tau_true).abs()
            out.append(dict(data=data, scenario=sc, arm=name, n=len(g),
                            **{k: (e <= 1.96 * g[f"se_{k}"]).mean() for k in ("prop", "pop", "cond")}))
    return pd.DataFrame(out)


def verdict(t):
    ht = t[(t.data == "acicht") & t.arm.str.startswith("proposal")]
    score = ht[ht.scenario != "normal"].groupby("arm").ratio.mean()
    arm = score.idxmin()
    g = t[t.arm == arm]
    heavy = g[(g.data == "acicht") & (g.scenario != "normal")]
    other = g.drop(heavy.index)
    ok = (heavy.z < -2).sum() >= 2 and not (other.z > 2).any()
    return arm, ok, int((heavy.z < -2).sum()), other[other.z > 2][["data", "scenario", "z"]]


if __name__ == "__main__":
    os.makedirs("results/fedgm_heavytail_summary", exist_ok=True)
    have = [x for x in DATA if os.path.isdir(f"results/fedgm_heavytail_{x}/rows")]
    t = pd.concat([accuracy(x) for x in have], ignore_index=True)
    c = pd.concat([coverage(x) for x in have], ignore_index=True)
    t.to_csv("results/fedgm_heavytail_summary/accuracy.csv", index=False)
    c.to_csv("results/fedgm_heavytail_summary/coverage.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        for x in have:
            g = t[t.data == x]
            print(f"\n== {x} (n = {g.n.min()}-{g.n.max()}) RMSE, then z vs ours without search (< 0 better)")
            print(g.pivot(index="arm", columns="scenario", values="rmse").round(4).to_string())
            print(g.pivot(index="arm", columns="scenario", values="z").round(1).to_string())
        print("\n== coverage of 95% intervals")
        print(c.round(2).to_string(index=False))
        if "acicht" in have:
            print("\nverdict (primary arm, replaces ours?, heavy levels won, benchmarks lost):")
            print(*verdict(t), sep="\n")
