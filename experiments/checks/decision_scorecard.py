"""One accuracy scorecard for the method decision: each method's RMSE relative to FedDSM
on the same datasets, per dataset family, from the committed results.

    python experiments/checks/decision_scorecard.py
        -> results/checks/decision_scorecard_cells.csv (one row per method x cell)
           results/checks/decision_scorecard.csv (median ratio and wins per family)

Ratio = RMSE(method) / RMSE(FedDSM) on the same datasets (< 1: method more accurate).
Sources: results/comparison/comparison_long.csv (Khellaf et al.'s DGPs A and B, one family each; IHDP, ACIC 2016: mean per-
setting RMSE over 77 x 20); results/ist, ist_att, ist_single_arm (100 datasets per IST
setting); results/checks/genmatch_compare.csv (R GenMatch: 30 IST datasets, ACIC ATT rep 0,
with FedDSM on the same datasets); results/fedgm_ablation/paired.csv (Fed-GenMatch, single-
arm, 235 and 50 treated); results/longtail/paired.csv. FedDSM uses each dataset's primary
propensity score. R GenMatch: the better of plain and bias-adjusted per cell (lenient to
GenMatch); its Khellaf-DGP pilot (2 datasets per scenario) is excluded. Accuracy only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "checks"

METHODS = ["FedDSM", "Fed-AIPW, FedAvg (Khellaf)", "Fed-AIPW, NN (Khellaf)†", "Meta-SW AIPW",
           "Pooled PS IPW", "Pooled PS AIPW", "R GenMatch", "Fed-GenMatch (Bret)",
           "Forest DSM (central)", "Forest AIPW (central)"]

COMP_KEYS = {"fed_AIPW:fedavg": "Fed-AIPW, FedAvg (Khellaf)", "fed_AIPW:nn": "Fed-AIPW, NN (Khellaf)†",
             "meta_AIPW": "Meta-SW AIPW", "pooled_IPW-Hajek": "Pooled PS IPW",
             "pooled_AIPW": "Pooled PS AIPW", "flex_DSM-RF": "Forest DSM (central)",
             "flex_AIPW-RF-rfps": "Forest AIPW (central)"}
PRIMARY = {"Authors' DGPs": "x", "IHDP": "site", "ACIC 2016": "x"}
FAMILY = {"IHDP": "IHDP", "ACIC 2016": "ACIC 2016"}  # Khellaf et al.'s DGPs: one family per DGP


def _family(ds, sc):
    return f"Khellaf DGP {sc[0]}" if ds == "Authors' DGPs" else FAMILY[ds]


def _comparison():
    c = pd.read_csv(RES / "comparison" / "comparison_long.csv")
    c = c[c.dataset.isin(PRIMARY) & (c.note.isna() | (c.note == "mean over 77 settings"))]
    rows = []
    for (ds, est, sc), g in c.groupby(["dataset", "estimand", "scenario"]):
        ref = g[g.key == f"feddsm:{PRIMARY[ds]}"].rmse
        if ref.empty or not np.isfinite(ref.iloc[0]):
            continue
        r0 = float(ref.iloc[0])
        out = {"FedDSM": r0}
        for key, name in COMP_KEYS.items():
            v = g[g.key == key].rmse
            if not v.empty and np.isfinite(v.iloc[0]):
                out[name] = float(v.iloc[0])
        gm = g[g.key.isin(["gm", "gm-ba"])].rmse.dropna()
        if len(gm):
            out["R GenMatch"] = float(gm.min())
        rows += [dict(family=_family(ds, sc), cell=f"{ds} {est} {sc}", method=m, rmse=v,
                      ratio=v / r0) for m, v in out.items()]
    return rows


def _ist():
    labels = {"fed_fedavg/{p}AIPW": "Fed-AIPW, FedAvg (Khellaf)", "fed_nn/{p}AIPW": "Fed-AIPW, NN (Khellaf)†",
              "meta_logistic/{p}AIPW": "Meta-SW AIPW",
              "pooled_logistic/{p}IPW-Hajek_pooled": "Pooled PS IPW",
              "pooled_logistic/{p}AIPW": "Pooled PS AIPW", "flex_ref/DSM-RF": "Forest DSM (central)",
              "flex_ref/AIPW-RF-rfps": "Forest AIPW (central)"}
    rows = []
    for run, est in [("ist", "ATE"), ("ist_att", "ATT"), ("ist_single_arm", "ATT")]:
        d = pd.concat(pd.read_csv(f) for f in sorted((RES / run / "rows").glob("*/*.csv")))
        d["label"] = d.config_id + "/" + d.estimator
        d["err2"] = (d.tau - d.tau_true) ** 2
        p = "" if est == "ATE" else "ATT-"
        for sc, g in d.groupby("scenario"):
            rm = g.groupby("label").err2.mean() ** 0.5
            ref_lab = "feddsm_site/FedDSM" if sc == "obs_site" else "feddsm_x/FedDSM"
            r0 = rm[ref_lab]
            fam = "IST single-arm" if sc == "single_arm" else "IST, both arms at sites"
            out = {"FedDSM": r0}
            for lab, name in labels.items():
                lab = lab.format(p=p)
                if lab in rm:
                    out[name] = rm[lab]
            rows += [dict(family=fam, cell=f"IST {est} {sc}", method=m, rmse=v, ratio=v / r0)
                     for m, v in out.items()]
    return rows


def _genmatch():
    g = pd.read_csv(RES / "checks" / "genmatch_compare.csv")
    rows = []
    for (ds, est, sc), h in g.groupby(["dataset", "estimand", "scenario"]):
        if ds == "IHDP":  # IHDP's GenMatch rows come from comparison_long (same 100 replications)
            continue
        ref = "feddsm_site/FedDSM" if sc == "obs_site" else "feddsm_x/FedDSM"
        r0 = float(h[h.label == ref].rmse.iloc[0])
        gm = float(h[h.label.isin(["gm_xps/GM", "gm_xps/GM-BA"])].rmse.min())
        fam = ("ACIC 2016" if ds == "ACIC 2016" else
               "IST single-arm" if sc == "single_arm" else "IST, both arms at sites")
        rows.append(dict(family=fam, cell=f"{ds} {est} {sc} (GenMatch subset)",
                         method="R GenMatch", rmse=gm, ratio=gm / r0))
    return rows


def _fedgm():
    a = pd.read_csv(RES / "fedgm_ablation" / "paired.csv")
    rows = []
    for sc in ["single_arm", "single_arm_nt50"]:
        h = a[a.scenario == sc].set_index("label").rmse_pp
        r0 = h["feddsm_x/FedDSM"]
        rows.append(dict(family="IST single-arm", cell=f"IST ATT {sc} (ablation)",
                         method="Fed-GenMatch (Bret)", rmse=h["fedgm_treated_raw/FedGM"],
                         ratio=h["fedgm_treated_raw/FedGM"] / r0))
    return rows


def _longtail():
    t = pd.read_csv(RES / "longtail" / "paired.csv")
    names = {"fedgm_raw/FedGM": "Fed-GenMatch (Bret)", "feddsm_x/FedDSM": "FedDSM",
             "pooled_logistic/ATT-IPW-Hajek_pooled": "Pooled PS IPW",
             "pooled_logistic/ATT-AIPW": "Pooled PS AIPW", "flex_ref/DSM-RF": "Forest DSM (central)",
             "flex_ref/AIPW-RF-rfps": "Forest AIPW (central)"}
    rows = []
    for sc, h in t.groupby("scenario"):
        h = h.set_index("label").rmse
        r0 = h["feddsm_x/FedDSM"]
        rows += [dict(family="Long-tailed", cell=f"longtail {sc}", method=n, rmse=h[k],
                      ratio=h[k] / r0) for k, n in names.items() if k in h]
    return rows


def main():
    cells = pd.DataFrame(_comparison() + _ist() + _genmatch() + _fedgm() + _longtail())
    cells.to_csv(OUT / "decision_scorecard_cells.csv", index=False)
    s = (cells.groupby(["method", "family"])
         .agg(median_ratio=("ratio", "median"), cells=("ratio", "size"),
              beats_feddsm=("ratio", lambda r: int((r < 0.99).sum())))
         .reset_index())
    s.to_csv(OUT / "decision_scorecard.csv", index=False)
    wide = s.pivot(index="method", columns="family", values="median_ratio").reindex(METHODS)
    fams = ["Khellaf DGP A", "Khellaf DGP B", "IHDP", "ACIC 2016", "IST, both arms at sites",
            "IST single-arm", "Long-tailed"]
    with pd.option_context("display.width", 250):
        print(wide[fams].round(2).to_string())
        print(s.pivot(index="method", columns="family", values="cells").reindex(METHODS)[fams])
        print(s.pivot(index="method", columns="family", values="beats_feddsm").reindex(METHODS)[fams])


if __name__ == "__main__":
    main()
