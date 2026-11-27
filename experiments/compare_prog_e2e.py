"""Phase-2 summary for docs/prognostic_privacy.md: the reading rule's tests P1-P4.

Per family: results/prog_e2e_<family> (fast arms) and, if present,
results/prog_e2e_<family>_search, paired by (scenario, rep).
- ACIC: per-setting RMSE averaged over settings; z of the paired log RMSE ratio over
  settings (primary), of the per-setting RMSE difference, and of the relative MSE
  (squared error / FedDSM-quad's MSE in that setting), paired over datasets.
- IST, IHDP: RMSE per scenario and the paired squared-error z (G1/G5).
z < 0 = the first label is better.

    python experiments/compare_prog_e2e.py   # -> results/prog_e2e_<family>/tests.csv
"""

import os

import numpy as np
import pandas as pd

from experiments.compare_fedgm_select import load

DSM = {k: f"dsm_{k}/FedDSM" for k in ("quad", "qr", "bt", "bx")}
SCORE = {"quad": "quad", "qr": "quad_ridge", "bt": "binned_t"}


def _fgm(cfg, base, k):
    return f"{cfg}/{base}-BA@{SCORE[k]}"


def tests():
    t = []
    for k in ("bt", "qr"):                                        # P1
        t.append(("P1 FedDSM", DSM[k], DSM["quad"]))
        t.append(("P1 FGM w=1", _fgm("fgm_sel", "FedMaha", k), _fgm("fgm_sel", "FedMaha", "quad")))
        t.append(("P1 FGM search", _fgm("fgms_sel", "FedGM", k), _fgm("fgms_sel", "FedGM", "quad")))
    for k in ("bt", "quad"):                                      # P2
        t.append(("P2 w=1 vs FedDSM", _fgm("fgm_sel", "FedMaha", k), DSM[k]))
        t.append(("P2 search vs FedDSM", _fgm("fgms_sel", "FedGM", k), DSM[k]))
    t.append(("P2 w=1 vs FedDSM-bx", _fgm("fgm_sel", "FedMaha", "bt"), DSM["bx"]))
    t.append(("P2 search vs FedDSM-bx", _fgm("fgms_sel", "FedGM", "bt"), DSM["bx"]))
    t.append(("P3 safety cost", DSM["bt"], DSM["bx"]))
    for k in ("quad", "qr", "bt"):                                # P4
        t.append(("P4 selection", _fgm("fgm_sel", "FedMaha", k), _fgm("fgm_all", "FedMaha", k)))
    t.append(("search vs w=1", _fgm("fgms_sel", "FedGM", "bt"), _fgm("fgm_sel", "FedMaha", "bt")))
    return t


def _z(v):
    v = np.asarray(v, float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def family(fam):
    parts = [load(f) for f in (f"prog_e2e_{fam}", f"prog_e2e_{fam}_search")
             if os.path.isdir(os.path.join("results", f))]
    d = pd.concat(parts, ignore_index=True)        # dsm_bt is in both: keep the fast run's
    d = d.drop_duplicates(["label", "scenario", "rep"], keep="first")
    d = d[d.tau.notna()]
    sq = d.set_index(["label", "scenario", "rep"]).sq
    rows = []
    for name, a, b in tests():
        if a not in sq.index.get_level_values(0) or b not in sq.index.get_level_values(0):
            continue
        m = pd.concat([sq.loc[a].rename("a"), sq.loc[b].rename("b")], axis=1, join="inner")
        if fam == "acic":
            ref = sq.loc[DSM["quad"]].groupby(level=0).mean()
            per = m.groupby(level=0).mean() ** 0.5
            rel = (m.a - m.b) / ref.reindex(m.index.get_level_values(0)).to_numpy()
            rows.append(dict(test=name, a=a, b=b, n=len(m), rmse_a=per.a.mean(), rmse_b=per.b.mean(),
                             z_logratio=_z(np.log(per.a / per.b)), z_setting=_z(per.a - per.b),
                             z_relmse=_z(rel), better_in=int((per.a < per.b).sum()),
                             settings=len(per)))
        else:
            for sc, g in m.groupby(level=0):
                rows.append(dict(test=name, a=a, b=b, scenario=sc, n=len(g),
                                 rmse_a=np.sqrt(g.a.mean()), rmse_b=np.sqrt(g.b.mean()),
                                 z=_z(g.a - g.b)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join("results", f"prog_e2e_{fam}", "tests.csv"), index=False)
    return out


if __name__ == "__main__":
    for fam in ("ist", "ihdp", "acic"):
        if not os.path.isdir(os.path.join("results", f"prog_e2e_{fam}")):
            continue
        r = family(fam)
        if fam == "ist":
            r[["rmse_a", "rmse_b"]] *= 100                         # percentage points
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(f"\n== {fam} ==")
            print(r.drop(columns=["a", "b"]).assign(a=r.a.str.replace("/", " "),
                                                    b=r.b.str.replace("/", " "))
                  .round(3).to_string(index=False))
