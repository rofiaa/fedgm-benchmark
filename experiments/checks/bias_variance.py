"""Is GenMatch's extra error bias or variance? MSE = bias^2 + variance, per method and setting,
on the same datasets as FedDSM.

    python -m experiments.checks.bias_variance   # -> results/checks/bias_variance.csv

Per (benchmark, setting, method), over the datasets every compared method ran on:
bias (mean error), its Monte Carlo SE (SD / sqrt n) and z = bias / SE; SD (ddof 0, so
MSE = bias^2 + SD^2 exactly); RMSE; bias share = bias^2 / MSE; and the excess MSE over
FedDSM split into a bias part (bias^2 - bias_FedDSM^2) and a variance part
(SD^2 - SD_FedDSM^2), the bias part as a share of the excess.

Methods: GenMatch (centralized) GM and GM-BA (bias-adjusted), Mahalanobis, FedDSM (the
setting's primary PS), Fed-GenMatch (Bret) where it ran on those datasets.
Sources: IST results/ist_cc, ist_att_cc, ist_single_arm_cc (Narval, 30 datasets per setting;
Fed-GenMatch single-arm from fedgm_ablation, the same datasets); IHDP ihdp_mc / ihdp_att_cc +
feddsm_ihdp(_att) + fedgm_ihdp_att (100); ACIC 2016 ATT gm_acic_att + feddsm_acic_att
(rep 0 of each of the 77 settings: "bias" is the mean error across settings); long tails
results/longtail (Fed-GenMatch vs FedDSM, 100 per setting). Units: IST pp, others outcome.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
KEYS = ["scenario", "rep"]


def _load(*names):
    d = pd.concat((pd.read_csv(f) for n in names for f in sorted((RES / n / "rows").glob("*/*.csv"))),
                  ignore_index=True)
    d["label"] = d.config_id + "/" + d.estimator
    d["err"] = d.tau - d.tau_true
    return d.drop_duplicates(KEYS + ["label"])


def _summarise(d, bench, setting, methods, ref, scale):
    errs = {m: d[d.label == lab].set_index(KEYS).err for m, lab in methods.items()}
    errs = {m: e for m, e in errs.items() if len(e)}
    common = sorted(set.intersection(*(set(e.index) for e in errs.values())))
    out = []
    r = errs[ref].loc[common] * scale
    rb, rv = r.mean(), r.var(ddof=0)
    for m, e in errs.items():
        e = e.loc[common] * scale
        b, v, n = e.mean(), e.var(ddof=0), len(e)
        mse = b ** 2 + v
        se_b = e.std(ddof=1) / np.sqrt(n)
        ex_b, ex_v = b ** 2 - rb ** 2, v - rv
        out.append(dict(benchmark=bench, setting=setting, method=m, n=n, bias=b, bias_se=se_b,
                        bias_z=b / se_b, sd=np.sqrt(v), rmse=np.sqrt(mse), bias_share=b ** 2 / mse,
                        excess_mse=ex_b + ex_v, excess_from_bias=ex_b, excess_from_var=ex_v))
    return out


def main():
    rows = []
    gm = {"GenMatch (centralized)": "gm_xps/GM", "GenMatch (centralized) + BA": "gm_xps/GM-BA",
          "Mahalanobis": "gm_xps/Maha"}
    for run, est in (("ist_cc", "ATE"), ("ist_att_cc", "ATT"), ("ist_single_arm_cc", "ATT")):
        d = _load(run)
        if run == "ist_single_arm_cc":
            f = _load("fedgm_ablation")
            f = f[(f.label == "fedgm_treated_raw/FedGM") & (f.scenario == "single_arm")]
            d = pd.concat([d, f], ignore_index=True)
        for sc, g in d.groupby("scenario"):
            ps = "feddsm_site" if sc == "obs_site" else "feddsm_x"
            m = {"FedDSM": f"{ps}/FedDSM", **gm}
            if run == "ist_single_arm_cc":
                m["Fed-GenMatch (Bret)"] = "fedgm_treated_raw/FedGM"
            rows += _summarise(g, "IST", f"{sc}, {est}", m, "FedDSM", 100)
    for names, est, fg in ((("ihdp_mc", "feddsm_ihdp"), "ATE", None),
                           (("ihdp_att_cc", "feddsm_ihdp_att", "fedgm_ihdp_att"), "ATT", True)):
        d = _load(*names)
        d["scenario"] = "IHDP"
        m = {"FedDSM": "feddsm_site/FedDSM", **gm}
        if fg:
            m["Fed-GenMatch (Bret)"] = "fedgm_treated_raw/FedGM"
        rows += _summarise(d, "IHDP", est, m, "FedDSM", 1)
    d = _load("gm_acic_att", "feddsm_acic_att")
    d = d[d.rep == 0]
    d["rep"] = d.scenario
    d["scenario"] = "ACIC"
    rows += _summarise(d, "ACIC 2016", "ATT, 77 settings", {"FedDSM": "feddsm_x/FedDSM", **gm},
                       "FedDSM", 1)
    d = _load("longtail")
    for sc, g in d.groupby("scenario"):
        rows += _summarise(g, "Long tails", sc, {"FedDSM": "feddsm_x/FedDSM",
                                                 "Fed-GenMatch (Bret)": "fedgm_raw/FedGM"},
                           "FedDSM", 1)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "checks" / "bias_variance.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
