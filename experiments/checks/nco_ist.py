"""Negative-control calibration on IST with real negative controls (design fixed 2026-12-05, before the run).

Follow-up to nco_calibration.py (G24), whose negative controls were simulated. IST single_arm (about 240
treated, 2,760 controls, src/dgps/ist.py): the treatment and its effect on 6-month death are simulated, so
every other real IST outcome has a true effect of exactly 0, while its relation to the covariates is real.

Negative controls (12, fixed now): events and non-trial treatments during the 14-day hospital stay, recorded
for every patient, prevalence >= 1% in the population: ISC14 (recurrent ischaemic stroke), NK14 (recurrent
stroke of unknown type), NCB14 (non-cerebral bleed), DSIDE (other side effect), DAP (antiplatelet other than
trial aspirin), DOAC (oral anticoagulant), DSTER (steroids), DCAA (calcium antagonists), DGORM (glycerol or
mannitol), DSCH (non-trial subcutaneous heparin), DIVH (non-trial intravenous heparin), DHAEMD
(haemodilution). "U" / missing = no. Excluded: parts of death (ID14, DDEAD, DEAD1-8, DALIVE), the trial's
own aspirin and heparin (DASP14, DLH14, DMH14), final diagnoses, 6-month outcomes recorded only for survivors,
and events below 1% (H14, PE14, TRAN14, HTI14, DVT14, DMAJNCH).

Hidden confounding by withholding real covariates that drive the simulated treatment:
  measured   all 31 covariates (no hidden confounding)
  hide_consc consciousness (RCONSC_D, RCONSC_U = X11, X12) withheld
  hide_cs    consciousness and stroke subtype (X11-X15) withheld
Pipeline: outcome LASSO among controls (1-SE), FedLW (no search), 4 matches with replacement, ATT, on the
available covariates; the same matches for every outcome; binned_t correction refit per outcome; se_prop.
Calibration (as G24): tau_l ~ N(b, sigma^2 + se_l^2) by ML, then tau - b, SE sqrt(se^2 + sigma^2).
  rd   risk-difference scale (our estimand)
  rr   log risk ratio: treated rate (events + 0.5) / (n_t + 1) over the matched counterfactual rate
       (treated rate minus the corrected RD, floored at 0.001); delta-method SE. The calibrated
       counterfactual death rate is multiplied by exp(b) and turned back into an RD;
       SE sqrt(se^2 + (rate * sigma)^2).
200 datasets per scenario (reps 0-199). Reading: as G24; plus whether the 12 real negative controls react
to the withheld covariates as strongly as death does (b vs the uncalibrated bias).

    python -m experiments.checks.nco_ist    # -> results/checks/nco_ist.csv
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.checks.nco_calibration import empirical_null
from src.dgps import ist
from src.estimators import fedgm, fedgm_select
from src.estimators.match_se import att_standard_errors
from src.estimators.prognostic_private import control_score_private

NCOS = ["ISC14", "NK14", "NCB14", "DSIDE", "DAP", "DOAC", "DSTER", "DCAA", "DGORM", "DSCH", "DIVH",
        "DHAEMD"]
HIDE = {"measured": [], "hide_consc": ["X11", "X12"], "hide_cs": ["X11", "X12", "X13", "X14", "X15"]}
M = 4
KW = dict(select="outcome", rule="1se", prognostic=False, empty="all", sigma="pooled_diag",
          smd_den="pooled", m=M, reuse=None, lasso_weights=True, ba_models=("binned_t",),
          target="ATT")


def nco_population():
    """The 12 negative controls, rows aligned with ist.population()."""
    raw = pd.read_csv(ist.DATA_DIR / "IST_corrected.csv", encoding="latin-1", low_memory=False)
    raw = raw[raw.RATRIAL.notna() & raw.FDEAD.isin(["Y", "N"])]
    sizes = raw.COUNTRY.value_counts()
    raw = raw[raw.COUNTRY.isin(sizes[sizes >= ist.MIN_SITE].index)].reset_index(drop=True)
    out = pd.DataFrame({c: (raw[c].astype(str).isin(["Y", "1", "1.0"])).astype(float) for c in NCOS})
    assert np.allclose(raw.AGE.astype(float), ist.population().AGE)
    return out


def load(rep):
    """ist.load(rep, 'single_arm', 'ATT') plus its rows' negative controls (same subsample)."""
    df = ist.load(rep, "single_arm", target="ATT")
    pop = ist.population()
    rng = np.random.default_rng(np.random.SeedSequence([int(rep), ist._SCEN_ID["single_arm"], 1995]))
    idx = np.sort(rng.choice(len(pop), size=ist.N_SUB, replace=False))
    assert np.allclose(df.X1.to_numpy(), pop.AGE.to_numpy()[idx])
    return df, nco_population().to_numpy()[idx]


def one(job):
    warnings.filterwarnings("ignore")
    scen, rep = job
    df, N = load(rep)
    df = df.drop(columns=HIDE[scen])
    o = fedgm_select.estimate_multi(df, ["FedLW"], seed=rep, se=True, **KW)
    ref = o["FedLW-BA@binned_t"]
    _, s_fold, _ = np.random.SeedSequence(rep).generate_state(3)
    x_cols = sorted((c for c in df if c[0] == "X" and c[1:].isdigit()), key=lambda c: int(c[1:]))
    X, W, H = df[x_cols].to_numpy(float), df.W.to_numpy(), df.H.to_numpy()
    t = W == 1
    nt = int(t.sum())
    Zm = df[o["FedLW"]["selected"]].to_numpy(float)
    S, _ = fedgm.normaliser(Zm[t], Zm[~t], "pooled_diag")
    w = np.array(list(o["FedLW"]["fedgm_w"].values()))
    idx = fedgm.assign(fedgm.distances(Zm[t] @ S, Zm[~t] @ S, w), M, None)
    V = Zm @ S * np.sqrt(w)
    est = {}
    for name, y in [("Y", df.Y.to_numpy(float))] + [(c, N[:, l]) for l, c in enumerate(NCOS)]:
        for ba in (False, True):
            m = control_score_private(X, y, W, H, int(s_fold), "binned_t", level="L1")[0] if ba \
                else np.zeros(len(y))
            r = y - m
            tau = float(np.mean(r[t] - r[~t][idx].mean(1)))
            se = att_standard_errors(V[t], V[~t], idx, r[t], r[~t], y[~t])["se_prop"]
            pt = (y[t].sum() + 0.5) / (nt + 1)
            pc = max(y[t].mean() - tau, 1e-3)
            vt = pt * (1 - pt) / nt
            lrr = np.log(pt / pc)
            se_lrr = np.sqrt(vt / pt ** 2 + max(se ** 2 - vt, 0.25 * se ** 2) / pc ** 2)
            est[name, ba] = (tau, se, lrr, se_lrr, y[t].mean(), pc)
    assert abs(est["Y", True][0] - ref["tau"]) < 1e-8
    truth = df.attrs["tau_true"]
    rows = []
    for ba in (False, True):
        t0, s0, _, _, ptY, pcY = est["Y", ba]
        base = dict(scenario=scen, rep=rep, ba=ba, n_t=nt, p=len(o["FedLW"]["selected"]))
        rows.append(dict(base, scale="none", err=t0 - truth, se=s0, b=np.nan, sigma=np.nan, flag=np.nan))
        for scale in ("rd", "rr"):
            k = 0 if scale == "rd" else 2
            tl = np.array([est[c, ba][k] for c in NCOS])
            sl = np.array([est[c, ba][k + 1] for c in NCOS])
            b, sig, seb = empirical_null(tl, sl)
            if scale == "rd":
                tc, sc = t0 - b, np.sqrt(s0 ** 2 + sig ** 2)
            else:
                pc_cal = pcY * np.exp(b)
                tc, sc = ptY - pc_cal, np.sqrt(s0 ** 2 + (pc_cal * sig) ** 2)
            rows.append(dict(base, scale=scale, err=tc - truth, se=sc, b=b, sigma=sig,
                             flag=float(abs(b) > 1.96 * seb)))
        for c in NCOS:   # per negative control: its own estimate (true effect 0)
            rows.append(dict(base, scale="nco_" + c, err=est[c, ba][0], se=est[c, ba][1],
                             b=est[c, ba][2], sigma=est[c, ba][3], flag=np.nan))
    return rows


if __name__ == "__main__":
    jobs = [(s, r) for s in HIDE for r in range(200)]
    with Pool(7) as pool:
        d = pd.DataFrame([x for r in pool.imap_unordered(one, jobs, chunksize=4) for x in r])
    d.to_csv("results/checks/nco_ist.csv", index=False)
    d["cover"] = (d.err.abs() <= 1.96 * d.se).astype(float)
    d["width"] = 2 * 1.96 * d.se
    m = d[~d.scale.str.startswith("nco_")]
    g = m.groupby(["scenario", "ba", "scale"], sort=False)
    t = g.agg(bias=("err", "mean"), rmse=("err", lambda v: np.sqrt(np.mean(v ** 2))),
              coverage=("cover", "mean"), width=("width", "mean"), b=("b", "mean"),
              sigma=("sigma", "mean"), flag=("flag", "mean")).round(4)
    with pd.option_context("display.width", 200):
        print(t.to_string())
        n = d[d.scale.str.startswith("nco_") & d.ba]
        print(n.groupby(["scale", "scenario"]).err.mean().unstack().round(4).to_string())
