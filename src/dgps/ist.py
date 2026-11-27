"""International Stroke Trial (IST) as a semi-synthetic multi-site benchmark.

Real patients, covariates, countries and 6-month death (as Y(0)); treatment and Y(1)
simulated with a known effect, so the truth is exact. Design and parameters (fixed
before any run): docs/ist_design.md. Data: setup/download_ist.sh -> data/ist/.

Columns: X1..X31 (COVARIATES), H (country site 0..8, largest first; in "single_arm" the
treated form site 9), W, Y. df.attrs: ate_true, att_true, tau_true (the one named by
`target`), scenario, design.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ist"
N_SUB = 3000
MIN_SITE = 500

COVARIATES = (["AGE", "RSBP", "RDELAY", "SEX_F", "RSLEEP", "RATRIAL", "RCT", "RVISINF",
               "RHEP24", "RASP3", "RCONSC_D", "RCONSC_U", "STYPE_LACS", "STYPE_POCS",
               "STYPE_TACS"]
              + [f"RDEF{i}_{s}" for i in range(1, 9) for s in ("Y", "C")])

# (gamma, site shift range, treated share, design)
SCENARIOS = {
    "obs_good": (0.6, 0.0, 0.40, "observational"),
    "obs_poor": (1.8, 0.0, 0.40, "observational"),
    "obs_site": (1.2, 1.5, 0.40, "observational"),
    "single_arm": (1.2, 0.0, 0.08, "single_arm"),
}
_SCEN_ID = {name: i for i, name in enumerate(SCENARIOS)}

# treatment index s_raw(x) on standardized covariates (age^2 handled separately)
_PS_COEF = {"AGE": -0.5, "RCONSC_D": -0.4, "RCONSC_U": -0.4, "STYPE_TACS": -0.4,
            "RSBP": 0.3, "RDELAY": -0.3, "RVISINF": 0.3, "RATRIAL": -0.3, "RASP3": 0.2}
_PS_AGE2 = 0.3


def _yn(s):
    return s.map({"Y": 1.0, "N": 0.0})


@lru_cache(maxsize=2)
def population(data_dir=DATA_DIR):
    """The analysis population: covariates (named COVARIATES), country, H, Y0."""
    raw = pd.read_csv(Path(data_dir) / "IST_corrected.csv", encoding="latin-1",
                      low_memory=False)
    raw = raw[raw.RATRIAL.notna() & raw.FDEAD.isin(["Y", "N"])]  # pilot; unknown status
    sizes = raw.COUNTRY.value_counts()
    keep = sorted(sizes[sizes >= MIN_SITE].index, key=lambda c: (-sizes[c], c))
    raw = raw[raw.COUNTRY.isin(keep)].reset_index(drop=True)

    x = pd.DataFrame({"AGE": raw.AGE.astype(float), "RSBP": raw.RSBP.astype(float),
                      "RDELAY": raw.RDELAY.astype(float),
                      "SEX_F": (raw.SEX == "F").astype(float)})
    for c in ("RSLEEP", "RATRIAL", "RCT", "RVISINF", "RHEP24", "RASP3"):
        x[c] = _yn(raw[c])
    for lev in ("D", "U"):
        x[f"RCONSC_{lev}"] = (raw.RCONSC == lev).astype(float)
    for lev in ("LACS", "POCS", "TACS"):  # PACS and the 47 OTH = base
        x[f"STYPE_{lev}"] = (raw.STYPE == lev).astype(float)
    for i in range(1, 9):
        for lev in ("Y", "C"):
            x[f"RDEF{i}_{lev}"] = (raw[f"RDEF{i}"] == lev).astype(float)
    x = x[COVARIATES]
    if x.isna().any().any():
        raise ValueError("unexpected missing covariates in the IST population")
    x["country"] = raw.COUNTRY.to_numpy()
    x["H"] = raw.COUNTRY.map({c: k for k, c in enumerate(keep)}).to_numpy()
    x["Y0"] = (raw.FDEAD == "Y").astype(int).to_numpy()
    x["TD"] = raw.TD.astype(float).to_numpy()  # days to death or censoring (with_time)
    x["W_asp"] = (raw.RXASP == "Y").astype(int).to_numpy()  # real randomised arm (load_rct only)
    return x


@lru_cache(maxsize=2)
def _model(data_dir=DATA_DIR):
    """Fixed population constants: standardization, PS index, intercepts, site shifts."""
    pop = population(data_dir)
    X = pop[COVARIATES]
    mean, sd = X.mean(), X.std()
    z = (X - mean) / sd
    s_raw = sum(b * z[c] for c, b in _PS_COEF.items()) + _PS_AGE2 * (z["AGE"] ** 2 - 1)
    s_sd = float(s_raw.std())
    s = (s_raw / s_sd).to_numpy()
    # site shifts: from +range (lowest crude mortality) to -range (highest)
    K = int(pop.H.max()) + 1
    rank = pop.groupby("H").Y0.mean().rank(method="first").astype(int).to_numpy() - 1
    shift_unit = np.linspace(1.0, -1.0, K)[rank]
    consts = {}
    for name, (gamma, srange, share, _) in SCENARIOS.items():
        d = srange * shift_unit[pop.H.to_numpy()]
        consts[name] = _solve_intercept(gamma * s + d, share)
    return dict(mean=mean, sd=sd, s_sd=s_sd, shift_unit=shift_unit, intercept=consts)


def _solve_intercept(lin, share):
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(mid + lin)))) < share:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def propensity(X, H, scenario, data_dir=DATA_DIR):
    """True e(x, h) for covariates X (DataFrame with COVARIATES) and country sites H."""
    gamma, srange, _, _ = SCENARIOS[scenario]
    m = _model(data_dir)
    z = (X[COVARIATES] - m["mean"]) / m["sd"]
    s_raw = sum(b * z[c] for c, b in _PS_COEF.items()) + _PS_AGE2 * (z["AGE"] ** 2 - 1)
    lin = m["intercept"][scenario] + gamma * s_raw.to_numpy() / m["s_sd"] \
        + srange * m["shift_unit"][np.asarray(H, int)]
    return 1 / (1 + np.exp(-lin))


def effect_probs(X, data_dir=DATA_DIR):
    """(q, r): P(death prevented | Y0 = 1, x), P(death caused | Y0 = 0, x)."""
    m = _model(data_dir)
    z_age = ((X["AGE"] - m["mean"]["AGE"]) / m["sd"]["AGE"]).to_numpy()
    z_sbp = ((X["RSBP"] - m["mean"]["RSBP"]) / m["sd"]["RSBP"]).to_numpy()
    q = 1 / (1 + np.exp(-(-1.6 + 0.4 * z_age + 0.5 * X["STYPE_TACS"].to_numpy())))
    r = 1 / (1 + np.exp(-(-4.0 + 0.5 * z_sbp + 0.4 * z_age)))
    return q, r


def load(rep, scenario, target="ATE", n=N_SUB, data_dir=DATA_DIR, n_treated=None,
         with_time=False, with_truth=False):
    """Replication `rep` of `scenario` (SCENARIOS) as X1..X31, H, W, Y.

    with_time: add T0, the days to death or censoring (IST's TD) behind the real outcome
    Y(0) = FDEAD, for the controls only (NaN for the treated, whose Y(0) is not
    observed). Y(0) = 1 means death by the 6-month follow-up, so (T0, Y) is a survival
    outcome for the controls (for a Cox prognostic score). The rest of the frame is
    unchanged (no extra random draws).

    with_truth: attach the real untreated outcome Y(0) of every row (treated included)
    as df.attrs["y0"] (array), for scoring prognostic models (docs/prognostic_privacy.md).

    n_treated: keep only this many randomly chosen treated (all controls kept; a
    separate random stream, so the rest of the replication is unchanged) and recompute
    the truths on the kept rows: a small trial cohort (docs/fedgm_ablation.md)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
    if target not in ("ATE", "ATT"):
        raise ValueError("target must be 'ATE' or 'ATT'")
    design = SCENARIOS[scenario][3]
    if design == "single_arm" and target != "ATT":
        raise ValueError("single_arm supports the ATT only")
    pop = population(data_dir)
    rng = np.random.default_rng(np.random.SeedSequence([int(rep), _SCEN_ID[scenario], 1995]))
    sub = pop.iloc[np.sort(rng.choice(len(pop), size=n, replace=False))].reset_index(drop=True)
    X, H, Y0 = sub[COVARIATES], sub["H"].to_numpy(), sub["Y0"].to_numpy()
    TD = sub["TD"].to_numpy()

    e = propensity(X, H, scenario, data_dir)
    W = (rng.random(n) < e).astype(int)
    q, r = effect_probs(X, data_dir)
    u = rng.random(n)
    Y1 = np.where(Y0 == 1, (u >= q).astype(int), (u < r).astype(int))
    tau_i = r * (1 - Y0) - q * Y0
    if n_treated is not None:
        treated = np.flatnonzero(W == 1)
        if not 0 < n_treated <= len(treated):
            raise ValueError(f"n_treated must be in 1..{len(treated)}")
        rng_t = np.random.default_rng(
            np.random.SeedSequence([int(rep), _SCEN_ID[scenario], 1995, int(n_treated)]))
        keep = np.sort(np.concatenate([np.flatnonzero(W == 0),
                                       rng_t.choice(treated, n_treated, replace=False)]))
        X, H, Y0, Y1, W, tau_i, TD = (X.iloc[keep].reset_index(drop=True), H[keep],
                                      Y0[keep], Y1[keep], W[keep], tau_i[keep], TD[keep])

    df = pd.DataFrame(X.to_numpy(float), columns=[f"X{i}" for i in range(1, len(COVARIATES) + 1)])
    df["H"] = np.where(W == 1, int(pop.H.max()) + 1, H) if design == "single_arm" else H
    df["W"] = W
    df["Y"] = np.where(W == 1, Y1, Y0).astype(float)
    if with_time:
        df["T0"] = np.where(W == 0, TD, np.nan)
    df.attrs["ate_true"] = float(tau_i.mean())
    df.attrs["att_true"] = float(tau_i[W == 1].mean())
    df.attrs["tau_true"] = df.attrs[f"{target.lower()}_true"]
    df.attrs["scenario"] = scenario
    df.attrs["design"] = design
    if with_truth:
        df.attrs["y0"] = np.asarray(Y0, float)
    return df


def with_site_dummies(df):
    """Append the country indicators (sites 1..K-1) as further X columns, for the
    centralized estimators in the observational scenarios (as IHDP's x19..x25)."""
    if df.attrs.get("design") == "single_arm":
        raise ValueError("site dummies identify the treated in single_arm")
    d = len([c for c in df if c[0] == "X" and c[1:].isdigit()])
    out = df.copy()
    for k in range(1, int(df.H.max()) + 1):
        out[f"X{d + k}"] = (df.H == k).astype(float)
    out.attrs = dict(df.attrs)
    return out


# --- Real-treatment check (docs/ist_design.md, "Real-treatment check"): the randomised
# aspirin arm and real 6-month death, confounded by randomised-trial subsampling
# (OSRCT; Gentzel, Garant & Jensen, ICML 2021). No simulated outcome; the truth is the
# trial's own (noisy) estimate on the 14,231 patients.
RCT_GAMMA = 1.2      # strength of the selection, on the same index s(x) as the scenarios
RCT_SHARE = 0.40     # mean selection probability = treated share after selection
RCT_POOL = 6000      # patients drawn per replication; about half are kept (~3,000)
_RCT_ID = 100        # seed stream, distinct from the simulated scenarios


@lru_cache(maxsize=2)
def _rct_model(data_dir=DATA_DIR):
    m = _model(data_dir)
    pop = population(data_dir)
    z = (pop[COVARIATES] - m["mean"]) / m["sd"]
    s_raw = sum(b * z[c] for c, b in _PS_COEF.items()) + _PS_AGE2 * (z["AGE"] ** 2 - 1)
    s = s_raw.to_numpy() / m["s_sd"]
    c = _solve_intercept(RCT_GAMMA * s, RCT_SHARE)
    return c, 1 / (1 + np.exp(-(c + RCT_GAMMA * s)))


def rct_selection_prob(data_dir=DATA_DIR):
    """p(x) for every population patient: P(kept | aspirin arm) = p, P(kept | control) =
    1 - p. With 1:1 randomisation, kept patients have propensity p(x) and the same
    covariate distribution as the population (P(kept | x) = 1/2)."""
    return _rct_model(data_dir)[1]


@lru_cache(maxsize=2)
def rct_reference(data_dir=DATA_DIR):
    """The trial's own estimates on the 14,231 patients (randomised arms, real death):
    ATE = difference in means; ATT of the selected sample = the same with weights p(x)
    (treated after selection have covariate density proportional to p(x)). Each with its
    sampling SE (unequal-variance; weighted means by the linearised variance)."""
    pop = population(data_dir)
    y, w, p = pop.Y0.to_numpy(float), pop.W_asp.to_numpy() == 1, rct_selection_prob(data_dir)

    def wmean(v, a):
        mu = (a * v).sum() / a.sum()
        return mu, ((a * (v - mu)) ** 2).sum() / a.sum() ** 2

    out = {}
    for name, a in (("ATE", np.ones_like(y)), ("ATT", p)):
        m1, v1 = wmean(y[w], a[w])
        m0, v0 = wmean(y[~w], a[~w])
        out[name] = (m1 - m0, float(np.sqrt(v1 + v0)))
    return out


def load_rct(rep, target="ATE", data_dir=DATA_DIR):
    """Replication `rep` of the real-treatment check: X1..X31, H (country), W (real
    aspirin arm), Y (real 6-month death). Draw RCT_POOL patients without replacement,
    then keep each one iff a Bernoulli(p(x)) draw equals its randomised arm."""
    if target not in ("ATE", "ATT"):
        raise ValueError("target must be 'ATE' or 'ATT'")
    pop = population(data_dir)
    p_all = rct_selection_prob(data_dir)
    rng = np.random.default_rng(np.random.SeedSequence([int(rep), _RCT_ID, 1995]))
    idx = np.sort(rng.choice(len(pop), size=RCT_POOL, replace=False))
    w = pop.W_asp.to_numpy()[idx]
    keep = idx[(rng.random(RCT_POOL) < p_all[idx]).astype(int) == w]
    sub = pop.iloc[keep].reset_index(drop=True)
    df = pd.DataFrame(sub[COVARIATES].to_numpy(float),
                      columns=[f"X{i}" for i in range(1, len(COVARIATES) + 1)])
    df["H"] = sub.H.to_numpy()
    df["W"] = sub.W_asp.to_numpy()
    df["Y"] = sub.Y0.to_numpy(float)
    ref = rct_reference(data_dir)
    df.attrs["ate_true"], df.attrs["att_true"] = ref["ATE"][0], ref["ATT"][0]
    df.attrs["ate_true_se"], df.attrs["att_true_se"] = ref["ATE"][1], ref["ATT"][1]
    df.attrs["tau_true"] = df.attrs[f"{target.lower()}_true"]
    df.attrs["scenario"] = "rct_osrct"
    df.attrs["design"] = "observational"
    return df
