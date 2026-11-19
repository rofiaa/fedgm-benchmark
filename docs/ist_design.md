# IST semi-synthetic benchmark: design (fixed before any run)

Data: International Stroke Trial database v2 (Sandercock, Niewada & Czlonkowska 2011,
doi:10.7488/ds/104, ODC-By), `setup/download_ist.sh`. Covariate list follows Bret
Nestor's `preprocess_IST` (2026-11-12), with the changes below.

## Why semi-synthetic

The randomised aspirin effect on 6-month death is -0.9 pp (SE 0.6): too noisy to rank
estimators, and the trial has no confounding. So we keep IST's real patients,
covariates, countries and **real 6-month death as Y(0)**, simulate treatment from a
known propensity score, and simulate Y(1) from Y(0) with a known effect. The truth is
exact, and the outcome-covariate relation is real (no model of ours generates it).

## Population (`src/dgps/ist.population()`)

- Drop the pilot phase (984 patients; `RATRIAL`/`RASP3` not recorded), patients with
  6-month status unknown (`FDEAD` missing or "U"), and keep the 9 countries with
  >= 500 remaining patients (UK, Italy, Switzerland, Poland, Netherlands, Sweden,
  Australia, Norway, Argentina): **14,231 patients**. Sites H = 0..8, largest first.
- 31 covariates X1..X31: AGE, RSBP, RDELAY (continuous, X1..X3); SEX (F = 1), RSLEEP,
  RATRIAL, RCT, RVISINF, RHEP24, RASP3; RCONSC drowsy / unconscious (alert = base);
  STYPE LACS / POCS / TACS (PACS = base; the 47 "OTH" join the base); RDEF1..8 as
  "yes" and "can't assess" indicators ("no" = base).
- Not used: `DASP14`/`DASPLT` (post-randomisation; `DASPLT` exists only for survivors to
  discharge), `DAYLOCAL`, the randomised arms (`RXASP`, `RXHEP`).
- Y(0) = `FDEAD` (1 = dead at 6 months).

## Replication r of scenario s (`load(rep, scenario, target)`)

1. Subsample n = 3,000 patients without replacement (all from the 14,231).
2. Treatment: e(x, h) = expit(c + gamma * s(x) + delta_h), with s(x) a fixed linear
   index (standardized over the population, sd 1) that makes treatment more likely in
   younger, alert, less severe patients and has an age^2 term (so a linear PS model is
   misspecified):
   s_raw = -0.5 z_age + 0.3 (z_age^2 - 1) - 0.4 z_drowsy - 0.4 z_unconscious - 0.4 z_TACS
           + 0.3 z_SBP - 0.3 z_delay + 0.3 z_infarct_visible - 0.3 z_AF + 0.2 z_prior_aspirin.
   c solves for the population treated share.
3. Effect: a death is prevented with prob q(x) = expit(-1.6 + 0.4 z_age + 0.5 TACS);
   a survivor dies with prob r(x) = expit(-4.0 + 0.5 z_SBP + 0.4 z_age) (bleeding).
   Y(1) drawn from Y(0) accordingly; Y = W Y(1) + (1 - W) Y(0).
4. Truth: tau_i = r(x_i)(1 - Y0_i) - q(x_i) Y0_i (exact given the data);
   ATE = mean over the sample, ATT = mean over the treated. Benefit is larger in old /
   TACS patients, who are treated less, so ATT is closer to 0 than ATE (20-rep means:
   ATE -4.1 pp in every scenario; ATT -2.7 / -1.1 / -1.4 / -0.9 pp in obs_good /
   obs_poor / obs_site / single_arm; naive difference -10 to -17 pp).

| Scenario | gamma | delta_h | Treated share | Estimands | Notes |
|---|---|---|---|---|---|
| `obs_good` | 0.6 | 0 | 40% | ATE, ATT | site not a confounder |
| `obs_poor` | 1.8 | 0 | 40% | ATE, ATT | poor overlap |
| `obs_site` | 1.2 | -1.5..+1.5 | 40% | ATE, ATT | low-mortality countries treat more: **site is a confounder** (country mortality 13-30% beyond case mix) |
| `single_arm` | 1.2 | 0 | 8% | ATT | Bret's single-arm setting (treated data shareable). Our placement: treated form one extra "trial" site (H = 9); the 9 country sites hold controls only |

## Estimators

- FedDSM, ps="x" (all) and ps="site" (obs scenarios; undefined in single_arm by design).
- Khellaf et al. Fed-IPW / Fed-AIPW (FedAvg and NN membership) and Meta-SW: obs
  scenarios only (no site has both arms in single_arm).
- Centralized: pooled PS (IPW, AIPW), DSM-RF and AIPW RF + RF (flex_outcome), and
  GenMatch (X + PS logit; balance matrix X plus squares/products of X1..X3; Narval only).
  Centralized methods get the country dummies in obs scenarios (`with_site_dummies`),
  as IHDP; in single_arm they would identify the treated, so not there.
- Accuracy only (FedDSM has no SE yet; no bootstrap): label tables "accuracy only".

## Reps and reading rule

100 reps per scenario (GenMatch: 30, Narval). Primary: RMSE and bias vs the exact
truth, paired by rep. The question for the supervisors: does centralized GenMatch beat
FedDSM on IST (any scenario, paired RMSE difference > 2 SE)?

## Measured overlap (post hoc, 2026-11-17; the scenarios above are unchanged)

The scenario names above were assigned from gamma / delta_h, not measured.
`experiments/checks/overlap_metrics.py` → `results/checks/overlap_metrics.csv` measures them
from the true PS, overall and within the worst site, next to Khellaf et al.'s DGPs A/B:

| Scenario | Overlap coef. | Control ESS (ATT) | Worst site coef. / ESS |
|---|---|---|---|
| obs_good | 0.79 | 65% | 0.77 / 56% |
| obs_poor | 0.52 | 0.8% | 0.49 / 0.4% |
| obs_site | 0.53 | 10% | 0.57 / 7% |
| single_arm | 0.58 | 6% | one arm per site |
| Khellaf A / B, poor local | 0.58 / 0.61 | 36% / 45% | 0.17 / 0.23 (site 2) |
| Khellaf A / B, good local | 0.76 / 0.80 | 63% / 70% | 0.67 / 0.75 |

- Khellaf et al.'s levels are **local** (site 2's treatment model); overall overlap stays
  moderate. Our obs_poor is **global** and far more extreme on the weights (ESS < 1%).
- obs_site and single_arm are also poor overlap globally, so neither isolates its own
  mechanism (site confounding; one arm per site) from poor overlap.
- Proposed grades (post hoc, to agree with the supervisors), the same rule overall and for the
  worst site: good if coef. ≥ 0.65 and ESS ≥ 45%; poor if coef. < 0.55 or ESS < 20%; none if a
  site has one arm; otherwise moderate.

## Real-treatment check (`rct_osrct`; fixed 2026-11-18, before any run)

Why: the scenarios above simulate treatment and Y(1), so they test estimation on real
covariates and real baseline risk, not on a real treatment. This check keeps the
**randomised aspirin arm (`RXASP`) and the real 6-month death for both arms**.

- Confounding by randomised-trial subsampling (OSRCT; Gentzel, Garant & Jensen, ICML
  2021): per replication draw 6,000 of the 14,231 without replacement; keep a patient iff
  a Bernoulli(p(x)) draw equals their arm. With 1:1 randomisation (7,105 vs 7,126) the
  kept patients have propensity p(x) and the population's covariate distribution
  (P(kept | x) = 1/2); about 3,000 kept, 40% treated.
- p(x) = expit(c + 1.2 s(x)): the scenarios' index s(x) (age^2 term included) with
  gamma = 1.2, no country shift; c gives mean 0.40. Heparin (randomised independently)
  stays in the outcome as noise.
- Truth: the trial's own estimates on the 14,231 (`ist.rct_reference()`): ATE = difference
  in means, **-1.35 pp (SE 0.71)**; ATT = the same with weights p(x), **-1.74 pp (SE 0.62)**.
  The same truth for every replication, so its error is shared by all methods.
  (The -0.9 pp above is the whole-trial figure; our 9-country population gives -1.35.)
- Naive difference in means after selection: about -14 pp (20-rep check), so the
  selection induces strong confounding.
- Configs `experiments/configs/ist_rct.py` (ATE) and `ist_rct_att.py` (ATT, plus Bret's
  Fed-GenMatch); the methods of ist.py; GenMatch on Narval. 100 replications.
- Reading rule: **no ranking.** Per method, mean estimate over the replications minus the
  reference, z = that difference / sqrt(SE_ref^2 + MCSE^2); |z| > 2 flags a method as
  biased on real treatment and outcome. Spread (SD over replications) is reported but,
  like RMSE against a noisy truth, not used to rank.
