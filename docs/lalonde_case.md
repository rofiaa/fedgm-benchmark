# LaLonde case study: balance, stability and federated fidelity (design)

Design fixed 2026-12-06, before any run. Script: `experiments/checks/lalonde_case.py`.

## Why

The point estimate on LaLonde cannot rank methods: almost every estimate in N6 is within one
benchmark SE ($671) of $1,794. This study asks other questions of the one real data set where
centralized genetic matching has a published history (Diamond & Sekhon 2013):

1. **Balance.** Which methods balance the treated and the external controls, judged on measures
   each method did *not* optimize?
2. **Federated fidelity.** Does each step of the federated protocol return what the centralized
   computation returns? And how much balance do the federated restrictions cost (site-local
   search, no search)?
3. **Stability.** How much do the estimate and the balance move over search seeds?
4. **Sanity and placebo.** The ATT with a 95% CI next to $1,794. A placebo outcome with a
   known effect of 0.

Imbens & Xu (2024, arXiv:2406.00827) note that LaLonde (1986) used 1975 earnings as a placebo
outcome and that the Dehejia–Wahba subset, which also has 1974 earnings, allows a stronger
placebo test. They report placebo estimates far from 0 on these data. We use the same test.

## Data

- **Treated:** the 185 NSW treated of the Dehejia–Wahba subset (site 0, shareable under the
  single-arm assumption).
- **Controls:** PSID-1 (2,490) and CPS-1 (15,992), from genmatch-lalonde's `data/dw`.
- **Covariates (8):** age, education, black, hispanic, married, nodegree, re74, re75. Earnings
  are in $1,000 inside the methods. Estimates are reported in $.
- **Outcome:** re78. Estimand: ATT.
- **Placebo:** outcome re75, covariates without re75 (7). The true effect is 0 under
  unconfoundedness.

## Site layouts (treated always at site 0)

| Layout | Control pool | Sites |
|---|---|---|
| `psid_rand` | PSID-1 | 5, at random (fixed seed) |
| `psid_earn` | PSID-1 | 5, by quintile of re74 + re75: sites differ in earnings, so local overlap is poor |
| `cps_rand` | CPS-1 | 5, at random |
| `cps_earn` | CPS-1 | 5, by quintile of re74 + re75 |
| `both` | PSID-1 + CPS-1 | 2, one per survey |

Sites are functions of X or random, so the site is not a confounder given X. Methods that pool
controls across sites give the same answer under every layout of one pool, apart from the
steps that use sites (cross-fitting folds of the correction, the site-local search). Methods
that work site by site (meta-analysis) do not.

## Methods (all ATT)

Federated, pooled controls (ours). Four matches per treated with replacement. Correction:
binned_t ridge from per-site sums (the current pipeline).

| Label | Matching covariates | Weights |
|---|---|---|
| `FedGM` | outcome LASSO (1-SE) | full genetic search (100 per generation, stop after 10 without improvement), max \|SMD\| |
| `FedGM-all` | all 8 | the same search (the draft's design: no selection) |
| `FedSite` | outcome LASSO | the search at each site, best proposal by the global objective (one global round) |
| `FedLW` | outcome LASSO | LASSO-slope weights, no search |
| `FedMaha` | outcome LASSO | equal weights, no search |

Each is reported with the correction (primary) and without it. The correction does not change the
matches, so balance is the same.

Centralized references:
- `GM`, `GM-BA`: GenMatch with D&S settings (`src/estimators/genmatch.py`, target ATT, X + PS
  logit, balance matrix X, X², X_iX_j, pop.size 1000, M = 1). Depends on the pool only.
- `Maha`: Mahalanobis on X + PS logit, M = 1 (same call).
- `IPW`, `AIPW`: pooled logistic PS, ATT odds weights (Hájek) and ATT-AIPW with a linear outcome
  model (`pooled_ps`). Federated by distributed Newton in practice (same estimate).
- `Reg`: the outcome model alone, mean over the treated of Y − m̂₀(X), binned_t.

Single-arm meta-analysis (Bret's request). Each control site k receives the treated and runs a
two-arm analysis locally. It releases τ̂_k and its variance split into a treated part and a
control part. Every τ̂_k uses the same treated patients, so the estimates are correlated. They are
pooled by inverse variance with that correlation included: generalized least squares with
covariance Σ = (treated part, shared by all sites) + diag(control part_k). The textbook
inverse-variance estimate, which ignores the correlation, is reported alongside (`tau_iv_naive`,
`se_iv_naive`):
- `MetaLW`: FedLW at site k (LASSO on site k's controls, LASSO-slope weights, 4 matches, binned_t
  correction fitted on site k). Variance = `se_cond`'s two terms. Given X, the treated noise is the
  same in every τ̂_k, so the shared part is one number: the mean of the sites' treated terms.
- `MetaAIPW`: ATT-AIPW at site k (logistic PS treated vs site k, linear outcome model on site k's
  controls), influence-function variance with the nuisances fixed. The treated part's covariance
  across sites comes from the treated rows' terms Y_i − μ̂₀ₖ(X_i).
- A site is undefined if it has fewer than 50 controls or its local fit fails. Undefined sites are
  counted and left out of the pooled estimate.
- Cochran's Q over the defined sites, generalized to Σ: (τ̂ − τ̄)ᵀ Σ⁻¹ (τ̂ − τ̄), K − 1 degrees of
  freedom. Every τ̂_k targets the same ATT, so a small Q p-value points to bias at some sites
  (poor local overlap).

## Seeds

- `FedGM`, `FedGM-all`, `FedSite`, `FedLW`, `FedMaha`, `Reg`, `MetaLW`: seeds 0–19 (the seed
  also sets the LASSO folds and the correction folds).
- `GM`: seeds 0–4 per pool (Narval: rgenoud at pop.size 1000 on 16k controls). Placebo: seed 0.
- `IPW`, `AIPW`, `MetaAIPW`: deterministic, one run.
- Placebo for every other method: seeds 0–4.

## Balance measures (all computed on the 8 covariates, treated vs weighted controls)

Weights: matching counts (with replacement), or the odds weights for IPW. Not computed for
AIPW, Reg or the meta-analyses (no single matched sample).

- max |SMD| over the 8 covariates and the two zero-earnings indicators (re74 = 0, re75 = 0).
  Denominator: the pooled SD of the raw sample, the same for every method.
- max KS statistic over the 4 continuous covariates (age, education, re74, re75). The
  statistic, not its p-value: p-values depend on n and are not valid with reused controls.
- max |log variance ratio| over the same 4.
- Wasserstein-1 of re74 and of re75, divided by the pooled raw SD.
- Kish effective number of controls.

What each method optimized (stated next to every balance table):

| Method | Optimizes |
|---|---|
| FedGM, FedSite | max \|SMD\| over the selected covariates |
| FedGM-all | max \|SMD\| over all 8 |
| GM | smallest p-value of paired t and KS tests over X, X², X_iX_j |
| FedLW, FedMaha, Maha, IPW | no balance measure |

So the measures that no method optimizes are the variance ratios, W1 and the zero shares.
The KS statistic is optimized only by GM.

## Federated fidelity (layouts all five, seed 0)

Each step's federated computation against the centralized one:

| Step | Federated computation | Pass if |
|---|---|---|
| F1 pooled SD | per-site (n, Σx, Σx²) | max relative difference < 1e-12 |
| F2 outcome LASSO, CV and 1-SE rule | per-site, per-fold sums (n, Σx, Σy, X'X, X'y, y'y), coordinate descent on the summed Gram matrix, same fold labels | same selected set. Report the largest slope difference and the share of seeds 0–19 with the same set |
| F3 objective | with replacement: each site returns every treated patient's m nearest local controls (distance, id) and the matched sums; the coordinator merges | relative difference < 1e-9 on 1,000 random weightings and on the final weights |
| F4 matches and τ̂ | F3's merge at the final weights | identical matched sets; \|Δτ̂\| < $1 |
| F5 correction | binned_t is already computed from per-site sums | not tested (same code path) |

The search is a deterministic function of its seed and the objective values. So if F3 passes on
every weighting, the federated search takes the same path as the centralized one. We test 1,000
random weightings plus the final weights, not the whole path.

The real federated costs are then measured as balance differences: FedSite and FedLW against
FedGM (fewer rounds), and FedGM against GM (our search and objective vs rgenoud's).

## Reading rules (fixed now)

1. **Fidelity.** The protocol reproduces the centralized pipeline if F1, F3 and F4 pass and F2
   picks the same set. If F2 differs, report how often over seeds 0–19 and the resulting |Δτ̂|.
2. **Balance (primary).** Per layout and method: median over seeds of each measure, and the
   range. A method "balances" if max |SMD| ≤ 0.10, max KS ≤ 0.10 and every variance ratio is in
   [0.5, 2]. These are conventional descriptive thresholds, not tests. Balance on the covariates
   the LASSO dropped is shown separately.
3. **Stability.** SD of τ̂ and range of max |SMD| over seeds, per method and layout.
4. **Sanity, not ranking.** τ̂ with a 95% CI: se_cond for our corrected arms (se_pop alongside),
   Abadie–Imbens for GM and Maha, influence function for IPW and AIPW, the pooled variance for
   the meta-analyses. z = (τ̂ − 1,794) / √(SE² + 671²). |z| > 1.96 is flagged. Methods are not
   ranked by |τ̂ − 1,794|.
5. **Placebo.** A 95% CI that excludes 0 is a failed placebo, reported per method and layout.
6. **Meta-analysis.** Pooled-control vs site-by-site estimates (MetaLW vs FedLW, MetaAIPW vs
   AIPW) per layout, with Q and the number of undefined sites. Nothing is adopted from this
   study. It describes; the simulations decide.

## Expectations (recorded before the run)

- `FedGM` will show worse max |SMD| over all 8 covariates than `GM`, because the LASSO keeps 3–4
  of 8 and the dropped covariates are not balanced. `FedGM-all` should be close to `GM` on SMD and
  worse on KS, which only GM optimizes.
- Fidelity: F1, F3, F4 exact. F2 the same set in most seeds, with occasional flips at near-ties
  of the 1-SE rule (as between the Mac and Narval, G-runs of 2026-12-05).
- Meta-analysis: in `psid_earn` and `cps_earn` the high-earnings sites have almost no controls
  like the treated, so their τ̂_k are biased and Q is large. In the random layouts the meta and
  pooled estimates should be close.
- Placebo: most methods fail on PSID-1, as Imbens & Xu report.

## Limits

One data set, one treated cohort. The layouts are ours. The benchmark is itself an estimate.
Covariates are few (8), so the selection step matters less here than on ACIC or IST.

## Results, part 1 (2026-12-06): PSID-1 layouts and fidelity

Run on the Mac; CPS-1, `both` and GenMatch are pending (Narval). Findings log: G36.

**Fidelity (all five layouts):** F1 1e-14 to 2e-13; F2 the same set in 100 / 100 cases (largest slope difference $0.14,
slopes up to $549); F3 largest relative difference 4e-13, identical matches on all 1,001 weightings; F4 identical
matches and counts, |Δτ̂| = $0. The protocol reproduces the central pipeline. Expectation (occasional F2 flips) wrong:
none occurred.

**Balance, PSID-1 (median over 20 seeds; the same in both layouts except FedSite):**

| Method | max \|SMD\| | worst covariate | max KS | max \|log VR\| | zero-earnings gap 1974 / 1975 (SD) |
|---|---|---|---|---|---|
| Raw | 1.84 | married | 0.77 | 2.88 | — |
| FedGM (LASSO: education, re74, re75) | 1.32 | age (−1.32), married (−1.27), black (0.82) | 0.47 | 1.04 | −0.02 / −0.36 |
| FedSite | 1.23–1.30 | same | 0.45–0.46 | 1.05 | |
| FedLW / FedMaha | 1.24 | same | 0.44–0.45 | 1.07 | |
| FedGM-all | 0.65 | zero 1974 earnings | 0.25 | 0.14 | 0.65 / 0.14 |
| IPW | 0.82 | zero 1974 earnings | 0.32 | 0.60 | 0.82 / 0.14 |

No method "balances" by the fixed thresholds. Expectation confirmed: the dropped covariates are the problem (age
ends worse than raw). FedGM-all balances every mean (≤ 0.05) but not the zero shares, which no objective contains.

**ATT ($, median over seeds; SD over seeds):** FedGM 2,565–2,629 (SD 353–380), FedSite 2,649–2,656, FedLW 2,807–2,829,
FedMaha 2,676–2,731, FedGM-all 1,321–1,331 (SD 93–125), Reg 2,032, IPW 1,759, AIPW 2,053. None flagged.

**Meta-analysis:** psid_earn: MetaLW −2,606 (flagged, Q p ≈ 0), MetaAIPW 1,859 (Q p ≈ 0; site estimates −11,234 to
6,881). psid_rand: MetaAIPW 2,142 (Q p 0.66), MetaLW 4,466 (flagged in every seed, Q p 0.08). Expectation half right:
the earnings layout breaks both meta-analyses, but matching site by site also fails with random sites.

**Placebo (re75):** every method with an SE fails in most seeds: ours +1,343 to +1,417 (60–80% of seeds), FedGM-all
−1,900, IPW −3,023, AIPW −2,480, MetaAIPW −2,136 / −8,896, MetaLW (100%). Reg has no SE, so no verdict. Expectation
confirmed.

**Note (2026-12-06, checked in D&S 2013, `papers/Diamond-GENETICMATCHINGESTIMATING-2013.pdf`):** D&S's LaLonde
application matches on the same eight covariates as ours (age, education, re75, nodegree, black, married, hispanic,
re74; section IV). The zero-earnings indicators u74 / u75 appear only in their second simulation's propensity model
(eq. 4), not as matching or balance covariates. GenMatch's fitness instead includes KS tests on every non-binary
covariate, their squares and interactions, and a KS statistic on re74 is at least the gap in the share with zero
earnings. So their objective penalizes the zero-share gap that max |SMD| misses (FedGM-all: max KS 0.25 ≈ the
1974 zero-share gap of 0.245). Their results: CPS-1 $1,734 (smallest balance p-value 0.21), PSID-1 $1,045 (0.029,
"poor" balance).

## Results, part 2 (2026-12-07): CPS-1, both surveys, centralized GenMatch (Narval)

**Balance (median over seeds; max |SMD| over the 8 covariates / 1974 zero-share gap in SD / max KS):**

| Method | PSID-1 | CPS-1 | PSID-1 + CPS-1 |
|---|---|---|---|
| FedGM (LASSO selection) | 1.32 / 0.02 / 0.47 | 2.09 / 0.24 / 0.09 | 1.84 / 0.12 / 0.05 |
| FedGM-all | 0.05 / 0.65 / 0.25 | 0.01 / 0.21 / 0.13 | 0.00 / 0.33 / 0.17 |
| GenMatch (D&S settings, M = 1) | 0.15 / 0.44 / 0.18 | 0.03 / 0.30 / 0.12 | 0.03 / 0.19 / 0.11 |
| Mahalanobis on X + PS (M = 1) | 0.12 / 1.04 / 0.40 | 0.02 / 0.48 / 0.19 | 0.03 / 0.48 / 0.19 |
| IPW | 0.08 / 0.82 / 0.32 | 0.06 / 0.65 / 0.28 | 0.05 / 0.66 / 0.26 |

FedGM's worst covariates: age, married (PSID-1); black, married (CPS-1, both). Random layouts shown (the earnings
layouts differ only for the site-dependent methods). On the means, FedGM-all and IPW balance as well as GenMatch or better; none of them closes the zero-share gap
(IPW leaves the largest, 0.65–0.82). GenMatch's
smallest balance p-value: 0.13–0.23 on CPS-1 (D&S 0.21), 0.000–0.005 on PSID-1 (D&S 0.029).

**ATT ($; median, range over seeds):** CPS-1: FedGM 2,153, FedGM-all 1,717, GenMatch 1,541 (1,151–1,692; D&S
1,734), GenMatch-BA 1,603, Mahalanobis 2,074, IPW 1,182, AIPW 1,275. PSID-1: GenMatch 288 (115–354; D&S 1,045),
GenMatch-BA 534. Both surveys: FedGM 1,982, FedGM-all 1,963, GenMatch 2,007. None flagged against $1,794.

**Meta-analysis:** CPS-1 random sites (about 3,200 controls each): MetaLW 1,418 (Q p 0.60), MetaAIPW 1,266 (Q p
0.90): fine, unlike PSID-1's 500-control sites (MetaLW 4,466). By earnings: MetaAIPW 35, MetaLW 1,098, Q p ≈ 0 for
both. Two surveys as two sites: MetaLW 2,183, MetaAIPW 1,373 (Q p 0.20 / 0.26).

**Placebo (re75):** fails for nearly every method and pool (CPS-1: ours −$1,120 to −1,140, GenMatch −1,143,
IPW −1,397). Exception: on the two surveys pooled, ours with the LASSO selection (−$354 to −408) excludes 0 in
only 20% of seeds; FedGM-all (−1,079), GenMatch (−1,106) and the weighting estimators fail.

**Expectations:** FedGM worse than GenMatch on all-covariate balance: right (selection). FedGM-all close to
GenMatch on SMD: right (better); worse on KS: about equal. Meta-analysis breaks under the earnings layouts: right;
matching site by site fails only with small sites (new). Placebo fails on PSID-1: right, and on CPS-1 too.
