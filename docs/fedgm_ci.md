# Confidence intervals for the no-search pipeline (started 2026-12-05)

## Diagnosis (existing results, `results/checks/tails_se/`, FedLW with binned_t correction)

| | 95% coverage, `se_prop` | within-setting SD / SE | mean error / SE |
|---|---|---|---|
| ACIC (77 settings × 5) | 0.83 | 1.12 | +0.34 |
| IST (235 treated) | 0.97 | 0.88 | −0.02 |
| IHDP | 0.99 | 0.51 | +0.16 |

On ACIC both parts fail: the SE is about 12% too small **and** the estimate is biased by about a third of
an SE. A better variance alone would reach roughly 0.88, so the bias also needs handling.

**Correction (2026-12-05, after step 1):** the ACIC column "within-setting SD / SE" is not a variance check.
`aciccomp2016::dgp_2016` draws a new outcome surface and treatment model in every replication (settings 1, 30,
61, replications 1 vs 2: correlation of μ₀ across replications −0.13 to 0.06), so the spread within a setting
is mostly bias that changes from surface to surface. Only per-dataset coverage is meaningful on ACIC.

## Step 1: variance candidates and a bias allowance (`experiments/checks/ci_candidates.py`, fixed before the run)

Current formulas (prop, pop, cond); Otsu–Rai linearisation (lin); bootstrap within site and arm with
matches fixed, without (boot_fixed) and with (boot_refit) refitting the outcome model. Bias allowance:
|estimate with binned_t − estimate with quad_ridge| added to the half-width. Data: ACIC reps 30–39 (770),
IHDP 0–99, IST 350–449 (two cohorts). Usable: 92–98% coverage in every family. Narval.

## Step 1b: ACIC with only the noise redrawn (`experiments/checks/ci_noise.py`, fixed 2026-12-05 before the run)

ACIC replication 30 of each of the 77 settings; covariates, sites, treatment and the true outcomes μ₀, μ₁ kept;
Y = μ_W + N(0, 1) redrawn 40 times (ACIC's own noise model: `y = rnorm(mu, RSP_SIGMA_Y)`, residual SD 0.99–1.00,
unrelated to μ). Truth: the sample ATT from μ, fixed across draws. Whole pipeline and all six SE candidates per draw.
Reading rule: (1) variance: SD of (τ̂ − dataset mean)·√(R/(R−1)) / SE and its 95% coverage; right size = SD
0.9–1.1 and coverage 93–97%; (2) bias: |dataset bias| / SD over the draws, coverage of the truth with and without
the allowance, and whether the allowance tracks |bias| (Spearman over datasets). Narval, 64 cores.

Next, depending on step 1: a richer correction model to shrink the ACIC bias, or bias-aware intervals.

## Results

**IST and IHDP (2026-12-05, Mac; `results/checks/ci/{ist,ihdp}.csv`).** 95% coverage, and SD of error / SE
(1 = right size; IHDP pooled per replication because every replication has its own outcome scale):

| | prop | pop | cond | lin | boot fixed | boot refit |
|---|---|---|---|---|---|---|
| IST, 235 treated | 0.96 (0.92) | 0.93 (0.99) | 0.93 (0.99) | 0.93 (0.98) | 0.94 (0.98) | 0.94 (0.95) |
| IST, 50 treated | 0.98 (0.87) | 0.97 (0.95) | 0.96 (0.97) | 0.96 (0.95) | 0.97 (0.95) | 0.97 (0.92) |
| IHDP | 0.99 (0.62) | 0.99 (0.65) | **0.94 (0.96)** | 0.99 (0.66) | 0.99 (0.69) | 0.99 (0.67) |

- Every candidate is usable on IST. On IHDP only `cond` has the right size; the others are about 1.5x too wide.
  IHDP's truth is the effect in the fixed sample, which is what `cond` targets.
- The outcome model's own variance is small here: boot refit vs boot fixed differ by at most 6%.
- The bias allowance (|binned_t − quad_ridge|) averages 0.003 (IST) and 0.11 (IHDP, SD of error 0.41): it barely
  changes these intervals.

**ACIC (2026-12-05, Narval job 11596218, 770 datasets; `results/checks/ci/acic.csv`).** 95% coverage, without
and with the bias allowance (all families):

| | prop | pop | cond | lin | boot fixed | boot refit |
|---|---|---|---|---|---|---|
| ACIC | 0.84 / 0.92 | 0.83 / 0.92 | 0.76 / 0.88 | 0.85 / 0.92 | 0.85 / 0.93 | 0.87 / **0.94** |
| IST, 235 treated | 0.96 / 0.96 | 0.93 / 0.94 | 0.93 / 0.94 | 0.93 / 0.95 | 0.94 / 0.95 | 0.94 / 0.96 |
| IST, 50 treated | 0.98 / 0.99 | 0.97 / 0.98 | 0.96 / 0.97 | 0.96 / 0.98 | 0.97 / 0.98 | 0.97 / 0.98 |
| IHDP | 0.99 / 0.99 | 0.99 / 0.99 | 0.94 / 0.98 | 0.99 / 0.99 | 0.99 / 0.99 | 0.99 / 0.99 |

ACIC: mean error +0.047, mean error / SE +0.35 (boot refit) to +0.54 (cond); mean allowance 0.098 (SD of error
0.224). Per-setting coverage (boot refit, no allowance): median 0.90, lower quartile 0.80; misses do not depend on
the number of treated.

- **Under the reading rule no candidate is usable:** without the allowance every one fails ACIC (best 0.87); with
  it, boot refit is the only one at 92% or more in every family (ACIC 0.94, IST 0.96 / 0.98), but IHDP's 0.99 is
  above 98% (too wide, about 1.5x), and `cond`, right on IHDP, fails ACIC (0.88).
- The ACIC failure is mostly bias, which differs per dataset (see the correction above): the allowance lifts every
  candidate by 7–12 points, more than the gap between the variance candidates (cond to boot refit: 11 points).
- The outcome model's variance matters more on ACIC than elsewhere: boot refit is the widest and best, but the
  2-point gain over boot fixed is small next to the allowance's.

**Step 1b, ACIC with only the noise redrawn (2026-12-06, Narval job 11597866; `results/checks/ci/acic_noise.csv`,
77 settings × 40 draws).**

| | prop | pop | cond | lin | boot fixed | boot refit |
|---|---|---|---|---|---|---|
| SD(centred error / SE) (right size: 0.9–1.1) | 0.53 | 0.54 | 0.66 | 0.49 | 0.49 | 0.45 |
| Coverage of the dataset's mean (93–97%) | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 |
| Coverage of the truth, without / with allowance | 0.82 / 0.92 | 0.81 / 0.91 | 0.73 / 0.86 | 0.86 / 0.94 | 0.86 / 0.93 | 0.87 / 0.94 |

- **Variance: every candidate is too large, by 1.5x (cond) to 2.2x (boot refit).** None meets the rule.
- **Bias dominates:** |dataset bias| / SD over the draws has quartiles 0.79 / 1.67 / 3.07; 71% of the datasets are
  biased by more than one noise SD. The allowance tracks the bias only loosely (Spearman 0.42 over datasets) and is
  on average 65% of it.
- So step 1's near-nominal ACIC coverage with boot refit + allowance (0.94) came from SEs about twice too wide
  offsetting the bias, not from a correct variance or bias estimate.
- **Why `cond` is too wide (post-hoc, `experiments/checks/ci_noise_sigma.py`, draw 0 per setting):** its
  nearest-neighbour noise variance in the matching space has median 6.2 (treated) and 3.1 (controls), against the
  true 1; the same estimator on the pure noise gives 1.00. The residuals still hold signal: for the treated, the
  patient's own treatment effect, which varies; for both arms, the correction's misfit. With the true variance
  plugged in, `cond` is about right: spread / SE 1.15 (median), the rest plausibly from selection and folds
  changing between draws.

**Next (revised proposal, not run):** (a) a better noise-variance estimate for `cond` (e.g. the nearest-neighbour
estimate on all covariates, or on residuals from a model that includes the treatment-effect heterogeneity, for the
treated); (b) bias first: a richer correction, or a calibrated, bias-aware allowance; (c) which variance to report
depends on the estimand: `cond` for the effect in the patients at hand (ACIC, IHDP truths), the population
formulas for a population ATT.

## Step 2 (fixed 2026-12-06, before the run)

**2a, a richer correction** (`experiments/checks/ba_interactions.py`): on FedLW's matches, corrections none /
binned_t / binned_t + products of the top 5 or 10 selected covariates (by FedLW weight) / quad_ridge / the true μ₀
(floor). Data: ACIC replication 30 with the noise redrawn 20 times (draws 0–19 of step 1b) and step 1's 770 ACIC
datasets. Adopted if the median |bias| / noise SD drops by ≥ 25%, the ACIC RMSE improves (z < −2), and IST / IHDP
do not get worse (checked before adoption).

**2b, the treated noise variance without their effect heterogeneity** (`experiments/checks/ci_noise_sigma.py`,
part 2): a model of Y(1) fitted on the treated alone (ridge on the binned basis + top-10 products, or a random
forest; cross-fitted), its residual variance (constant, or NN on the residual), and for the controls the NN estimate
on all covariates or on the bt_int10 residual. Adequate if the median variance is within 0.8–1.25 of the truth (1)
and `cond` has median spread / SE in 0.9–1.1.

### Step 2 results (2026-12-06, Narval jobs 11616232, 11616233)

**2a** (`results/checks/ba_interactions.csv`; noise: 77 settings × 20 draws; ACIC: 770 datasets):

| Correction | median \|bias\| / noise SD (q25–q75) | median \|bias\| vs binned_t | ACIC RMSE (z vs binned_t) |
|---|---|---|---|
| none | 3.07 (1.39–6.06) | 1.84 | 0.389 (+8.8) |
| binned_t (current) | 1.79 (0.74–3.29) | 1 | 0.229 |
| + top-5 products | 1.72 (0.75–3.25) | 0.99 | 0.226 (−2.6) |
| + top-10 products | 1.77 (0.72–3.21) | 1.00 | 0.220 (−4.0) |
| quad_ridge | 1.43 (0.58–3.42) | 0.79 | 0.244 (+1.3) |
| true μ₀ | 0.16 (0.06–0.27) | 0.07 | 0.064 (−7.3) |

- **The bias is the correction's misfit:** on the same matches, the true μ₀ removes 93% of it. Matching alone leaves
  large discrepancies on ACIC's surfaces; an exact correction would fix them.
- **Interactions do not shrink the bias** (median ratio 0.99–1.00); the top-10 products lower the ACIC RMSE by 4%
  (z −4.0). quad_ridge cuts the median bias by 21% but not the RMSE. **None adopted** (rule: ≥ 25% bias cut and
  better RMSE). ACIC's surfaces (mostly step / exponential) need a more flexible correction than additive + pairwise
  linear terms.

**2b** (`results/checks/ci/acic_noise_sigma.csv`, draw 0 of each setting). Median variance estimate (truth 1) and
median spread / SE of the resulting `cond`:

| Noise variance estimate | treated | controls | spread / SE |
|---|---|---|---|
| current (NN in the matching space) | 6.23 | 3.31 | 0.60 |
| treated: ridge model of Y(1), NN on residual | 3.47 | 3.31 | 0.69 |
| treated: forest model of Y(1), NN on residual | 2.66 | 3.31 | 0.72 |
| treated: forest, mean squared residual | 4.26 | 3.31 | 0.64 |
| forest + controls NN on all covariates | 2.66 | 4.82 | 0.62 |
| forest + controls on the top-10-products residual | 2.66 | 3.24 | 0.74 |
| true treated variance, controls as now | 1 | 3.31 | 0.86 |
| true variance in both arms | 1 | 1 | 1.17 |

- **Not adequate under the rule:** a treated-only forest more than halves the treated estimate (6.2 → 2.7), but no
  variant reaches spread / SE 0.9–1.1; the control side (3.3) is inflated by the same misfit, and neither the
  covariate space nor the interactions fix it.
- 2a and 2b have one cause: the outcome models capture too little of ACIC's surfaces, which leaves both the bias and
  the inflated variance estimates. Next lead: a more flexible private correction (e.g. `treated_trees`: a forest's
  partition grown on the shareable treated rows, filled with the controls' leaf sums), checked for bias and variance
  together.

**Earlier proposal (superseded by step 1b):** (a) a clean ACIC variance check: keep each dataset's covariates, treatment and true
surfaces, redraw only the outcome noise (about 50 draws per dataset on a subset), which tells whether boot refit's
size is right once bias is fixed; (b) shrink the per-dataset bias (richer correction) or calibrate the allowance
(e.g. bias-aware critical values); (c) report `cond` for sample-effect targets (IHDP-type) and boot refit +
allowance otherwise, if (a) confirms the variance.
