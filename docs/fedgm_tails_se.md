# Heavy tails and standard errors in the current pipeline (exploratory check, fixed 2026-12-04, before the run)

## Questions (from a proposed "heavy-tail-aware" pipeline)

1. Does the current no-search pipeline fail on long-tailed covariates? N20 tested only the
   draft (1:1 matching, no bias adjustment).
2. Does the proposed scaling help: each continuous covariate mapped to normal scores of the
   **treated** patients' distribution (no control data needed)?
3. Which variance formula gives valid 95% intervals?

## Arms

Pipeline `fgms_sel` without the search: equal weights (`eq`) and LASSO-slope weights (`lw`,
G15), 4 matches with replacement, `binned_t` adjustment; on raw covariates and on the normal
scores (`ns`, clipped at 1/(2 n_t); binary columns unchanged; every step uses them). Also the
outcome model alone (`reg`, G16).

## Variance formulas (K = times a control is used, M = 4, r = Y − m̂0)

- `prop`, as proposed: Σ_t (τ̂_i − τ̂)² + Σ_c (K/M)² σ̂₀², σ̂₀² from Y over 4 nearest controls.
- `pop`: the same with K(K − 1)/M² in the control term, σ̂² from r. From memory this is
  Abadie & Imbens (2006) for the population ATT; to be verified.
- `cond`: Σ_t σ̂₁² + Σ_c (K/M)² σ̂₀², σ̂² from r over 4 nearest units of the same arm. Targets the
  effect in the treated patients at hand, which is what our benchmarks' truth is.

All divided by n_t². None accounts for the LASSO selection or the estimated m̂0.

## Data

Long-tailed simulation, 5 scenarios × 100 (the datasets of N20); IST reps 350–449 (two
cohorts); IHDP 0–99; ACIC reps 30–34 (385).

## Reading rule

- **Scaling:** `ns` helps if its paired squared error beats raw at z < −2 in at least 2 of the 4
  long-tailed scenarios, with no z > 2 anywhere else.
- **Standard error:** usable if coverage is 92–98% in every family. Report the rest as failures.

`python -m experiments.checks.tails_se`; out `results/checks/tails_se/`.

## Results (2026-12-04; `results/checks/tails_se/`)

**1. Scaling by the treated patients' normal scores does not help (no search).** z of the paired squared
error against raw covariates, z > 0 = worse:

| | lognormal latent | lognormal observed | t3 latent | t3 observed |
|---|---|---|---|---|
| equal weights | +3.8 | +10.3 (RMSE 0.288 vs 0.117) | +2.8 | +8.0 |
| LASSO weights | +3.3 | +7.4 | +1.0 | +8.1 |

Neutral on the Gaussian scenario, IHDP and ACIC, and mostly on IST (LASSO weights, 50 treated: +2.1).
Under the rule it is not adopted.

**2. No standard error is usable everywhere.** 95% coverage on raw covariates, over the two weightings:

| | `prop` | `pop` | `cond` |
|---|---|---|---|
| Long-tailed scenarios | 0.92–0.99 | 0.88–0.97 | 0.84–0.95 |
| Gaussian | 0.93 | 0.89–0.91 | 0.84–0.89 |
| IST | 0.96–0.98 | 0.93–0.97 | 0.93–0.96 |
| IHDP | 0.99 | 0.98–0.99 | 0.94–0.98 |
| **ACIC** | **0.78–0.83** | 0.76–0.82 | 0.70–0.74 |

**3.** This check said the raw pipeline copes with long tails. **The later heavy-tailed ACIC data
contradict that** (`docs/fedgm_heavytail.md`).
