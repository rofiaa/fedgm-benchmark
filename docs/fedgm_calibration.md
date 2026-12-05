# Entropy balancing: alone, and as a calibration of Fed-GenMatch's matches (design fixed 2026-12-01, before the run)

## Question

`docs/problem_statement.md`, Sections 5.4 and 6, proposes entropy balancing (Hainmueller
2012), the method behind matching-adjusted indirect comparison, as a candidate for the
single-arm design:
- the balance target is the treated means, which are shareable;
- it needs a few optimizer rounds, against thousands of search evaluations;
- it has no nearest-control step.

Entropy balancing alone is weighting, not genetic matching. This experiment asks two
questions:
- **P1 (calibration):** does calibrating Fed-GenMatch's matched controls by entropy
  balancing improve its accuracy? This keeps genetic matching.
- **P2 (replacement):** does entropy balancing of all controls do as well as matching?
  If it does, it is a strong comparator, and the case for matching must rest on something
  else.

## Arms (one config per family; all estimands from one call, so they pair exactly)

Common to all arms, the current no-search pipeline (equal weights, `fgm_sel` in
`prog_e2e_common`):
- strict outcome LASSO among controls (1-SE), with the all-X fallback;
- pooled diagonal normaliser;
- 4 matches with replacement;
- bias adjustment with the `binned_t` prognostic score (L1, cross-fitted);
- ATT, one seed per dataset (`same_seed`).

| Estimand | Control weights | Bias adjustment |
|---|---|---|
| `FedMaha-BA@binned_t` (**reference**) | matching multiplicities | yes |
| `FedMaha` | matching multiplicities | no |
| `FedMaha-EB-BA@sel@binned_t` (**P1**) | the matched controls, base weights = multiplicities, entropy-balanced to the treated means of the **selected** covariates | yes |
| `FedMaha-EB@sel` | as above | no |
| `FedMaha-EB-BA@all@binned_t` | as above, **all** covariates | yes |
| `EB-BA@all@binned_t` (**P2**) | **all** controls, uniform base, entropy-balanced to the treated means of **all** covariates | yes |
| `EB@all` | as above | no |
| `EB-BA@sel@binned_t`, `EB@sel` | all controls, selected covariates | yes / no |

**Estimator.** With control weights w (summing to 1) and the prognostic score m̂₀:
- bias-adjusted: τ̂ = mean_t(Y − m̂₀) − Σ_c w_c (Y_c − m̂₀,c);
- unadjusted: the same without m̂₀.

The adjusted entropy-balancing version is an augmented weighting estimator.

**Entropy balancing.**
- Minimize Σ_c w_c log(w_c / q_c) subject to Σ_c w_c x_c = x̄_t and Σ_c w_c = 1, through
  its dual: λ minimizes log Σ_c q_c exp(λᵀz_c).
- Here z_c = (x_c − x̄_t) / s, with s the controls' SD.
- **Solver:** Newton's method with a backtracking line search and a 1e-8 ridge on the
  Hessian.
- **Convergence:** max_j |Σ_c w_c z_cj| < 1e-6 (SD units), at most 200 iterations.
- **Columns constant among the reweighted controls are dropped.** If such a column's
  treated mean differs from the constant, exact balance is impossible: the run is flagged
  `eb_feasible=False` but still runs on the other columns.
- **Non-convergence** (the treated means outside the controls' convex hull) returns the
  last iterate's weights, flagged `eb_converged=False`.
- **These rows are scored as they are,** not dropped: that is what an analyst would get.
  The failure share is reported per arm.

**Federated cost (reported, not implemented).** Each Newton iteration needs, securely
summed over the control sites, Σ_c q_c e^{λᵀz_c} (1, z_c, z_c z_cᵀ). The estimate needs
one more round: Σ w_c Y_c and Σ w_c m̂₀,c.
- For the matched-control calibration, a site knows which of its controls were matched,
  and how often, after the matching step. It sums over those only.
- Rounds = Newton iterations + 1.

## Data
- ACIC reps 30–49 (77 settings, 1,540 datasets);
- IST `single_arm` and `single_arm_nt50`, reps 350–449;
- IHDP reps 0–99.

All local. **Reproduction check:** `FedMaha-BA@binned_t` must equal the existing `sel_c`
rows of `results/fedgm_seltreated_<fam>` exactly. A mismatch invalidates the pairing.

## Metrics and reading rule (fixed now)

**Primary:** RMSE against each dataset's ATT.
- ACIC: log RMSE ratio over the 77 settings (z, and the geometric-mean ratio).
- IST, IHDP: paired difference in squared error (z).
- z < 0 means the arm is better than the reference `FedMaha-BA@binned_t`.

**P1, calibration (`FedMaha-EB-BA@sel@binned_t` vs reference):**
- **Adopt** if ACIC z < −2 and no family worse at z > 2. It adds rounds and releases, so
  a tie is not enough.
- **Tie:** not adopted; report the cost.
- **Worse:** not adopted.

**P2, replacement (`EB-BA@all@binned_t` vs reference):**
- **"Weighting matches or beats matching"** if no family is worse at z > 2. Then entropy
  balancing becomes a required comparator in every table, and the problem statement must
  say what matching adds.
- **"Matching better"** if any family has z > 2 and none has z < −2.
- **Mixed** otherwise: report as such.

**Secondary (descriptive, no rule):**
- the no-adjustment versions;
- the `@all` calibration and the `@sel` weighting;
- max |SMD| and max KS over all covariates;
- effective control sample size, n_eff = 1 / Σ w_c²;
- failure shares;
- Newton iterations;
- runtime.

**Expectations, written so the result can contradict them:**
- P1 ties: the bias adjustment already removes most of what calibration would fix.
- P2: entropy balancing on all covariates is close to matching on IST and IHDP. On ACIC it
  is worse without the adjustment and close with it.
- Entropy balancing on all covariates fails (no exact balance) on some ACIC datasets with
  few treated.

Out: `results/fedgm_calibration_<fam>`; `python -m experiments.compare_fedgm_calibration`.

**Amendment (2026-12-02, before any result was read).**
- At the user's request, runs over an hour go to Narval. The local ACIC run was stopped
  after 1,104 of 1,540 datasets; the remaining 436 (reps 44–49) run on Narval (job
  11279352).
- Every arm comes from one call per dataset, so the pairing within a dataset is exact on
  either machine.
- The reproduction check against the local `sel_c` rows applies only to the datasets run
  locally. Narval's matches can differ by tie-breaking (`docs/fedgm_replacement.md`,
  Narval copy).

## Results (2026-12-02; ACIC 1,540 datasets: 1,104 local + 436 Narval; IST 200; IHDP 100)

**Reproduction.** The reference equals `sel_c` exactly on every locally run dataset (ACIC,
IST, IHDP: max |Δτ| = 0).
- On the 462 ACIC datasets of reps 44–49, the outer-loop selection already differs from
  the local run on 52% of them (the 1-SE LASSO choice flips with floating point on ACIC;
  0% on IST). So the reference RMSE is 0.211 here against 0.213 in the all-local run.
- Pairing *within* this run is exact: every arm comes from the same call.

RMSE against each dataset's ATT; z > 0 = worse than the reference `FedMaha-BA@binned_t`
(ACIC: log RMSE ratio over 77 settings, with the geometric-mean ratio).

| Arm | ACIC | IST 235 | IST 50 | IHDP | Rounds (median) |
|---|---|---|---|---|---|
| **Reference:** matching, equal weights, BA | 0.211 | 0.0239 | 0.0480 | 0.359 | 1 matching evaluation |
| **P1:** matched controls calibrated on the selected covariates, BA | 0.217 (1.03, **+1.8**) | 0.0239 (+0.2) | 0.0480 (−0.1) | 0.375 (+0.7) | + 3 Newton |
| **P2:** entropy balancing of all controls, all covariates, BA | 0.296 (1.29, **+5.6**) | 0.0226 (−1.0) | 0.0449 (−1.8) | 0.351 (−0.1) | 11–13 Newton (5 IHDP) |
| entropy balancing of all controls, selected covariates, BA | 0.291 (1.27, +5.1) | 0.0224 (−1.4) | 0.0444 (**−2.2**) | 0.379 (+0.3) | 12 (5 IHDP) |
| matched controls calibrated on all covariates, BA | 0.868 (2.77, +10.1) | 0.0262 (+1.7) | 0.0542 (+3.2) | 0.557 (+2.3) | 11 |
| reference without BA | 0.493 (2.37, +24.7) | 0.0248 (+1.4) | 0.0480 (0.0) | 0.800 (+1.8) | — |
| entropy balancing, all covariates, without BA | 0.656 (2.82, +21.7) | 0.0246 (+0.4) | 0.0461 (−1.0) | 0.519 (+1.2) | — |

**Failures (no exact balance) on ACIC:**
- entropy balancing on all covariates: 24% not converged, 27% with a covariate constant
  among the controls but not among the treated;
- calibration on all covariates: 41% / 41%;
- on the selected covariates: 1–2%.
- On IST and IHDP: 0% except the all-covariate calibration (8–24% on IST).

**Under the rule:**
- **P1: tie, not adopted.** Calibrating the matched controls changes nothing detectable
  (ACIC +1.8, others |z| ≤ 0.7) and adds 3 rounds that release weighted sums over the
  matched controls. This was the expectation.
- **P2: matching better.** Entropy balancing of all controls is clearly worse on ACIC
  (29% higher RMSE, z +5.6, better in only 17 of 77 settings). It ties on IST and IHDP,
  where it points the other way (IST 50 treated −1.8). On ACIC its failures come from
  exact balance being impossible or unstable on 79 covariates with few treated.

**Other observations (descriptive):**
- **Bias adjustment matters most for weighting and matching alike on ACIC** (2.4–2.8×
  higher RMSE without it).
- **On IST with 50 treated, entropy balancing on the selected covariates is better than
  matching** (0.0444 vs 0.0480, z −2.2). This is 1 of about 30 secondary tests, so it
  could be chance; it has no ACIC support (+5.1).
- **Exact balance does not mean accuracy:** entropy balancing's max |SMD| is 0.00–0.02
  against 0.23 for matching on ACIC, yet its RMSE is 29% higher.

**Implications:**
- Genetic matching keeps an accuracy case over entropy balancing on the benchmark that
  has many covariates and heterogeneous settings (ACIC). That case is the one Bret's
  draft argues (long-tailed, high-dimensional data).
- On small, mostly binary data (IST) the two tie.
- Entropy balancing stays a required comparator: few rounds, and no nearest-control step.

