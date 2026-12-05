# Fed-GenMatch normaliser in our pipeline: diagonal vs S_t vs full covariance (design fixed 2026-11-24, before the run)

## Question

The user, 2026-11-24: does the normaliser S in the distance
d(i, j) = (x_i − x_j)ᵀ S^{−1/2} W S^{−1/2} (x_i − x_j) matter, holding everything else
the same?
- Bret's draft uses S_t (the treated covariance), which keeps correlations but is
  singular whenever a covariate combination is constant among the treated (one-hot
  sets, rare flags, d ≥ n_t).
- R's GenMatch and our pipeline use a diagonal, which only rescales.
- Bret (2026-11-24) worries that dropping correlations loses part of genetic matching's
  benefit.

N15 tested four normalisers in Bret's pipeline (1:1 without replacement, all covariates,
IST only) and found no difference. This tests them in **our** pipeline, on ACIC (many
correlated and one-hot covariates), IST and IHDP.

## Arms (one change each: `sigma`)

The pipeline is the phase-2 search arm `fgms_sel`: 4 matches with replacement, strict
outcome LASSO with the all-X fallback, fixed pooled SMD denominator, GA, bias adjustment
with `binned_t` (primary estimand `FedGM-BA@binned_t`). Estimands FedGM and FedMaha
(w = 1, no search). The normaliser is computed on the matching variables (the selected
covariates).

| Arm | `sigma` | S | Correlations | Extra control data |
|---|---|---|---|---|
| `nm_pdiag` (baseline) | `pooled_diag` | diag of (s_t² + s_c²)/2 before matching | no | none beyond the pooled (n, Σx, Σx²) the denominator needs |
| `nm_traw` (Bret) | `treated_raw` | S_t; pseudo-inverse when singular (directions with no treated variation drop out of the distance) | yes | none: treated rows are shareable |
| `nm_tshrunk` | `treated_shrunk` | S_t's correlations shrunk toward I (Ledoit–Wolf), floored treated variances | partly | none |
| `nm_pwithin` (full) | `pooled_within` | ((n_t − 1)S_t + (n_c − 1)S_c)/(n − 2) | yes | each site's Σxxᵀ (d(d+1)/2 numbers) |

- **Same seeds:** every arm uses the same dataset seed (`same_seed`), so the same
  selection and the same GA start.
- **Reproduction check:** `nm_pdiag` is a rerun of phase 2's `fgms_sel` (both on
  Narval), so its estimates must equal those stored in `results/prog_e2e_*_search`.
- **Data:**
  - ACIC reps 30–49 (1,540) and IST `single_arm` / `single_arm_nt50` reps 350–449
    (Narval);
  - IHDP reps 0–99 (local; its baseline is compared with the local phase-2 run).

## Tests (each arm vs `nm_pdiag`; z < 0 = the arm is lower)

- **Accuracy:** `FedGM-BA@binned_t`.
  - ACIC: log RMSE ratio over the 77 settings (primary), plus per-setting RMSE and
    relative MSE as in phase 2.
  - IST, IHDP: paired squared-error z.
  - Also FedMaha-BA@`bt` (w = 1): G4 found the normaliser mattered without the search.
- **Diagnostics:** share of continuous covariates with VR outside [0.5, 2], max and
  mean KS, max |SMD| (pooled denominator).
- **Also reported:** search rounds, and S_t's rank (`sigma_rank`) relative to the number
  of matching variables.

**Decision rule, fixed now:**
- An alternative replaces `pooled_diag` only if:
  - ACIC log-ratio z < −2;
  - no z > +2 against it on IST or IHDP; and
  - for `pooled_within`, whose Σxxᵀ release has a privacy cost, ACIC z < −3.
- A tie keeps `pooled_diag`: it is the cheapest, the scale-only choice (one weight per
  covariate stays interpretable), and invertible by construction.
- **Multiplicity:** 3 alternatives × 4 scenarios × 2 estimands = 24 accuracy tests; 1–2
  with |z| > 2 by chance.

**Expectations:**
- **Accuracy:** a tie for the search (N15: |z| ≤ 1 in Bret's pipeline). At w = 1, S_t
  may be worse, as G4 found at 235 treated.
- **Singularity:** S_t is rank-deficient on ACIC and IHDP whenever the selection keeps a
  covariate that is constant among the treated.
- **Balance:** the full-covariance arms balance correlated covariates no better on the
  marginal diagnostics, which do not measure joint balance.

Configs: `experiments/configs/fedgm_normaliser_{acic,ist,ihdp}.py` (via
`prog_e2e_common.normaliser_configs`); out `results/fedgm_normaliser_{acic,ist,ihdp}`;
tests `experiments/compare_fedgm_normaliser.py`.

**Amendment (2026-11-24, before ACIC/IST were submitted).** IHDP rep 87 selected one
covariate. `np.cov` then returns a scalar, and the three full-matrix normalisers failed
(LinAlgError). Fixed with `np.atleast_2d` in `fedgm.normaliser`; this is a no-op for two
or more variables (test `test_normalisers_with_one_matching_variable`). No earlier run
hit it: the only error rows in earlier Fed-GenMatch runs are G7's infeasible 1:1
`fam_draft_m1` cases. IHDP rep 87 was rerun.

## Interim results (2026-11-26: IST and IHDP complete, ACIC reps 30–39 of 30–49)

`python -m experiments.compare_fedgm_normaliser` → `results/fedgm_normaliser_<fam>/tests.csv`.
Reproduction: `nm_pdiag` equals phase 2's `fgms_sel` exactly (max |Δτ| = 0) in all three
families. z > 0 = the arm is worse than `pooled_diag`.

| | pooled diag | S_t (Bret) | shrunk S_t | pooled within |
|---|---|---|---|---|
| ACIC FedGM-BA@bt (770; log-ratio z) | **0.205** | 0.213 (+3.3) | 0.213 (+3.4) | 0.212 (+2.9) |
| ACIC FedMaha-BA@bt | **0.218** | 0.224 (+4.8) | 0.224 (+5.1) | 0.222 (+3.7) |
| IST 235 treated FedGM-BA@bt | 0.025 | 0.024 (−0.7) | 0.024 (−0.4) | 0.024 (−0.3) |
| IST 50 treated | 0.048 | 0.050 (+1.4) | 0.050 (+1.3) | 0.050 (+1.0) |
| IHDP | 0.542 | 0.468 (−0.6) | 0.495 (−1.3) | 0.469 (−1.2) |

- On ACIC every correlation-keeping normaliser is worse (≈ 4% RMSE), with and without
  the search, and slightly worse on balance (max KS 0.118 vs 0.117, z +4.7; mean KS
  z +11).
- Not a singularity effect: after selection ACIC keeps a median of 8 covariates and S_t
  has full rank (median rank 8).
- IST, IHDP: ties (|z| ≤ 1.7).
- Under the rule, `pooled_diag` stays. Final after reps 40–49 (Narval job 10665169).

## Final results (2026-12-02: ACIC complete, 1,540 datasets)

Narval job 10665169 finished all of reps 40–49. Reproduction of `fgms_sel`: exact in all
three families (max |Δτ| = 0). ACIC: z of the log RMSE ratio over 77 settings (per-setting
z, relative-MSE z); z > 0 = worse than `pooled_diag`.

| ACIC (1,540) | pooled diag | S_t (Bret) | shrunk S_t | pooled within |
|---|---|---|---|---|
| FedGM-BA@bt | **0.202** | 0.209 (+4.0; +3.7, +4.7) | 0.208 (+3.5; +3.1, +4.2) | 0.207 (+2.6; +2.9, +3.5) |
| FedMaha-BA@bt | **0.213** | 0.218 (+5.8; +6.0, +5.8) | 0.218 (+5.7; +5.8, +5.9) | 0.216 (+4.6; +4.3, +5.4) |

- **Decision (rule fixed 2026-11-24): `pooled_diag` stays.** No alternative has ACIC z < −2;
  all three are worse on ACIC (z +2.6 to +5.8), with and without the search, by 2–3% RMSE.
  The interim (770 datasets) is confirmed.
- Balance agrees: the full-covariance normalisers have higher max and mean KS on ACIC
  (z +5 to +20) and, without the search, higher max |SMD| (0.240 vs 0.233, z +10).
- S_t keeps full rank after selection (median rank 8 of 8 matching variables), so this is
  not a singularity effect.
- IST and IHDP (unchanged from the interim): ties, |z| ≤ 1.7 in all 16 tests.
