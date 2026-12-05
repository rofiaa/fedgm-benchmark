# Fed-GenMatch: which balance objective should the search minimize? (design fixed 2026-12-02, before the run)

## Question

Prof. Chen's suggestion (2026-11-20, item 2): a distributional objective such as
Wasserstein instead of max |SMD|. The user asked (2026-12-02) whether another objective
would lower the RMSE.

**The theory behind the arms.** The bias of matching for the ATT is the mean, over the
treated, of μ₀(xᵢ) − (1/M) Σ_{j∈J(i)} μ₀(xⱼ). It depends on the covariates only through μ₀.
- Mean balance removes it only for linear μ₀.
- Wasserstein-1 bounds it for Lipschitz μ₀.
- MMD bounds it for μ₀ in the kernel's function space.
- An outcome-weighted mean imbalance Σ |bⱼ| |Δmeanⱼ| bounds the bias of a linear outcome
  model with slopes bⱼ.

**Our evidence so far** (docs/problem_statement.md and G13): balance gains have not
tracked RMSE, while outcome-informed changes have:
- selection: 12%;
- bias adjustment: 2.3×;
- a better prognostic score: 0.243 → 0.202.

## Arms (only the objective changes; same dataset seed, same selection, same GA)

Pipeline `fgms_sel`:
- strict outcome LASSO among controls (1-SE), all-X fallback;
- pooled diagonal normaliser;
- 4 matches with replacement;
- GA with 100 per generation, at most 100 generations, stop after 10 without improvement;
- bias adjustment with `binned_t`; ATT.

All objectives are computed over the matching (selected) covariates, with matched controls
counted with multiplicity; sⱼ is the pooled pre-matching SD.

| Config | Objective minimized by the search | Federated cost per evaluation |
|---|---|---|
| `ob_max` (O0, current) | max_j \|Δmeanⱼ\| / sⱼ | matched controls' Σx |
| `ob_mean` (O1) | mean_j \|Δmeanⱼ\| / sⱼ | the same |
| `ob_wsmd` (O2) | Σ_j \|bⱼ\| \|Δmeanⱼ\|, bⱼ = the selection LASSO's slope per unit of xⱼ (its standardized coefficient / the controls' SD) | the same (the slopes come from the selection fit) |
| `ob_w1` (O3) | max_j W1ⱼ / sⱼ, W1ⱼ = Σ_k \|F_t(e_k) − F_m(e_k)\| (e_{k+1} − e_k) on the treated deciles e (incl. min and max); for a binary covariate this equals \|Δmean\| | matched controls' counts below each treated cut point (aggregated) |
| `ob_mmd` (O4) | squared Gaussian-kernel MMD between the treated and the matched controls, approximated by 256 random Fourier features on x / s, bandwidth = median pairwise distance among the treated (≤ 500 sampled) | centralized reference: the features' sums would be a large release |
| `FedLW` (O5, in `ob_max`'s call) | **no search**: distance weights wⱼ = (bⱼ sⱼ)², i.e. a mismatch counts by its predicted effect on the outcome (Model-to-Match-style, our adaptation) | none |

- **All-X fallback** (empty selection): bⱼ = 1/sⱼ, so O2 becomes the sum of |SMD| and O5
  becomes equal weights.
- `ob_max` also gives `FedMaha` (equal weights) as a second reference.
- The random Fourier features use their own generator, seeded from the dataset seed, so
  the GA's random stream is the same in every arm.

## Data (all on Narval: every arm runs a search; one task per dataset runs all arms)
- ACIC reps 30–49 (1,540);
- IST `single_arm`, `single_arm_nt50` reps 350–449;
- IHDP reps 0–99.

**Reproduction check:** `ob_max` FedGM-BA@binned_t must equal the Narval phase-2
`fgms_sel` (`results/prog_e2e_acic_search`, `prog_e2e_ist_search`, `prog_e2e_ihdp_search`)
exactly, where those ran on Narval.

## Metrics and reading rule (fixed now)

**Primary:** RMSE of `FedGM-BA@binned_t` (O5: `FedLW-BA@binned_t`), each arm vs `ob_max`.
- ACIC: log RMSE ratio over the 77 settings (z, geometric-mean ratio).
- IST, IHDP: paired difference in squared error (z).
- z < 0 means the arm is better.

**An objective replaces max |SMD| only if:**
- its ACIC z < −2;
- no family has z > 2 against it; and
- for O4 (MMD), which has no cheap federated form, ACIC z < −3 (its privacy and
  communication cost must be earned).

**O5 (no search)** is "as good as the search" if no family has z > 2 against `ob_max`. That
would remove all search rounds.

**Multiplicity:** 5 arms × 4 scenarios = 20 primary tests; 1 with |z| > 2 by chance is
expected.

**Secondary:** the same without the bias adjustment; max |SMD| and max/mean KS over all
covariates; control effective sample size; evaluations; runtime.

**Expectations, written so the result can contradict them:**
- O1 and O3 tie with O0.
- O2 is the most likely to help on ACIC.
- O4 helps on ACIC only without the bias adjustment.
- O5 is within 5% of the search on ACIC and ties elsewhere.

Out: `results/fedgm_objswap_<fam>`; `python -m experiments.compare_fedgm_objswap`.

## Results (2026-12-02; ACIC 1,539 datasets, IST 200, IHDP 100; all on Narval)

**Reproduction.**
- `ob_max` equals phase 2's `fgms_sel` exactly on ACIC (1,539 datasets) and IST (200).
- IHDP differs (5% identical): phase 2's IHDP run was local, and matching ties break
  differently across machines (`docs/fedgm_replacement.md`). Pairing within this run is
  exact, because every arm comes from one task per dataset with the same selection and GA
  stream.
- ACIC `acic13` rep 32 has no bias-adjusted row in any arm, as in phase 2. It is excluded
  from the adjusted comparison.

RMSE of `FedGM-BA@binned_t` (O5: `FedLW-BA@binned_t`). z < 0 = better than `ob_max`.
ACIC shows the geometric-mean ratio over the 77 settings and the number of settings where
the arm is better.

| Arm | ACIC | IST 235 | IST 50 | IHDP | Evaluations (ACIC median) |
|---|---|---|---|---|---|
| O0 max \|SMD\| (reference) | 0.2024 | 0.0245 | 0.0483 | 0.547 | 5,200 |
| O1 mean \|SMD\| | 0.2080 (1.028, **+3.0**, 27/77) | 0.0239 (−1.0) | 0.0498 (+0.7) | 0.417 (−1.4) | 5,300 |
| O2 outcome-weighted SMD | 0.1998 (0.980, **−2.0**, 50/77) | 0.0229 (**−2.4**) | 0.0472 (−0.8) | 0.485 (−1.0) | 4,900 |
| O3 binned Wasserstein-1 | 0.1967 (0.970, **−2.7**, 53/77) | 0.0242 (−0.5) | 0.0510 (+1.4) | 0.420 (−1.6) | 5,800 |
| O4 MMD | 0.1969 (0.971, **−3.4**, 49/77) | 0.0244 (−0.2) | 0.0488 (+0.4) | 0.475 (−1.5) | 6,500 |
| O5 LASSO-weighted distance, **no search** | **0.1960** (0.968, −1.9, 50/77) | 0.0237 (−1.2) | 0.0466 (−1.0) | 0.422 (−1.1) | 1 |
| equal weights, no search (`FedMaha`) | 0.2130 (1.061, **+4.1**, 22/77) | 0.0238 (−0.9) | 0.0480 (−0.2) | 0.359 (−1.3) | 1 |

**Head-to-head among the winners** (ACIC, secondary, not in the rule): O2, O3, O4 and O5
tie each other (ratios 0.988–1.001, all |z| < 0.8).

**Without the bias adjustment (secondary):** the same order, with larger gaps on ACIC
(RMSE 0.403 for O0). O2, O3, O4 and O5 are 10% lower (z −4.1 to −7.1); O1 ties (+1.2);
equal weights are 26% higher (+9.5).

**Balance does not predict accuracy.** On ACIC, O5 has the worst balance of all arms
(max |SMD| 0.251 vs 0.215 for O0, max KS 0.138 vs 0.119) and the lowest RMSE. O1 balances
as well as O0 and is worse.

**Runtime** (ACIC median per dataset, all arms in one task): O2 484 s, O0 528 s, O1 540 s,
O3 542 s, O4 613 s; O5 runs no search.

**Under the rule fixed before the run:**
- **O1 (mean |SMD|): not adopted.** Worse on ACIC (z +3.0).
- **O2 (outcome-weighted SMD): qualifies,** barely (ACIC z −2.04). No family is worse
  against it. It has the same federated release as max |SMD|, plus the LASSO slopes.
- **O3 (binned Wasserstein-1): qualifies** (ACIC −2.7; worst elsewhere +1.4 at IST
  50 treated). It needs 10 aggregated counts per covariate per evaluation instead of one
  sum.
- **O4 (MMD): qualifies** at the stricter bar (ACIC −3.4 < −3). It has no cheap federated
  form.
- **O5 (no search): "as good as the search".** No family is worse against it; it is
  nominally the best on ACIC (3% lower, z −1.9). This removes every search round.
- **Multiplicity:** 20 primary tests. The three qualifying ACIC results point the same way
  and are matched by the no-adjustment results, so chance is an unlikely explanation for
  the direction. The sizes are small: 2–3% with the bias adjustment.
- The rule does not rank several qualifying objectives. They tie each other, so the choice
  goes to cost (see below) and is for the supervisors.

**Expectations vs results:**
- O1 was expected to tie; it is worse.
- O3 was expected to tie; it is better.
- O2 helps, as expected, but less than O3 and O4.
- O4 was expected to help only without the bias adjustment; it helps with it too.
- O5 was expected within 5% of the search; it is 3% better.

**Interpretation.**
- Max |SMD| is not the best target. Objectives that weigh covariates by their effect on
  the outcome (O2, O5), or that look beyond means (O3, O4), lower RMSE by 2–3% after the
  bias adjustment and by 10% without it.
- The simplest of them, O5, needs no search at all: a fixed distance that weights each
  covariate by its squared LASSO slope (in SD units) matches as well as any search.
- This is consistent with the bias formula. What matters is the imbalance in μ₀, and the
  LASSO slopes are an estimate of μ₀'s linear part.

**Privacy and cost of the candidates:**

| Candidate | Search rounds | Released per evaluation | Extra release |
|---|---|---|---|
| O0 (current) | ≈ 50 (5,200 evaluations) | matched controls' Σx | — |
| O2 | ≈ 50 | the same | LASSO slopes (to the party scoring the objective) |
| O3 | ≈ 50 | counts below 10 cut points per covariate | — |
| O4 | ≈ 50 | 256 random-feature sums | — |
| O5 | **0** | — | LASSO slopes (to the sites computing distances) |

- The selection step already fits this LASSO across sites. O2 and O5 additionally
  disclose its coefficients, not only which covariates were kept.
- **Evidence on releasing coefficients** (`docs/prognostic_privacy.md`, E5): for the bias
  adjustment's ridge model, a coefficients-only release gave membership-inference AUROC
  0.51–0.57, against 0.999 on ACIC for the full sums.
- That result is for a different model (ridge, not LASSO). A check on the LASSO slopes
  themselves has not been run (open).
- **Is O5 still genetic matching?** No: no genetic search runs. It is outcome-model-weighted
  Mahalanobis matching (Model-to-Match-style). For the grant's Fed-GenMatch, O5 can serve as
  the search's initial population or as the no-search comparator; O2 or O3 keep the GA.
