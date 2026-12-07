# Fed-GenMatch with covariate selection and a prognostic score (design, fixed 2026-11-21 before the run)

Origin: Prof. Chen's suggestions (2026-11-20). (1) Select the important covariates before
optimizing the weights, instead of balancing all of them. (2) Use a distributional
objective such as Wasserstein instead of max |SMD|. (3) A link to DSM through the
prognostic score. This experiment covers (1) and (3). Objective swaps (2) come later, on
the best arm only.

Question: does matching on fewer covariates and/or on m̂0 (FedDSM's cross-fitted
prognostic score) improve Fed-GenMatch's accuracy? Accuracy comes first. The federated
protocol and its privacy are worked out only for an arm that helps.

## Arms (`src/estimators/fedgm_select.py`, config `experiments/configs/fedgm_select.py`)

All arms: the draft's design otherwise (S_t normaliser of the matching variables, max
|SMD| objective over them, GA defaults, 1:1 without replacement, ATT, no bias
adjustment). Each gives FedGM (searched w) and FedMaha (w = 1).

| Config | Selection | LASSO penalty | m̂0 added |
|---|---|---|---|
| `fgs_all_prog` | none (all 31) | — | yes |
| `fgs_double_min` | double | CV minimum | no |
| `fgs_double_min_prog` | double | CV minimum | yes |
| `fgs_double_1se_prog` | double | one-SE rule | yes |
| `fgs_outcome_1se_prog` | outcome only | one-SE rule | yes |

- Outcome LASSO: linear, Y on X among the controls (Y = real 6-month death; binary,
  squared error), standardized, 5-fold CV.
- Treatment LASSO: L1 logistic, W on X, all units, 5-fold stratified CV, log loss.
- Double selection = the union (Belloni, Chernozhukov & Hansen; check the reference
  before citing).
- m̂0: FedDSM's prespecified quadratic model on all covariates (not only the selected
  ones), cross-fitted over 5 site-wise folds, controls only; treated get the full fit.
- Selection uses every control's outcome once (not cross-fitted): one discrete choice, as
  FedDSM's `score="tuned"`.
- Run centrally. Without noise, the federated version gives the same matches.

## Data and comparison

- IST `single_arm` (≈ 235 treated) and `single_arm_nt50`, reps 0–99, from
  `experiments/configs/fedgm_ablation.py`: the same datasets as G1.
- **Baseline:** the ablation's `fedgm_treated_raw` (all covariates, no m̂0).
- **Reference:** `feddsm_x`.
- Rows pair by (scenario, rep). Each arm has its own GA seed (`config_seed`), so the
  pairing is over datasets, not seeds.
- Semi-synthetic design: real Y(0), simulated treatment and effect, exact truth
  (`docs/ist_design.md`). The selection models learn the real covariate–death relation.

## Reading rule (fixed now)

- Primary: RMSE of FedGM per arm vs the baseline, paired by rep. z = mean paired
  difference in squared error / its SE (the G1 rule). |z| > 2 means a difference.
- Secondary: bias, max |SMD| over all 31 covariates, number selected, runtime; FedMaha
  per arm (does m̂0 help without the search?); the gap to FedDSM.
- Expectations, written down so the result can contradict them:
  - the m̂0 arms improve RMSE;
  - selection without m̂0 changes little (the CV-minimum LASSO keeps most covariates:
    26 of 31 on dataset 0);
  - outcome-only selection leaves the unselected treatment predictors unbalanced, and if
    one of them is a confounder, bias.
- Not tested here: ACIC (next, if an arm helps), objective swaps, federation, privacy.

## Part 2 (fixed 2026-11-21, before its run): the two corrections to the draft

These follow the user's notes to Bret on eq. 6 and eq. 11 (findings_fedgm G4).
- **Objective denominator.** `smd_den="pooled"`: |SMD| = |mean_t − mean_matched| /
  sqrt((s_t² + s_c²)/2), with both variances taken before matching (s_c² over all
  controls). It is fixed, so the search cannot lower |SMD| by raising the matched
  controls' variance, and it equals the denominator of the reported `max_smd`.
  - Federated: each control site sends (n, Σx, Σx²) over all its controls once, securely
    aggregated (`fedgm.pooled_sd_federated`).
  - Privacy: marginal sums only. There are no cross-products, so D2's reconstruction
    does not apply. The predicted membership AUROC is ≈ 0.54 when pooled over IST's
    sites.
- **Normaliser.** `sigma="pooled_diag"`: diag of the same pooled variances. Each weight
  then belongs to one covariate (as in R's GenMatch, which scales by the full-sample SD).
  It needs no matrix inverse, so it cannot be singular. It sends no cross-products. It
  reuses the release above.

| Config | Matching variables | sigma | smd_den | Paired with |
|---|---|---|---|---|
| `fgs_fix_all` | all 31 | pooled_diag | pooled | `fedgm_treated_raw` (ablation) |
| `fgs_den_all` | all 31 | treated_raw | pooled | `fedgm_treated_raw` (the denominator alone) |
| `fgs_all_prog_fix` and the four other arms `*_fix` | as the Part 1 arm | pooled_diag | pooled | the same arm in Part 1 |

The normaliser alone is N15's `diag` arm (treated SD, not pooled): no accuracy difference
from S_t. Reading rule as Part 1 (paired squared-error z, |z| > 2). Secondary:
`max_smd` over all 31 covariates, and evaluations per search (`n_evals`: the federated
round count). Rows: `results/fedgm_select_fix` (Part 1: `results/fedgm_select`).

## Results
- Part 1: `docs/findings_fedgm.md` G3 (no arm differs from the baseline at |z| > 2).
- Part 2: G4 (balance improves, RMSE does not; the search runs ≈ 1.8× longer). Summary script: `experiments/compare_fedgm_select.py` →
  `results/fedgm_select{,_fix}/paired.csv`.

## Part III (fixed 2026-11-27, before its run): selection on the treated outcomes

**Why.** The outcome LASSO among the controls releases summed cross-products of all
covariates and the outcome over the controls, the kind of release that DP could not
protect (docs/prognostic_privacy.md, N22) and that no protection covers today. Under the
single-arm assumption the treated rows are shareable, so a LASSO of Y on X among the
**treated** costs no privacy. It targets Y(1)'s predictors, not Y(0)'s; they overlap when
the effect is not driven by other covariates.

**Arms** (equal weights, no search; only the selection changes; same dataset seed):
- `sel_c`: strict outcome LASSO among the controls (1-SE), all-X fallback (= `fgm_sel`);
- `sel_t`: the same LASSO among the treated (`select="outcome_treated"`), all-X fallback.
- `sel_t_min`: the treated LASSO with the minimum-CV-loss penalty (added after a
  3-dataset IHDP smoke test, before the full run: with 139 treated the 1-SE treated
  LASSO selected nothing on all three, so `sel_t` fell back to all covariates).
  Secondary; the reading rule applies to `sel_t` and `sel_t_min` separately.

Both: pooled diagonal normaliser, 4 matches with replacement, bias adjustment with
`binned_t`; estimand `FedMaha-BA@binned_t` (primary). Both arms in one run, so they
pair on the same machine.

**Data.** ACIC reps 30–49 (1,540), IST reps 350–449 (both cohorts), IHDP reps 0–99.

**Reading rule.** ACIC: log RMSE ratio over the 77 settings; IST, IHDP: paired squared
errors. Treated-outcome selection is adopted (it removes a release) if it is not worse
than control selection on any family (z ≤ 2) and the ACIC RMSE ratio is ≤ 1.02.
Otherwise report the accuracy cost of removing the release. Also: number selected,
overlap of the two sets (Jaccard), share of datasets with an empty selection.

Configs `experiments/configs/fedgm_seltreated_<fam>.py`; out `results/fedgm_seltreated_<fam>`.

### Part III results (2026-11-27; ACIC 1,540, IST 200, IHDP 100 datasets, all local)

RMSE of `FedMaha-BA@binned_t`; z > 0 = the treated selection is worse. "Empty" = the
treated LASSO selected nothing, so the arm fell back to all covariates.

| Family | sel_c RMSE | sel_t: RMSE, z (ratio) | sel_t_min: RMSE, z (ratio) | Selected (c / t / t_min), median | Empty (t / t_min) |
|---|---|---|---|---|---|
| ACIC (77 settings) | 0.213 | 0.227, +1.6 (1.051) | 0.228, +2.1 (1.062) | 8 / 8 / 32 | 6% / 0.3% |
| IST 235 treated | 0.0239 | 0.0276, +0.7 | 0.0289, **+2.3** | 10 / all (31) / 7 | 92% / 10% |
| IST 50 treated | 0.0480 | 0.0567, +1.2 | 0.0643, **+2.4** | 11 / all (31) / all (31) | 97% / 60% |
| IHDP | 0.359 | 0.474, +1.5 | 0.378, +0.2 | 11 / all (25) / 9 | 68% / 16% |

Median Jaccard overlap with the control selection: 0.20–0.36 in every family.

- **Neither arm is adopted.** `sel_t` fails the ACIC limit (ratio 1.051 > 1.02);
  `sel_t_min` fails it too (1.062, z +2.1) and is worse on both IST cohorts (z > 2).
- **Cost of removing the control-side release with the best treated arm (`sel_t`): about
  5% RMSE on ACIC.** On IST and IHDP `sel_t` is not significantly worse, but its point
  estimates are 15–32% higher, mostly because the treated LASSO selects nothing and the
  arm falls back to all covariates (92–97% of IST, 68% of IHDP datasets).
- The two selections share a third of their covariates or less, so the treated outcome's
  predictors are a poor proxy for the untreated outcome's here.
- Control selection stays. Its release (control cross-products) remains unprotected
  (docs/prognostic_privacy.md, DP step 1).

## Part IV (fixed 2026-12-04, before its run): double selection and the outcome-adaptive LASSO in the current pipeline

**Why.** The outcome LASSO can drop a confounder that predicts treatment strongly and the
outcome weakly. Double selection (union with a treatment LASSO) targets that. It was only
run on IST, in an earlier pipeline (G3). The outcome-adaptive LASSO was run on ACIC with an
earlier bias adjustment (G7). Neither was run with `binned_t`.

**Arms** (equal weights, no search; only the selection changes; same dataset seed):
- `ds_out`: outcome LASSO among the controls, 1-SE (current; the reference);
- `ds_double`: union of `ds_out`'s LASSO and an L1-logistic LASSO of W on X, both 1-SE;
- `ds_oal`: the outcome-adaptive LASSO's covariates (Shortreed & Ertefaie 2017).

All: all-X fallback, pooled diagonal normaliser, 4 matches with replacement, `binned_t`.

**Data.** ACIC reps 30–49 (1,540; Narval), IST reps 350–449 (both cohorts) and IHDP reps
0–99 (local). All arms of a dataset run on the same machine.

**Reading rule.** Primary: RMSE of `FedMaha-BA@binned_t` vs `ds_out` (ACIC: log RMSE ratio
over the 77 settings; IST, IHDP: paired squared errors). An arm replaces the outcome LASSO
only if ACIC z < −2 and no family has z > 2: both need more communication (an iterative
treatment model across sites). 2 arms × 4 scenarios = 8 tests. Secondary: the same without
the bias adjustment, number selected, max |SMD|.

**Expectations:** double selection keeps many more covariates (including instruments) and is
no better with the bias adjustment; it may help without it. The outcome-adaptive LASSO ties.

Configs `experiments/configs/fedgm_doublesel_<fam>.py`; out `results/fedgm_doublesel_<fam>`.

### Part IV results (2026-12-04; ACIC 1,540 on Narval; IST 200 and IHDP 100 local)

RMSE of `FedMaha-BA@binned_t`; z > 0 = worse than the outcome LASSO. Selected = median.

| Arm | ACIC (ratio, z) | IST 235 | IST 50 | IHDP | Selected on ACIC |
|---|---|---|---|---|---|
| outcome LASSO (current) | 0.2129 | 0.0239 | 0.0480 | 0.359 | 8 |
| double selection | 0.2226 (1.042, +1.5) | 0.0230 (−0.8) | 0.0510 (+1.3) | 0.367 (+0.3) | 28 |
| outcome-adaptive LASSO | 0.2240 (1.043, +1.3) | 0.0253 (+1.4) | 0.0498 (+1.0) | 0.409 (+0.7) | 22 |

- **Neither replaces the outcome LASSO** (the rule needs ACIC z < −2).
- Both balance better (ACIC max |SMD| 0.17 and 0.20 vs 0.23) without being more accurate.
- Without the bias adjustment both are far worse on ACIC (ratios 1.39 and 1.31, z > 13), against
  the expectation that double selection might help there: matching on more covariates gives
  worse matches on the ones that drive the outcome.

## Part V (fixed 2026-12-06, before its run): keeping treatment-side confounders

**Why.** On LaLonde (G36) the outcome LASSO keeps education, re74, re75 and drops age, black and married,
which differ strongly between the NSW treated and PSID-1 controls (raw |SMD| 1.0–1.8) but predict re78 only
weakly given earnings. After matching they stay unbalanced (|SMD| 0.8–1.3). Three cheap changes:

- **(a) `un_smd05`:** the outcome LASSO's set ∪ every covariate with raw |SMD| > 0.5 (pooled SD of the
  unmatched sample). No extra communication: the control means come from the sums the pooled SD already uses.
  Risk: it also keeps instruments (treatment-only covariates) that differ that much.
- **(c) `un_min`:** the outcome LASSO at the minimum-CV-loss penalty instead of 1-SE (no protocol change).
- **(b) LaLonde only:** the binned Wasserstein-1 objective (`w1_binned`) instead of max |SMD|, on the same 8
  covariates. Its bins are the treated deciles; with re74 / re75 zero for most treated, the lowest edge is 0,
  so the zero-share gap enters the objective (as KS does in GenMatch's fitness; D&S 2013 match on the same 8
  covariates, without u74 / u75). Target: the 1974 zero-share gap of FedGM-all (0.65 SD, max KS 0.25; G36).
  (Replaced the first plan, adding u74 / u75 as covariates, before any run.)

**Arms on the benchmarks** (as Part IV: equal weights, no search, all-X fallback, pooled diagonal normaliser,
4 matches with replacement, `binned_t`; same dataset seed; only the selection changes): `un_out` (reference,
the current 1-SE outcome LASSO), `un_smd05`, `un_min`. Data: ACIC reps 30–49 (1,540) and the 2×2 heavy-tail
data reps 0–99 (400) on Narval; IST reps 350–449 (both cohorts) and IHDP reps 0–99 on the Mac. All arms of a
dataset run on one machine. Configs `experiments/configs/fedgm_union_<fam>.py`, out `results/fedgm_union_<fam>`.
Logged: number selected, number added by the union, max |SMD| over all covariates.

**Instrument retention** (known roles): `experiments/checks/selection_roles.py union`, G22's design (40
covariates: 4 strong confounders, 4 weak confounders = strong on treatment and weak on outcome, 4 outcome-only,
4 instruments, 24 noise; ρ ∈ {0, 0.5}; 235 or 50 treated; 100 datasets each) with arms ours, min loss, and
ours ∪ |SMD| > 0.5. Share of each role kept, RMSE with and without the correction.

**LaLonde** (`experiments/checks/lalonde_selection.py`; PSID-1 and CPS-1, random 5-site layouts, seeds 0–19;
balance measures and ATT as docs/lalonde_case.md): FedGM (full search) and FedMaha with the current selection,
(a) and (c); and (b): FedGM with the current selection and FedGM-all (all 8), each with `w1_binned`.

**Reading rule.**
1. (a) or (c) becomes the default only if all three hold:
   - on the benchmarks, RMSE of `FedMaha-BA@binned_t` is not worse in any family (paired z ≤ 2; ACIC: log RMSE
     ratio over the 77 settings, as Part IV);
   - in the roles design it keeps ≤ 10% of instruments and noise (G22's "appropriate" rule) in every setting;
   - on LaLonde it brings the median max |SMD| of FedGM over the 8 covariates to ≤ 0.25 in both pools.
   If (a) passes the first and third but not the second, it is reported as the fallback for poor overlap, with its
   instrument cost.
2. (b) closes the gap if, in both pools, FedGM-all with `w1_binned` has median |SMD| of the 1974 and 1975
   zero indicators ≤ 0.10 and max KS ≤ 0.10, with max |SMD| over the 8 covariates no worse than 0.10 above
   FedGM-all with max |SMD|. One data set: a pass supports "use w1_binned when covariates have point masses" as
   a suggested guideline, to be checked on a zero-inflated simulation before it is a recommendation (w1_binned
   was not better on heavy tails, G34, and 2–3% better on ACIC, G15).
3. Expectations: (a) fixes LaLonde's balance and keeps more weak confounders, but also keeps instruments in the
   roles design (their raw SMD under this treatment model is about 0.4–0.6), so it fails the instrument rule; on the
   benchmarks it ties. (c) changes little on LaLonde (the dropped covariates' slopes are weak given earnings).
   (b) narrows the zero-share gap; whether below 0.10 is uncertain (decile edges collapse at 0, so the zero mass
   is one bin among few).

### Part V results (2026-12-07; ACIC 1,540 and 2×2 400 on Narval; IST 200, IHDP 100, roles 400, LaLonde 40 on the Mac)

**Benchmarks** (RMSE of `FedMaha-BA@binned_t`; z > 0 = worse than the current 1-SE LASSO):

| Arm | ACIC (ratio, z) | 2×2 heavy tails | IST (both cohorts) | IHDP | Selected (ACIC median) |
|---|---|---|---|---|---|
| current (`un_out`) | 0.2271 | 0.1344 | 0.0379 | 0.359 | 8 |
| (a) ∪ \|SMD\| > 0.5 | 0.984, −1.7 | tie (never adds) | 1.001, +0.1 | tie (never adds) | 8 (adds ≥ 1 in 7% of datasets) |
| (c) min loss | 1.072, **+2.4** | 1.100, **+7.5** | 1.039, +1.1 | 1.121, +0.4 | 34 |

(The reference ACIC RMSE differs from Part IV's 0.2129 on the same reps; not investigated. All comparisons are
paired within this run.)

**Roles design** (share kept; RMSE with the correction):

| ρ, treated | arm | weak confounders | instruments | noise | RMSE (z vs ours) |
|---|---|---|---|---|---|
| 0, 235 | ours / min / union | 0.97 / 1.00 / 0.97 | 0.06 / 0.50 / 0.06 | 0.04 / 0.45 / 0.04 | 0.101 / 0.107 / 0.101 (0.0) |
| 0, 50 | | 0.97 / 1.00 / 0.98 | 0.02 / 0.47 / **0.23** | 0.04 / 0.44 / 0.04 | 0.221 / 0.227 / 0.216 (−0.8) |
| 0.5, 235 | | 0.99 / 1.00 / 1.00 | 0.05 / 0.33 / **0.59** | 0.02 / 0.32 / 0.05 | 0.100 / 0.102 / 0.110 (**+2.6**) |
| 0.5, 50 | | 1.00 / 1.00 / 1.00 | 0.09 / 0.35 / **0.73** | 0.02 / 0.29 / 0.09 | 0.195 / 0.206 / 0.192 (−0.3) |

**LaLonde** (median over 20 seeds; max |SMD| over the 8 covariates; the 1974 zero-earnings gap separately):

| Pool | Arm | FedGM max \|SMD\| (8) | zero-share 1974 (SD) | max KS | ATT ($) |
|---|---|---|---|---|---|
| PSID-1 | current | 1.32 | 0.02 | 0.47 | 2,629 |
| | (a) union (adds age, black, married, nodegree) | **0.19** | 0.62 | 0.24 | 1,350 |
| | (c) min loss (all 8 in 17 / 20 seeds) | 0.05 | 0.64 | 0.25 | 1,321 |
| | all 8, max \|SMD\| | 0.05 | 0.65 | 0.25 | 1,321 |
| | (b) all 8, w1_binned | 0.11 | 0.62 | 0.24 | 1,558 |
| CPS-1 | current | 2.10 (black) | 0.24 | 0.09 | 2,144 |
| | (a) union | **0.17** | 0.21 | 0.14 | 1,971 |
| | (c) min loss | 0.01 | 0.22 | 0.14 | 1,819 |
| | all 8, max \|SMD\| | 0.01 | 0.22 | 0.14 | 1,819 |
| | (b) all 8, w1_binned | 0.07 | **0.35** | 0.14 | 2,100 |

Reference: centralized GenMatch (D&S settings, 5 seeds) leaves the same gap: zero-share 1974 0.44 (PSID-1) and
0.30 (CPS-1), max KS 0.18 / 0.12, although its fitness contains KS tests.

**Verdicts (rule fixed before the run):**
- **(a) is not the default.** It passes the benchmarks (never worse; it rarely adds anything there) and LaLonde
  (max |SMD| 0.19 / 0.17 ≤ 0.25), but keeps 23–73% of instruments in three of four roles settings (rule ≤ 10%), and
  costs RMSE at ρ = 0.5, 235 treated (z +2.6). As fixed in the rule, it is **the documented fallback when raw
  imbalance is large (poor overlap)**, with that instrument cost stated.
- **(c) is rejected:** worse on ACIC (z +2.4) and the 2×2 (z +7.5), and keeps a third to a half of instruments and
  noise. On LaLonde it keeps all 8 covariates (expectation wrong: it does not "change little").
- **(b) does not close the zero-share gap** (0.62 PSID-1; 0.35 CPS-1, worse than max |SMD|'s 0.22); the guideline
  "use w1_binned for point masses" is not supported. The decile edges give the zero mass one bin among several, and
  max over covariates is dominated by others. Neither does GenMatch's KS fitness close it here.
