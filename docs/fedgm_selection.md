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
