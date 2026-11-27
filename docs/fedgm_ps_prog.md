# Fed-GenMatch with a propensity score and a prognostic score (design, fixed 2026-11-21 before the run)

Origin: the user (2026-11-21), after G3/G4.
- G3 and G4 matched on covariates and m̂0 only. GenMatch's usual input (R GenMatch "X +
  PS") also includes the propensity score.
- Add a PS and compare PS models: FedDSM's, regularized QDA, and the outcome-adaptive
  LASSO.
- Compare prognostic models: FedDSM's, LASSO, and Cox.
- Assess both accuracy and runtime/rounds.
- Compare with FedDSM, which matches on exactly these two scores.

## The models

| Score | Option | What it is | Federated cost (naive protocol) |
|---|---|---|---|
| PS | `logistic` | **FedDSM's**: linear logistic on all 31 covariates, distributed Newton (exact pooled MLE), ê clipped to [1e-8, 1 − 1e-8] | 1 round per Newton iteration (22 to 100 on IST: binaries constant among the treated push coefficients to ±∞) |
| PS | `rqda` | regularized QDA: per-arm Gaussian, Ledoit–Wolf-shrunk covariances, covariates scaled by the pooled SD; log-odds quadratic in x | 1 round (controls' Σx, Σxx'); treated rows shareable |
| PS | `oal` | outcome-adaptive LASSO (Shortreed & Ertefaie 2017; check before citing), paper's λ/γ grid, wAMD criterion | ≈ 100+ function evaluations + 9 weighted-mean rounds |
| m̂0 | `quad` | **FedDSM's**: least squares of death on the basis (31 main effects, squares and products of the 3 continuous covariates: 37 columns), cross-fitted over 5 site-wise folds, controls only | 1 round of summed sufficient statistics |
| m̂0 | `lasso_logistic` | L1-logistic on the same basis; λ by 5-fold CV on all controls, then the same cross-fit | ≈ 4,700 function evaluations (CV included) |
| m̂0 | `cox_lasso` | L1 Cox (Breslow) on the same basis, time = IST's `TD` (days to death or censoring), event = death by 6 months; λ by 5-fold CV (Verweij–van Houwelingen) | ≈ 4,900 function evaluations; risk-set sums pooled across sites at each event time |

Our adaptations (documented in `src/estimators/propensity.py`):
- **OAL wAMD weights.** They use ATT weights (target = ATT); the paper uses ATE weights.
- **OAL outcome scale.** Y is divided by the outcome model's residual SD. The paper's
  penalty depends on Y's scale. On IST's binary outcome, the raw scale kept 3
  covariates and dropped the confounder "unconscious"; the residual scale keeps 9–17.
  The chosen exponent is the grid's edge (−10) on every dataset checked. That amounts
  to a threshold near 2.5 SE on the scaled outcome coefficient.
- **Cox time.** `TD` is added by `ist.load(with_time=True)` as `T0`, for controls only.
  It is NaN for the treated: their observed Y is simulated, so their real timing must
  not be visible. The rest of the frame is identical.

Before the run, on IST rep 0 (≈ 235 treated):
- **Prognostic models.** Cross-fitted AUC on the controls is 0.790 (quad), 0.793 (LASSO)
  and 0.792 (Cox). The three scores correlate 0.91–0.95 among the treated. Expect
  small differences.
- **Propensity models.** In-sample AUC is 0.80 (logistic), 0.80 (RQDA) and 0.76 (OAL).
  At 50 treated, RQDA's is 0.93: overfit with 31 dimensions and 50 treated.

## Arms (`experiments/configs/fedgm_ps_prog.py`)

Every arm:
- uses G4's corrections (pooled SD denominator, diagonal pooled normaliser);
- matches 1:1 without replacement, for the ATT;
- uses the GA defaults;
- gives FedGM (searched weights) and FedMaha (w = 1).

| Config | Matching variables | m̂0 | PS |
|---|---|---|---|
| `fpp_x_quad_none` | 31 X + m̂0 | quad | none (G3/G4's chosen arm; confirmation on fresh data) |
| `fpp_x_quad_logit` | 31 X + m̂0 + PS | quad | logistic: **centre** (FedDSM's two scores added) |
| `fpp_x_quad_rqda` | 31 X + m̂0 + PS | quad | rqda |
| `fpp_x_quad_oal` | 31 X + m̂0 + PS | quad | oal |
| `fpp_x_lasso_logit` | 31 X + m̂0 + PS | lasso_logistic | logistic |
| `fpp_x_cox_logit` | 31 X + m̂0 + PS | cox_lasso | logistic |
| `fpp_oalx_quad_logit` | OAL-selected X + m̂0 + PS | quad | logistic |
| `fpp_s_quad_logit` | m̂0 + PS only | quad | logistic (FedDSM's inputs) |
| `fpp_s_quad_rqda` | m̂0 + PS only | quad | rqda |
| `fpp_s_quad_oal` | m̂0 + PS only | quad | oal |
| `fpp_s_lasso_logit` | m̂0 + PS only | lasso_logistic | logistic |
| `fpp_s_cox_logit` | m̂0 + PS only | cox_lasso | logistic |
| `fedgm_treated_raw` | the draft (31 X, S_t, eq. 11) | — | — |
| `feddsm_x` | FedDSM (M = 4 with replacement, bias adjustment) | quad | logistic |

## Data

- IST `single_arm` (≈ 235 treated) and `single_arm_nt50`.
- **Fresh reps 100–199**, then 200–299. G3 and G4 chose the arm without PS on reps 0–99,
  so `fpp_x_quad_none` here is its out-of-sample check.
- All arms run on the same datasets.

## Reading rule (fixed now)

- Primary: paired squared-error z, as in G1/G3 (|z| > 2 = a difference).
  - PS models: `fpp_x_quad_rqda` and `fpp_x_quad_oal` vs the centre; the same within
    the scores-only family.
  - Prognostic models: `*_lasso_logit` and `*_cox_logit` vs the centre, in both families.
  - Adding the PS: the centre vs `fpp_x_quad_none`.
  - Selection: `fpp_oalx_quad_logit` vs the centre.
  - Each arm vs the draft and vs FedDSM.
- **Multiplicity.** There are about 30 primary tests, so 1–2 with |z| > 2 are expected
  by chance. A choice is made only on a difference that holds in both scenarios.
- **Runtime and rounds** for every arm:
  - median runtime;
  - `presearch_rounds` (PS, m̂0, OAL, pooled SD);
  - `n_evals` (the search);
  - the total (rounds of a naive federated protocol).
- **If nothing differs**, the cheaper model wins: FedDSM's two scores cost about 25
  rounds before the search, against about 5,000 for the penalized prognostic models.
- Secondary: bias; max |SMD| over the 31 covariates; FedMaha per arm (do the scores
  help without the search?); the scores-only vs covariates comparison (does matching
  on X add anything once both scores are in?).
- Expectations, written down so the result can contradict them:
  - adding FedDSM's PS changes little (the GA already balances X);
  - prognostic models do not differ (AUC 0.790–0.793);
  - RQDA's PS is worse at 50 treated (overfit), similar at 235;
  - the scores-only arms are close to FedDSM but behind it (1:1 matching without bias
    adjustment, against M = 4 with it).
- Not tested here: ACIC (next, with the chosen arm), objective swaps, privacy of the
  added releases.

## Result
`docs/findings_fedgm.md` G5: no PS or prognostic model differs; the cheapest
(FedDSM's) win by the rule. No arm beats the draft; FedDSM is better at 50 treated.
