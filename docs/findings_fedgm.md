# Findings: Fed-GenMatch (grant-funded project)

Federated genetic matching, starting from Bret Nestor's draft protocol (single-arm
setting: treated patients' data shareable, control sites send aggregates).
Code: `src/estimators/fedgm.py`, `src/privacy/fedgm_attacks.py`; centralized R GenMatch
(`src/estimators/genmatch.py`) is a shared baseline.

New entries: **G1, G2, …**, dated, newest last. Findings that concern both projects or
the shared datasets and baselines go in `docs/findings.md` (N21 onwards); FedDSM's in
`docs/findings_feddsm.md`.

## Earlier entries (in `docs/findings.md`, not moved)
- N2, N3: centralized GenMatch pilot; matching discrepancy; balance on ATE vs ATT
- N15: Fed-GenMatch normaliser ablation, IST single-arm
- N16: centralized R GenMatch vs FedDSM on IST and ACIC ATT
- N18: reconstruction from Fed-GenMatch's messages (privacy E2)
- N20: long-tailed covariates, Fed-GenMatch vs propensity weighting and FedDSM

## Design notes
- `docs/fedgm_protocol_options.md` (2026-11-19): protocol options for the federated
  derivation (local matching, secure argmin, secure aggregation, per-patient DP).

## Open runs
Fed-GenMatch on the multi-site benchmarks, ATT (`experiments/configs/fedgm_*_att.py`),
stopped 2026-11-19 and resumable: IHDP 100/100; IST observational 32/90; Khellaf DGP A
29/90; ACIC rep 0 and DGP B not started; IST real-treatment check (`ist_rct_att.py`,
config `fedgm_treated_raw`) not started.
ACIC with m = 4 (`fedgm_acic_m4.py`, G7): complete (reps 0–19), confirmation final.
Phase-2 search arms and objective ablation Parts I–III: complete (G8, G9).
Normaliser (`docs/fedgm_normaliser.md`): complete (ACIC final 2026-12-02: `pooled_diag`
stays; S_t +4.0, shrunk +3.5, pooled-within +2.6 log-ratio z). Replacement × m
(`docs/fedgm_replacement.md`, G11): IST (local and Narval copies) and IHDP complete; ACIC
not submitted.
Capped search (G14): complete. Treated-outcome selection (G12): complete.
Entropy balancing (G13): complete. Objective swap (G15, `docs/fedgm_objective_swap.md`):
complete (Narval).
Fewer rounds (G17), double selection (G18), stopping
rule (G19) and heavy tails (G20): complete (2026-12-04). Negative-control calibration (G24, G25), binned LASSO (G26), LASSO sample (G27): complete.
Group LASSO (G28): complete. Tail type × outcome shape (`docs/fedgm_tail2x2.md`, G29): complete. Confidence intervals steps 1, 1b, 2 (`docs/fedgm_ci.md`, G30, G31, G33): complete. Capped weights on the 2×2 (G32), rounds and objectives on the 2×2 (G34): complete. E7 (privacy over the whole search, G35): complete.

## G1 (2026-11-19): matching with replacement costs nothing in accuracy on IST single-arm

Question (`docs/fedgm_protocol_options.md`, experiment 1): option O1 (each site matches
locally, so a control can serve several treated units) needs matching **with
replacement**. Does that cost accuracy compared with the draft's 1:1 assignment
without replacement?

Run: `experiments/configs/fedgm_reuse.py` → `results/fedgm_reuse` (draft protocol,
treated-raw normaliser, ATT, 1 match per treated), with each control used at most 2 or
4 times, or without limit (= O1). The datasets and reference arms come from
`results/fedgm_ablation`, with reuse cap 1 = `fedgm_treated_raw`. 100 reps per scenario.
Summary: `experiments/checks/fedgm_reuse_summary.py` → `results/fedgm_reuse/paired.csv`.
z = paired squared-error difference against reuse cap 1 (> 2 = differs).

| Scenario | Reuse cap | RMSE (pp) | Bias (pp) | z vs cap 1 | Median max \|SMD\| | Distinct controls |
|---|---|---|---|---|---|---|
| single_arm (≈ 235 treated) | 1 (draft) | 3.00 | −0.11 | — | 0.093 | all |
| | 2 | 3.26 | 0.00 | 1.3 | 0.089 | 206 |
| | 4 | 3.03 | −0.12 | 0.1 | 0.088 | 202 |
| | none (O1) | 3.28 | +0.35 | 1.5 | 0.089 | 202 |
| single_arm_nt50 (50 treated) | 1 (draft) | 6.72 | −0.85 | — | 0.200 | all |
| | 2 | 7.05 | −0.79 | 0.7 | 0.200 | 48 |
| | 4 | 7.06 | −0.81 | 0.8 | 0.200 | 48 |
| | none (O1) | 6.99 | −0.95 | 0.6 | 0.200 | 48 |

FedDSM on the same datasets: RMSE 2.61 and 5.53 pp. Every Fed-GenMatch arm stays worse
than FedDSM (z 2.3–3.3), as in N15.

- **No reuse arm differs from the draft** (|z| ≤ 1.5); the RMSE differences (≤ 0.34 pp)
  are within noise. Balance on the GA's own criterion is the same or slightly better.
- Reuse is limited even without a cap: about 15% of the treated share a control with
  another treated unit at 235 treated, and 4% at 50 treated.
- The Mahalanobis arm (no GA search) gives the same answer: RMSE 3.98–4.02 against
  4.00 pp (single_arm).
- The search budgets were similar (median 3,300–3,900 evaluations at 235 treated). The
  runtimes are not comparable: the arms shared one 4-worker pool, and the uncapped arm
  uses a different code path in our simulator.
- Consequence for the protocol: the accuracy argument for keeping the draft's
  1:1 assignment without replacement does not hold here, so O1 (local matching, no
  global distance matrix) is not ruled out by accuracy. Its leak, the per-treated
  minimum distances, is still untested (experiment 2).
- Scope: one dataset family (IST single-arm), the treated-raw normaliser, 1 match per
  treated, and the ATT only. The cap-1 rows were produced by an earlier code version;
  the datasets (tau_true) match exactly, but the GA seeds differ by config name, so the
  pairing is by dataset, not by search path.

## G2 (2026-11-20): O1's minimum distances leak the controls they point to; O2 is required

Question (`docs/fedgm_protocol_options.md`, experiment 2): under O1 (each site matches
locally and sends each treated unit's minimum squared distance per evaluation), can
the coordinator rebuild controls from those n_t numbers per site and evaluation?

Attack (`src/privacy/fedgm_attacks.py`: `o1_messages`, `recover_pieces`,
`link_pieces`; test in `tests/test_privacy_fedgm.py`):
1. **Pieces.** While a treated unit's nearest control at a site stays the same, its
   message δ²(w) = Σ_ℓ w_ℓ (z_t − z_c)²_ℓ is linear in w. RANSAC over neighbouring
   evaluations recovers |z_t − z_c| per whitened coordinate. A fit counts only if it
   reproduces exactly at least 5 evaluations it was not fitted on. Without that rule,
   near-degenerate GA neighbourhoods produced false fits. The rule is blind: it uses only
   the messages and the w's.
2. **Exact rows.** A control that is nearest to two different treated units is solved by
   sign agreement on every coordinate.
3. **Magnitudes only.** For the other exposed controls, each coordinate's sign is taken
   from the population mean (the attacker's prior, as in E2).

Run: `experiments/privacy/e3_fedgm_o1.py` → `results/privacy/e3_fedgm_o1/`. IST
single-arm, reps 0–4, all treated (≈ 235) and 50 treated. Draft normaliser
(treated_raw), GA with replacement (= O1), default budget: 1,100–4,600 evaluations.
Medians over the 5 datasets:

| Treated | Evaluations seen | Controls exposed | Exactly rebuilt | Rest, sign by prior: binary acc. (baseline) / re-identified |
|---|---|---|---|---|
| ≈ 235 | 100 | 1.9% | 0.1% | 100% (89%) / 98% |
| | 1,000 | 8.3% | 1.4% | 99.7% (87%) / 92% |
| | all (median 2,700) | **20.5%** | **7.9%** | 99.3% (86%) / 87% |
| 50 | all (median 1,700) | 2.9% | 0.3% | 98.7% (88%) / 76% |

- **Every recovered piece was correct** (100% in all 30 dataset × budget cells), so
  the coordinator can trust what it extracts.
- **Exposure grows with the search.** At about 235 treated: 11% of controls exposed after
  1,600 evaluations, 30% after 4,600 (15% exact). Any control that is ever nearest to
  some treated unit is at risk, and the GA's spread of w makes many controls nearest at
  some point.
- **Magnitudes alone nearly identify a patient.** For exposed controls not rebuilt
  exactly, the per-coordinate signs from the population mean recover 99% of binary
  covariates and pick out the right patient within their site 76–98% of the time.
- **Compared with the draft (N18):** 98% re-identified from the first evaluation, against
  about a fifth under O1 after a full search. O1 removes the bulk leak but does not
  protect the controls that matter, the matched ones.
- **Consequence:** O1 alone is not acceptable, so the **secure argmin (O2) is required**.
  With O2 the coordinator learns only the winning site per treated unit, never a
  distance.
- Scope: one attack (the coordinator could do better, e.g. linking pieces across
  evaluations with the prior, or using all-site minima jointly); the treated-raw
  normaliser only (with 50 treated its rank is 23–28 of 31, and x is scored on S's range);
  5 datasets per cell.

## G3 (2026-11-21): covariate selection and m̂0 do not detectably improve Fed-GenMatch on IST single-arm

> **Update (G5):** on 200 fresh datasets the draft is better than on these 100
> (2.50 vs 3.00 pp at ≈ 235 treated), and no arm beats it; the pointing-right z values
> here did not replicate.

Question (Prof. Chen's suggestion 1, and the prognostic-score link; design fixed before
the run in `docs/fedgm_selection.md`, Part 1): does matching on LASSO-selected covariates
and/or FedDSM's cross-fitted prognostic score m̂0 improve the draft's accuracy?

Run: `experiments/configs/fedgm_select.py` → `results/fedgm_select`. The draft's design
otherwise (S_t normaliser, eq. 11 objective over the matching variables, 1:1 without
replacement, ATT). 100 reps per scenario, the datasets of G1 and N15. Summary:
`experiments/compare_fedgm_select.py` → `results/fedgm_select/paired.csv`. z = paired
squared-error difference against the draft (`fedgm_treated_raw`), > 2 = differs.

| Arm (FedGM) | Selected (median of 31) | RMSE 235 treated | z vs draft | RMSE 50 treated | z vs draft |
|---|---|---|---|---|---|
| draft (all X) | 31 | 3.00 | — | 6.72 | — |
| all X + m̂0 | 31 | 2.87 | −0.8 | 6.02 | −1.9 |
| double, CV min | 28 / 27 | 2.91 | −0.6 | 6.75 | +0.1 |
| double, CV min + m̂0 | 28.5 / 27 | 2.96 | −0.2 | 6.32 | −0.9 |
| double, 1-SE + m̂0 | 19 / 15 | 2.89 | −0.5 | 5.99 | −1.4 |
| outcome, 1-SE + m̂0 | 10 / 10 | **2.67** | −1.9 | 6.48 | −0.5 |
| FedDSM (reference) | — | 2.61 | | 5.53 | |

- **No arm differs from the draft** by the prespecified rule. Every m̂0 arm points the
  right way (z −0.2 to −1.9), but 100 reps cannot separate differences of 0.1–0.7 pp.
  The interim numbers at 18–20 reps (e.g. 2.55 pp, 4.38 pp) were optimistic.
- Gap to FedDSM: it shrinks from 0.40 to 0.07 pp at 235 treated (outcome 1-SE + m̂0,
  z 0.4 vs FedDSM) and from 1.19 to 0.46 pp at 50 treated (double 1-SE + m̂0, z 0.95).
  No arm beats FedDSM, and the best arm differs between the two scenarios.
- Selection without m̂0 changes nothing (as expected: the CV-minimum LASSO keeps 27–28
  of 31 covariates).
- Outcome-only selection leaves the 21 unselected covariates unbalanced (max |SMD|
  over all 31: 0.28 / 0.42, against 0.09 / 0.20 for the draft) **without bias**
  (−0.25 / −1.07 pp). Here the unselected covariates do not predict death, so their
  imbalance does not matter. That is the premise of the suggestion. On data where a
  treatment-only predictor also affects the outcome weakly, the imbalance could cause bias.
- m̂0 without the search: FedMaha (w = 1) on the 10 outcome covariates + m̂0 has RMSE
  2.94 pp at 235 treated, the draft's full search (3.00 pp, ≈ 4,000 evaluations) in a
  single evaluation (z −0.3 vs the draft's FedGM). Mahalanobis on all X is 4.00 pp.
- Cost: the logistic LASSO (liblinear, 20 penalties × 5 folds) adds ≈ 10–45 s per
  dataset, centrally. A federated logistic LASSO is not implemented. The outcome LASSO
  needs only X'X, X'Y, Y'Y.
- Scope: IST single-arm only, real Y(0), one search budget, the draft's normaliser and
  objective. Part 2 (G4) repeats the arms with the pooled-SD objective and the
  diagonal pooled normaliser.

## G4 (2026-11-21): fixing the draft's SMD denominator and normaliser halves the imbalance at 50 treated but does not change RMSE

> **Update (G5):** "both + m̂0" (2.55 pp, z −2.1 here) is 2.85 pp on 200 fresh datasets,
> z +2.4 *worse* than the draft: the hit was chance, as flagged below.

Question (the user's notes to Bret on eq. 6 and eq. 11; design fixed before the run in
`docs/fedgm_selection.md`, Part 2). The draft has two issues:
- eq. 11's SMD denominator includes the matched controls' variance, so the search can
  lower |SMD| by raising that variance;
- eq. 6's S_t is singular when covariates are constant among the treated (rank 29 of 31
  at ≈ 235 treated, 26 at 50).
Corrections: a fixed pre-matching pooled SD in the objective (`smd_den="pooled"`), and
the diagonal of the same pooled variances as the normaliser (`sigma="pooled_diag"`).
Both use one secure-aggregated release of (n, Σx, Σx²) per site.

Run: `results/fedgm_select_fix` (100 reps per scenario). `fgs_fix_all` = both
corrections on all 31 covariates. `fgs_den_all` = the denominator alone (S_t kept). The
`*_fix` arms are G3's arms with both corrections. Summary:
`experiments/compare_fedgm_select.py` → `results/fedgm_select_fix/paired.csv`.
max |SMD| below is over all 31 covariates with the fixed pooled denominator, the same
measure for every arm.

| FedGM arm | RMSE 235 | z vs draft | max \|SMD\| | evals | RMSE 50 | z vs draft | max \|SMD\| | evals |
|---|---|---|---|---|---|---|---|---|
| draft | 3.00 | — | 0.099 | 3,900 | 6.72 | — | 0.201 | 1,950 |
| denominator only | 2.92 | −0.5 | 0.086 | 4,900 | 6.05 | −2.0 | 0.153 | 2,700 |
| both corrections | 3.04 | +0.2 | 0.084 | 6,950 | 6.65 | −0.2 | 0.107 | 3,700 |
| both + m̂0 (all X) | 2.55 | −2.1 | 0.085 | 6,000 | 6.65 | −0.2 | 0.120 | 3,300 |
| FedDSM | 2.61 | | | | 5.53 | | | |

- **Balance improves, RMSE does not.** With both corrections the median max |SMD| falls
  from 0.099 to 0.084 (≈ 235 treated) and from 0.201 to 0.107 (50 treated). RMSE is
  unchanged (z +0.2, −0.2). This repeats the pattern of N15/N16: balance on the GA's
  criterion and accuracy disagree on IST.
- **The draft's objective was gamed, mildly.** Under the draft, the fixed-denominator
  max |SMD| at the result is 6% above the objective at 235 treated (0.099 vs 0.093).
  The draft also stops at 0.200 at 50 treated, which looks like a floor set by a binary
  covariate. With the fixed denominator, the search goes past that floor.
- **The search runs longer.** Median evaluations rise by 1.8–1.9× (3,900 → 6,950 and
  1,950 → 3,700); the GA keeps improving, so its no-improvement stop comes later. Each
  evaluation is one federated round (O2), so the round count and the privacy exposure
  per run grow by the same factor (G2). A cap on generations would bound it. Its
  accuracy cost is untested.
- **Two |z| > 2 hits, both unconvincing.** "Both + m̂0" at 235 treated (2.55 pp,
  z −2.1) and "denominator only" at 50 treated (6.05 pp, z −2.0). Neither holds in the
  other scenario: 6.65 and 2.92 pp. About 0.7 false hits at 5% are expected among the 14
  FedGM-vs-draft tests of Part 2. The `*_fix` selection arms all have |z| ≤ 1 vs the
  draft. Against their Part 1 twins they have |z| ≤ 1.7.
- **Without the search, the diagonal normaliser matches better than S_t.** FedMaha
  (w = 1) at 235 treated: 3.27 vs 3.77 pp on all X + m̂0 (z −2.8 vs its Part 1 twin);
  3.25 vs 3.83 (−2.9) and 3.38 vs 3.87 (−2.6) for the CV-minimum selections; 3.44 vs
  4.00 pp on all X. The three paired tests agree; at 50 treated the effect is mixed
  (z −2.0 to +1.7). The GA's search removes the difference.
- Consequence: the corrections are worth keeping for interpretability (one weight per
  covariate), invertibility, a release without cross-products, and an objective that
  cannot be gamed. They do not bring Fed-GenMatch's accuracy to FedDSM's on IST
  single-arm (the gap stays 0.4–1.1 pp, z 2.1–2.4, for both corrections on all X).
- Scope as G3: IST single-arm, one GA budget, max |SMD| objective. The objective swaps
  (mean |SMD|, marginal W1, MMD) and ACIC are not tested.

## G5 (2026-11-21): no PS model, prognostic model or covariate set beats the draft on fresh data; Fed-GenMatch ties FedDSM at 235 treated and trails it at 50

Question (design fixed before the run: `docs/fedgm_ps_prog.md`):
- add a propensity score to the matching variables, as in R GenMatch's X + PS;
- compare PS models: FedDSM's linear logistic, regularized QDA, outcome-adaptive LASSO;
- compare prognostic models: FedDSM's quadratic least squares, LASSO-logistic, Cox-LASSO
  on IST's days to death;
- compare with matching on the two scores only.
Every arm has G4's corrections.

Run: `experiments/configs/fedgm_ps_prog.py` → `results/fedgm_ps_prog`, **fresh reps
100–299** (200 per scenario), with the draft and FedDSM on the same datasets. 392
(scenario, rep) files ran on Narval (array 10157098) and 8 on the Mac. One dataset run on
both machines gave identical estimates in all 29 rows. The search length differed in
one arm (3,400 vs 3,000 evaluations, same estimate): the OAL fit's rounding. Summary:
`experiments/compare_fedgm_ps_prog.py` → `results/fedgm_ps_prog/summary.csv`. z = paired
squared-error difference (> 0: the arm is worse than the reference).

FedGM, RMSE in pp. "Rounds" = median over datasets of (rounds before the search + search evaluations), 235 treated.

| Arm | Variables | m̂0 | PS | RMSE 235 | z vs draft | RMSE 50 | z vs draft | z vs FedDSM (235 / 50) | Rounds |
|---|---|---|---|---|---|---|---|---|---|
| draft | 31 X | — | — | **2.50** | — | 6.33 | — | −0.7 / 3.8 | 4,250 |
| x_quad_none (G3/G4's pick) | 31 X | quad | none | 2.85 | **+2.4** | 6.20 | −0.4 | 2.0 / 3.6 | 6,450 |
| x_quad_logit (centre) | 31 X | quad | logistic | 2.71 | +1.5 | 6.15 | −0.5 | 1.0 / 3.1 | 6,018 |
| x_quad_rqda | 31 X | quad | RQDA | 2.77 | +1.8 | 6.53 | +0.5 | 1.3 / 4.6 | 5,853 |
| x_quad_oal | 31 X | quad | OAL | 2.90 | **+2.6** | 6.17 | −0.5 | 2.4 / 3.2 | 6,241 |
| x_lasso_logit | 31 X | LASSO | logistic | 2.74 | +1.5 | 6.26 | −0.2 | 1.1 / 3.9 | 9,935 |
| x_cox_logit | 31 X | Cox | logistic | 2.79 | +2.0 | 6.43 | +0.3 | 1.5 / 4.7 | 10,072 |
| oalx_quad_logit | OAL's X | quad | logistic | 2.89 | **+2.8** | 6.17 | −0.4 | 2.3 / 3.3 | 5,277 |
| s_quad_logit (FedDSM's inputs) | none | quad | logistic | 2.81 | +1.8 | **5.87** | −1.3 | 1.5 / 2.8 | 1,424 |
| s_quad_rqda | none | quad | RQDA | 2.96 | **+2.9** | 6.38 | +0.1 | 2.5 / 4.8 | 1,403 |
| s_quad_oal | none | quad | OAL | 2.61 | +0.8 | 6.31 | −0.1 | 0.3 / 4.1 | 1,548 |
| s_lasso_logit | none | LASSO | logistic | 2.98 | **+2.9** | 6.00 | −1.0 | 2.7 / 3.2 | 5,883 |
| s_cox_logit | none | Cox | logistic | 2.95 | **+3.4** | 6.00 | −0.9 | 2.9 / 3.2 | 6,225 |
| FedDSM | (PS, m̂0), M = 4, BA | quad | logistic | 2.58 | | **5.09** | | | ≈ 25 |

Prespecified comparisons:
- **PS models.** None differs from FedDSM's logistic (vs the centre: RQDA +0.4 / +1.1,
  OAL +1.1 / +0.1; scores-only: RQDA +1.0 / +1.4, OAL −1.2 / +1.3).
- **Prognostic models.** None differs from FedDSM's quadratic score (LASSO +0.2 / +0.4
  and Cox +0.5 / +0.8 with X; +1.2 / +0.4 and +1.1 / +0.4 scores-only). The quadratic
  score is nominally best in all four comparisons. It also costs 1 round, against
  ≈ 4,400–4,800 for the penalized ones.
- **Adding the PS.** It does not matter: centre vs no PS, z −0.9 / −0.1.
- **OAL covariate selection.** It does not help: +1.3 / +0.0 vs the centre.
- By the rule, nothing differs, so **the cheapest models win**: FedDSM's logistic PS and
  quadratic m̂0 (≈ 25 rounds before the search, 3 with RQDA).

Against the draft and FedDSM:
- **No arm beats the draft** in either scenario. At 235 treated, 7 of 12 arms are worse
  (z 2.0–3.4). That is too many to be chance alone. On these datasets the draft's
  search did well: 2.50 here against 3.00 on reps 0–99.
- **G3 and G4 did not replicate.** Their best arm ("both fixes + m̂0", reps 0–99: 2.55,
  z −2.1 vs the draft) is `x_quad_none` here: 2.85, z +2.4. Single |z| ≈ 2 results
  among a dozen arms should not be trusted. G4 said so; this confirms it.
- **The draft vs FedDSM over all 300 datasets** (reps 0–299, paired):
  - 235 treated: 2.68 vs 2.59 pp, z 0.9 (tied);
  - 50 treated: 6.46 vs 5.24 pp, z 4.9 (FedDSM better).
  - No single dataset dominates: the worst 5 of 300 carry 11–15% of the squared error.
- **Matching on the two scores only** comes closest to FedDSM. FedDSM's inputs with
  Fed-GenMatch's matching: 2.81 / 5.87 against FedDSM's 2.58 / 5.09 (z 1.5 / 2.8). This
  arm needs ≈ 1,400 rounds, a quarter of the covariate arms', and is 3–4× faster. What
  remains is FedDSM's matching step: M = 4 with replacement and bias adjustment,
  against 1:1 without replacement and no adjustment.

Other observations:
- **Without the search.** FedMaha (w = 1) on the two scores is 2.85 / 5.99, the same as
  with the search (one round instead of ≈ 1,400). On all X + m̂0 + PS it is 3.0–3.1 at
  235 treated, against the draft's FedMaha at 3.69. Once the scores are in, the weight
  search buys nothing measurable.
- **Bias.** The arms with covariates are biased upward by +0.2 to +1.4 pp at 50
  treated (draft +0.5, FedDSM −0.2). The scores-only arms are within ±0.6.
- **Balance and accuracy disagree again.** The covariate arms have the best max |SMD|
  (0.07–0.10 at 235 treated) without the best RMSE. The scores-only arms have 0.13–0.37.

Consequences:
- On IST single-arm, the accuracy case for Fed-GenMatch over FedDSM is not there:
  - at best a tie at 235 treated;
  - behind at 50 treated, which is the small-trial setting Bret's design targets.
  - The extras proposed so far do not change that: selection (G3), the fixes (G4),
    PS and prognostic models (G5).
- What is left to test, if Fed-GenMatch continues:
  1. **ACIC.** Bret's hypothesis is that GenMatch wins with many covariates or
     long-tailed data. IST has 31 covariates, 28 of them binary.
  2. **Fed-GenMatch's matching step with FedDSM's.** Several matches with replacement
     plus bias adjustment, so the method's own contribution (the weight search) is
     isolated.
  3. **Objective swaps** (Wasserstein, mean |SMD|). Low priority: balance has not
     tracked accuracy on IST.
- Scope: IST single-arm only, ATT; one GA budget; real Y(0) with a simulated effect.

## G6 (2026-11-21): 4 matches with replacement closes the gap to FedDSM; bias adjustment does not matter

Question (`docs/fedgm_match_step.md`, fixed before the run): G5 left FedDSM's matching
step as the remaining difference. FedDSM uses M = 4 with replacement and bias
adjustment (BA); Fed-GenMatch used 1:1 without replacement and no BA. Add each to
Fed-GenMatch.

Run: `experiments/configs/fedgm_match_step.py` → `results/fedgm_match_step`, Narval
array 10159095. Same datasets as G5 (reps 100–299, 200 per scenario), paired with G5's
draft and FedDSM rows. Summary: `experiments/compare_fedgm_match_step.py` →
`results/fedgm_match_step/summary.csv`.
- m = 4 with replacement: each treated unit's 4 nearest controls (`fedgm.assign(m=4,
  reuse=None)`). It is now a partial sort, identical to the stable argsort (tested).
- BA: `FedGM-BA` / `FedMaha-BA`, the same matches corrected by FedDSM's least-squares m̂0.

FedGM (searched weights), RMSE in pp; z paired (> 0 = worse than the reference).

| Matching variables | Matches | RMSE 235 | z vs draft | z vs FedDSM | RMSE 50 | z vs draft | z vs FedDSM | Evals (235) |
|---|---|---|---|---|---|---|---|---|
| Bret's draft (31 X, S_t, eq. 11) | 1:1 | 2.70 | +1.5 | +1.0 | 6.46 | +0.4 | +4.5 | 4,300 |
| | **4, with replacement** | **2.40** | −0.9 | −1.6 | **5.26** | **−3.6** | +0.9 | 5,800 |
| 31 X + FedDSM's two scores (G4 fixes) | 1:1 | 2.76 | +1.7 | +1.2 | 6.19 | −0.4 | +3.5 | 5,300 |
| | 4, with replacement | 2.44 | −0.5 | −1.2 | 5.18 | **−4.1** | +0.5 | 7,500 |
| FedDSM's two scores only (G4 fixes) | 1:1 | 2.83 | +1.9 | +1.6 | 6.32 | −0.1 | +4.1 | 1,400 |
| | 4, with replacement | 2.63 | +1.1 | +0.6 | **4.95** | **−4.4** | −0.8 | 1,600 |
| draft (G5 rows) | 1:1 | 2.50 | | | 6.33 | | | 4,250 |
| FedDSM | 4, with replacement, BA | 2.58 | | | 5.08 | | | ≈ 25 rounds |

- **4 matches with replacement is the missing piece.**
  - At 50 treated, every arm improves (z −3.5 to −4.5 vs its 1:1 twin): the draft goes
    from 6.46 to 5.26, the scores-only arm from 6.32 to 4.95.
  - At 235 treated, the improvement is smaller (FedGM z −1.4 to −2.2; FedMaha −2.5 to
    −4.0).
  - All three m = 4 arms **tie FedDSM** in both scenarios (|z| ≤ 1.6). At 50 treated
    they **beat the draft** (z −3.6 to −4.4).
  - The effect is consistent across all three variable sets and both scenarios, so it
    is not a chance hit among many tests.
- **The smallest change that works is Bret's draft with 4 matches with replacement**:
  2.40 / 5.26 pp against FedDSM's 2.58 / 5.08 (z −1.6 / +0.9).
- **Bias adjustment does not matter once the matches are good**: FedGM-BA vs FedGM,
  z +0.6 to +2.7 at 235 treated and −1.9 to −0.1 at 50. It helps only when the matches
  are poor: the draft's Mahalanobis without the search goes from 3.69 to 3.05 and from
  3.31 to 2.53 (z −4.7, −5.8). FedDSM's own BA does not matter on IST either (FedDSM vs
  FedDSM-noBA: 2.58 vs 2.57, 5.08 vs 5.08). BA shifts the bias by about −0.4 pp in
  every arm.
- **Whether the weight search matters depends on the variables.**
  - On the draft's 31 covariates with S_t, the search is essential: FedGM vs w = 1,
    z −4.6 / −5.5 at 235 treated.
  - On FedDSM's two scores it adds nothing: z +0.2 / +1.6 at 235, −0.4 / −1.1 at 50.
  - Check: the scores-only arm with 4 matches, w = 1 and BA is FedDSM up to the scaling
    of the two scores. It gives 2.52 / 5.09 against FedDSM's 2.58 / 5.08 (z −0.6 /
    0.0), so the two implementations agree.
- **Not separated here.** We did not test 4 matches *without* replacement. G1 found that
  replacement alone (m = 1) changes nothing, so the gain most likely comes from using 4
  matches, which lowers variance; that is not tested directly.
- **Federated cost.** Matching with replacement lets each treated unit's 4 nearest
  controls be found site by site (O1-like). G2 showed O1's minimum distances leak, so it
  needs a secure top-4 across sites (O2-like). The draft-m4 arm needs ≈ 5,800 search
  evaluations at 235 treated (3,600 at 50); the scores-only arm needs ≈ 1,600 / 1,400.
  FedDSM needs ≈ 25 rounds.

Consequences:
- Fed-GenMatch with 4 matches with replacement reaches FedDSM's accuracy on IST
  single-arm, including the small-cohort case. Taken with G3–G5:
  - the weight search earns its place only when matching on the raw covariates;
  - on FedDSM's two scores it is unnecessary (w = 1 is as good).
- So on IST the choice between them is not accuracy:
  - FedDSM: one design, ≈ 25 rounds, outcome model needed;
  - Fed-GenMatch with m = 4 on the raw covariates: outcome-blind, model-free, but
    thousands of rounds.
- Next: rerun on ACIC with m = 4. Bret's high-dimension hypothesis is where the
  covariate search could beat a two-score design.
- Scope: IST single-arm, ATT, one GA budget; m ∈ {1, 4} only.

## G7 (2026-11-21; confirmation final 2026-11-24): on ACIC, Fed-GenMatch with 4 matches and bias adjustment beats FedDSM; both selection arms beat FedDSM, tie each other, and cut the runtime by a third to a half

Run: `experiments/configs/fedgm_acic_m4.py` on Narval (arrays 10160841, 10168431),
summary `experiments/compare_fedgm_acic_m4.py` → `results/fedgm_acic_m4/summary.csv`.
ACIC 2016, ATT, all 77 settings × reps 0–9 = 770 datasets, of which 724 are finished
(46 still running when this was written). Same datasets and seeds as
`feddsm_acic_att` (FedDSM) and `gm_acic_att` (R GenMatch, rep 0).

Metrics, as N9:
- RMSE per setting, then the mean over settings.
- `rel_mse`: each squared error divided by FedDSM's MSE in that setting, then averaged
  over datasets.
- Paired z on that relative scale (z < 0 = better).

Every arm except the draft 1:1 uses 4 matches with replacement. The two selection arms are scored
with the all-X fallback (below): on the 23 / 2 datasets where they select nothing,
they take the all-X arm's estimate, runtime and evaluations added.

How the paired z is computed:
1. For each dataset, the squared error is divided by FedDSM's MSE in that setting.
2. Take arm − FedDSM per dataset.
3. z = mean of the differences / (SD / √724).
The mean over settings of the RMSE weighs settings by their scale, so it can rank arms
differently. The strict outcome LASSO has the lowest mean RMSE but a weak z. It fails
badly on 3 datasets (settings 59 r1, 44 r9, 41 r1: +43, +36, +20 times FedDSM's MSE).
Those inflate the SD of the differences (2.8, against 1.95 for OAL). Both arms beat
FedDSM on 58% of datasets.

The two selection arms do not differ (2026-11-22):
- relative MSE: OAL − strict, z −1.0;
- per-setting RMSE: z +1.0 over the 77 settings; OAL lower in 35 of 77;
- median per-setting RMSE: 0.220 for both (FedDSM 0.305).
The strict LASSO wins on typical datasets. OAL wins on the MSE-based metric because the
strict LASSO's rare failures are larger. Both beat FedDSM on per-setting RMSE too
(paired over settings: z −5.4 OAL, −5.2 strict). G7's first draft called OAL "the best
arm"; the data do not support ranking them.

| Arm (FedGM-BA unless noted) | Mean setting RMSE | Settings better than FedDSM | rel MSE | z vs FedDSM | Search evals (median) | Runtime (median, s) |
|---|---|---|---|---|---|---|
| OAL-selected X (median 21 of 79), G4 fixes | 0.252 | 54 / 77 | 0.82 | **−2.9** | 7,650 | 690 |
| Strict outcome LASSO X (median 8 of 79) | 0.245 | 59 / 77 | 0.91 | −1.2 | 5,300 | 444 |
| same, w = 1 (FedMaha-BA) | 0.262 | 56 / 77 | 0.93 | −1.1 | 1 | 444 |
| All 79 X, G4 fixes | 0.280 | 54 / 77 | 0.90 | −2.1 | 10,100 | 1,028 |
| Draft, m = 4 | 0.292 | 44 / 77 | 0.96 | −1.2 | 10,100 | 1,148 |
| All X + FedDSM's two scores | 0.296 | 47 / 77 | 1.05 | +0.2 | 10,100 | 1,070 |
| FedDSM's two scores only, w = 1 | 0.317 | 37 / 77 | 1.05 | +0.9 | 1 | 186 |
| **FedDSM** | 0.314 | — | 1.03 | — | — | 8 |
| Draft 1:1 (only 392 datasets defined) | 0.286 | 32 / 42 | 0.80 | −3.3 | 7,550 | 1,091 |

Results:
- **Bias adjustment is essential on ACIC**, unlike IST (G6). Without it every arm is
  much worse: all X with fixes, rel MSE 4.6 without vs 0.90 with (z −12.4); OAL, 3.6
  vs 0.82 (z −7.2). FedDSM without BA is also worse (1.13, z +6.8 vs FedDSM).
- **With BA, Fed-GenMatch beats FedDSM.** OAL selection: z −2.9, better in 54 of 77
  settings. All X with the fixes: z −2.1.
- **Selection helps or ties, and is cheaper.** Against all 79 X (both with fixes and
  BA), paired:
  - OAL: Δrel −0.08, z −1.9;
  - strict outcome LASSO: +0.01, z +0.1.
  - Without the search (w = 1), both help: OAL z −2.1, outcome LASSO z −2.5. With
    the outcome LASSO's ≈ 8 covariates, w = 1 is as good as the search (GM vs Maha,
    z −0.4), so selection can replace the search.
  - Runtime: 1,028 s with all X; 688 s with OAL; 432 s with the outcome LASSO. The
    search stops at the 100-generation cap in the all-X arm (10,100 evaluations), so
    it is not converged there.
- **Selection can select nothing** (strict outcome LASSO: 23 of 724 datasets; OAL: 2).
  These rows are NaN (`undefined_reason = "nothing selected"`). Two different causes
  (checked 2026-11-22 on the datasets themselves):
  - **Strict outcome LASSO: outliers in Y.** In each case checked (6 of 23) one or a
    few controls have an outcome 26–46 SDs from the median (kurtosis of Y among the
    controls 150–1,340, against 2–8 in other reps of the same setting). The CV fold
    holding the outlier has a huge error. The SE of the CV error across the 5 folds then
    exceeds the whole gain of the best model over the intercept-only one (gain/SE
    0.07–0.96). The 1-SE rule picks the sparsest model within one SE: the empty one.
    The minimum-CV rule keeps 6–28 covariates on the same data. It happens in single
    reps of 21 settings (linear, step and exponential response models), not in
    particular settings.
  - **OAL: the wAMD criterion prefers no PS.** Both cases (settings 35, 38) have a
    polynomial treatment model with one-term overlap. Every fitted PS gives extreme ATT
    weights, so the weighted imbalance (wAMD 2.8–3.3) exceeds the unweighted one
    (0.55–0.94), and the criterion picks the largest penalty (e = 0.25), which keeps
    0–1 covariates. OAL selects for IPW balance, not for matching. (On setting 35 rep 3,
    a local rerun keeps 1 covariate where Narval kept 0: L-BFGS-B differs at the edge.)
- **Fallback.** With all X (the fixes arm's estimate on the same dataset) filled in for
  these rows, the conclusions do not change. FedGM-BA vs FedDSM: OAL z −3.0 (rel 0.82),
  outcome LASSO −1.2 (0.91). Against all X: −1.9 and +0.1. The dropped datasets are
  hard ones, not easy ones: FedDSM's rel MSE on the 23 is 2.7, so dropping them did not
  flatter the outcome-LASSO arm. A default must still state its fallback. Options:
  all X; the minimum-CV rule; or a robust loss for the selection step only.
- **FedDSM's two scores hurt on ACIC**, opposite to IST at 50 treated:
  - adding them to all X: z +3.4 vs all X alone;
  - scores only: z +3.5 vs all X.
  - FedDSM's quadratic score is what limits FedDSM on ACIC (N10, N11), and matching on
    it brings that limitation in.
- **The search matters on the covariates**: GM vs w = 1, z −5.8 (all X) and −4.9
  (OAL). It is neutral on the outcome LASSO set (−0.4) and slightly harmful on the two
  scores (+2.2), as on IST.
- **The G4 fixes**: z −1.5 vs the draft with m = 4 (not significant). **m = 4 vs 1:1**
  on the draft: z +0.2 on the 392 datasets where 1:1 is defined. The 1:1 draft is
  undefined on 332 datasets: those settings have more treated than controls (e.g. 3,181
  vs 1,621), so 1:1 without replacement is impossible. m = 4 with replacement is
  needed on ACIC for feasibility, not accuracy.
- **Against R GenMatch** (rep 0, 71 settings with results; X + PS, 1:1, reduced search
  budget): RMSE 0.520 (GM-BA) vs 0.278 (OAL) and 0.286 (all X). Without BA, 0.675
  vs 0.562 (all X).
- Rounds before the search (median): 3 for all X / outcome LASSO; 17 with FedDSM's
  scores; 255 for OAL (its LASSO path, naive protocol).

Caveats:
- About 16 paired tests on reps 0–9, so one |z| > 2 is expected by chance. G3/G4's
  pick did not replicate (G5).
- **Confirmation rule (fixed now, before reps 10–19 arrive):** on reps 10–19
  (job 10168432, fresh datasets), test, with the same metrics:
  1. each selection arm's GM-BA (OAL, strict outcome LASSO) vs FedDSM;
  2. each selection arm's GM-BA vs all-X GM-BA;
  3. all-X GM-BA vs FedDSM.
  Two metrics, both reported: the paired z on relative MSE over datasets, and the
  paired z on per-setting RMSE over the 77 settings (amended 2026-11-22, before reps
  10–19 were scored: the first version named OAL alone and one metric).
  All with the all-X fallback for selections that come out empty (fixed 2026-11-22,
  `compare_fedgm_acic_m4.with_fallback`).
  A selection arm is adopted for ACIC if (1) holds at z < −2 on both metrics. Selection
  is said to help if (2) holds at z < −2 on both; otherwise it is kept for its runtime
  only. If both arms qualify and do not differ, the cheaper one (strict LASSO) wins.
- Scope: ACIC ATT; one GA budget, which the all-X arm exhausts; M = 4 only.

**G7 confirmation, final (2026-11-24; reps 10–19, all 770 datasets).** The 38
datasets that had timed out (reps 0–19) completed with a 24 h limit (jobs 10234959,
10234988). Table: `compare_fedgm_acic_m4.confirmation()` →
`results/fedgm_acic_m4/confirmation_reps10-19.csv`. The relative-MSE scale is FedDSM's
MSE per setting over reps 0–19, as in the interim table (2026-11-22, 747 datasets),
which the final numbers barely move.

| Test (FedGM-BA, all-X fallback) | rel-MSE z | per-setting RMSE z | log-ratio z | Mean RMSE | Better in |
|---|---|---|---|---|---|
| 1. OAL vs FedDSM | +0.8 | −2.3 | −1.9 | 0.269 vs 0.298 | 51/77 |
| 1. strict LASSO vs FedDSM | −1.5 | **−4.7** | **−4.1** | 0.244 vs 0.298 | 55/77 |
| 2. OAL vs all X | +0.8 | −0.6 | −0.5 | 0.269 vs 0.276 | 50/77 |
| 2. strict LASSO vs all X | −1.4 | **−3.1** | −3.0 | 0.244 vs 0.276 | 52/77 |
| 3. all X vs FedDSM | +0.1 | −2.9 | −1.9 | 0.276 vs 0.298 | 47/77 |
| (extra) OAL vs FedDSM-binned | +2.8 | +6.0 | +6.3 | 0.269 vs 0.197 | 18/77 |
| (extra) strict vs FedDSM-binned | +4.1 | +4.5 | +3.6 | 0.244 vs 0.197 | 26/77 |

Under the rule (z < −2 on both relative MSE and per-setting RMSE), **no arm is adopted**:
- **Strict LASSO replicates on the RMSE-based metrics**, against both FedDSM and all X,
  but not on relative MSE (−1.5, −1.4): its rare large failures.
- **OAL's edge on reps 0–9 does not replicate** (vs all X: −0.6). The arm that looked
  best on the exploration reps regressed, as G3/G4's pick did in G5.
- **FedDSM with N13's binned score beats both arms.** With the safe binned score
  (`binned_t`), strict LASSO + 4 matches was taken further in G8, on fresh reps 30–49.

## G8 (2026-11-23; search arm 2026-11-24): with the safe binned prognostic score, Fed-GenMatch beats FedDSM on ACIC and ties elsewhere

Design and reading rule fixed before the run: `docs/prognostic_privacy.md`, "Phase 2";
full table in its "Result (phase 2)". Fresh ACIC reps 30–49 (1,540 datasets), IST
single-arm reps 350–449 (235 / 50 treated), IHDP 100. ATT. Fed-GenMatch: 4 matches with
replacement, G4's corrections, strict outcome LASSO with the all-X fallback, w = 1
(FedMaha). The scores differ only in the bias adjustment, applied to one set of matches.
- **The score is the biggest lever found so far.** `binned_t`@L1 (treated-decile
  thresholds, secure sums, ≥ 10 controls per bin and fold) cuts ACIC RMSE from 0.264
  (BA with FedDSM's polynomial) to 0.213, z −5.2 on the log ratio. It is neutral on IST
  and IHDP. Adopted.
- **Bias adjustment matters on ACIC:** 0.498 without it. On IST it did not (G6).
- **Against FedDSM with the same safe score:** 0.213 vs 0.231. Log-ratio z −2.4,
  per-setting z −2.8, relative-MSE z −1.3; tied on IST (−0.8 / +0.1) and IHDP (−0.3).
  This meets the rule's P2 but not its multiplicity guard (|z| < 3, signs not all
  equal), so it is a lead, not a conclusion. It is the same pattern as G7.
- **Against FedDSM with N13's leaky binned score:** 0.213 vs 0.204 (log-ratio z +1.9,
  relative-MSE z +3.3). Leaky FedDSM is still ahead on ACIC.
- **Selection replicates G7 on fresh reps:** strict LASSO beats all X with every score
  on ACIC (z −3.7 to −9.3), neutral on IST/IHDP. 3.6% of datasets fell back to all X.
- **Update 2026-11-24, the GA search arm (FedGM-BA@`bt`): Fed-GenMatch is the better
  federated method at this privacy level.** ACIC 0.202 vs FedDSM-`bt` 0.231: log ratio
  z −3.7, per setting −3.4, relative MSE −2.4. Ties on IST (−0.4 / +0.2) and IHDP
  (+0.9). This meets the rule's P2 and its multiplicity guard; unlike G7 and w = 1, the
  lead also holds on relative MSE.
  - The score helps the search too: 0.243 → 0.202 with `bt` (z −4.8).
  - The search beats w = 1 on ACIC (0.202 vs 0.213, z −2.3) but not on IST (+0.8 / +0.2)
    or IHDP (0.542 vs 0.359, z +1.3, ns).
  - Against leaky FedDSM (`bx`): tie on RMSE (0.202 vs 0.204, z +0.3), behind on
    relative MSE (+2.9).

## G9 (2026-11-24): the SMD denominator: the fixed pooled SD is kept (vs the draft's and the treated SD); no variance penalty

Design fixed before the run: `docs/fedgm_objective.md` (the user's eq. 11 concern and a
proposed variance penalty, measured first). One change at a time: the draft's
matched-control denominator (A) vs the fixed pooled SD before matching (B), with
everything else identical. New diagnostics (`balance.match_diagnostics`, evaluation
only): variance ratios on continuous covariates and KS on all.
- **Bret's pipeline** (1:1 without replacement, S_t, all X; IST reps 0–99; estimates
  reproduce N15/G4 exactly):
  - no variance inflation on continuous covariates;
  - at 50 treated the draft is worse on whole distributions (max KS 0.172 vs 0.158,
    z +4.0). The gaming acts through binary covariates' proportions, which the variance
    ratio cannot see.
- **Our pipeline** (4 matches with replacement, selection, `bt` bias adjustment; ACIC
  reps 30–49, IST reps 350–449): no difference on any diagnostic, accuracy (ACIC 0.203
  vs 0.202) or search rounds.
- **The search improves balance over w = 1** in both pipelines.
- **FedDSM is much better balanced on ACIC than Fed-GenMatch** (max KS 0.064 vs 0.119)
  but less accurate. Likely cause, untested: Fed-GenMatch matches only on the selected
  covariates.
- **The variance-penalty trigger is not met.** Variance ratios and KS stay reported
  metrics.
- **Treated SD vs pooled SD (Part III, our pipeline):** nearly the same matches. RMSE is
  slightly worse with the treated SD on ACIC (0.205 vs 0.202, z +2.5), mixed elsewhere
  (IST −0.8 / +1.8, IHDP −1.4). The rule required ACIC z < −2 to switch.
- **Decision:** keep the fixed pooled SD before matching. It is never detectably worse
  than either alternative, removes the incentive by construction, and its one release
  is already needed by the normaliser.

## G10 (2026-11-26): the search earns its cost on ACIC only; without it Fed-GenMatch still beats FedDSM there

Post-hoc analysis of existing runs (no new run): within phase 2's `fgms_sel`, FedMaha-BA@bt
(selected covariates, w = 1, no search) vs FedGM-BA@bt (the GA), the same selection,
pipeline and datasets. ACIC reps 30–49 (log-ratio z over 77 settings), IST reps 350–449,
IHDP reps 0–99 (from `nm_pdiag`, which reproduces `fgms_sel`). z < 0 = no search better.

| | no search | search | z | search cost (median) |
|---|---|---|---|---|
| ACIC | 0.213 | **0.202** | +4.1 (per-setting +3.8; search better in 55/77) | 5,200 evaluations, 501 s |
| IST 235 treated | 0.0238 | 0.0245 | −0.9 | 4,400 |
| IST 50 treated | 0.0480 | 0.0483 | −0.2 | 3,350 |
| IHDP | 0.359 | 0.542 | −1.3 (one dataset: +2.6 abs. error) | 3,850 |

- The search lowers ACIC RMSE by ≈ 5% and improves balance (max |SMD| 0.214 vs 0.233,
  max KS 0.119 vs 0.133). Elsewhere it ties.
- Without the search, Fed-GenMatch still beats FedDSM-bt on ACIC: 0.213 vs 0.232
  (log-ratio z −2.5, better in 50/77 settings); IST ties (−0.9, +0.1).
- So a light version (outcome-LASSO selection, equal weights, 4 nearest with
  replacement, `bt` correction) needs no search rounds at all and keeps most of the
  gain; the search buys the last ≈ 5% on ACIC for thousands of cross-site evaluations.
  Not a fixed-rule test: report as evidence for the supervisors' cost question.

## G11 (2026-11-26): 4 matches beat 1 in our pipeline on IST; replacement at m = 4 costs nothing detectable

`docs/fedgm_replacement.md`: the search arm `fgms_sel` with m ∈ {1, 4} × with / without
replacement (Bret's global assignment), the only differences (same dataset seed). IST
reps 350–449 per cohort (local run with its own baseline), IHDP reps 0–99. ACIC not run;
there 1:4 without replacement is feasible on 21 of 1,540 datasets, 1:1 on 863.

| FedGM-BA@bt RMSE (z) | IST 235 treated | IST 50 treated | IHDP |
|---|---|---|---|
| m = 4 without vs with replacement | 0.023 vs 0.024 (−1.3) | 0.047 vs 0.050 (−1.8) | 0.369 vs 0.542 (−1.2) |
| m = 1 vs m = 4, with replacement | 0.033 vs 0.024 (**+3.7**) | 0.060 vs 0.050 (**+2.9**) | 0.571 vs 0.542 (+0.7) |
| m = 1: without vs with replacement | 0.027 vs 0.033 (**−2.8**) | 0.058 vs 0.060 (−0.9) | 0.540 vs 0.571 (−0.5) |

- The m = 4 gain (G6, Bret's pipeline) holds with selection and bias adjustment on IST
  (FedMaha the same: +3.9, +3.6). IHDP ties.
- Replacement at m = 4: ties everywhere (pre-registered rule: keep with replacement). All
  three point estimates favour without replacement slightly, and it balances better on
  IHDP and IST-50; it is not an option on ACIC and needs a cross-site global assignment.
- At m = 1, replacement hurts at 235 treated (147 distinct controls for 235 slots),
  unlike G1 in Bret's pipeline. Irrelevant to the default.


## G12 (2026-11-27): selecting covariates on the treated outcomes (no control release) costs about 5% on ACIC; control selection stays

`docs/fedgm_selection.md`, Part III: equal weights, `FedMaha-BA@binned_t`, the outcome
LASSO among the treated (free under the single-arm assumption) instead of among the
controls, the only difference. ACIC reps 30–49, IST reps 350–449, IHDP reps 0–99.

| RMSE (z; ACIC ratio) | ACIC | IST 235 | IST 50 | IHDP |
|---|---|---|---|---|
| controls, 1-SE (current) | 0.213 | 0.0239 | 0.0480 | 0.359 |
| treated, 1-SE | 0.227 (+1.6; 1.051) | 0.0276 (+0.7) | 0.0567 (+1.2) | 0.474 (+1.5) |
| treated, min-loss | 0.228 (+2.1; 1.062) | 0.0289 (**+2.3**) | 0.0643 (**+2.4**) | 0.378 (+0.2) |

- Neither treated arm meets the rule (ACIC ratio ≤ 1.02, no family worse at z > 2).
- With few treated, the 1-SE treated LASSO is usually empty (92–97% of IST, 68% of IHDP
  datasets), so the arm falls back to all covariates; the min-loss rule selects more on
  ACIC (32 vs 8) but is not better. The two selections overlap little (Jaccard 0.2–0.36).
- The control-side selection release stays and stays unprotected (DP step 1 in
  `docs/prognostic_privacy.md`).

## G13 (2026-12-02): matching beats entropy balancing on ACIC; calibrating the matches adds nothing

`docs/fedgm_calibration.md`: on top of the no-search pipeline (selection, equal weights,
4 matches, `binned_t` bias adjustment), all arms from one call per dataset.

| RMSE (z; ACIC ratio) | ACIC | IST 235 | IST 50 | IHDP |
|---|---|---|---|---|
| matching (reference) | 0.211 | 0.0239 | 0.0480 | 0.359 |
| matching + entropy calibration (selected covariates) | 0.217 (+1.8; 1.03) | 0.0239 (+0.2) | 0.0480 (−0.1) | 0.375 (+0.7) |
| entropy balancing of all controls (all covariates) | 0.296 (**+5.6**; 1.29) | 0.0226 (−1.0) | 0.0449 (−1.8) | 0.351 (−0.1) |

- **Calibration: tie, not adopted** (it adds 3 rounds and a release).
- **Entropy balancing instead of matching:** 29% worse on ACIC. Exact balance fails on a
  quarter of ACIC datasets (79 covariates, few treated). It ties on IST and IHDP.
- It reaches exact mean balance (max |SMD| ≤ 0.02 vs 0.23) with higher RMSE: balance is
  not accuracy.
- **Reproducibility:** on ACIC, the 1-SE LASSO selection differs between the Mac and
  Narval on 52% of datasets (0% on IST); the 1-SE choice sits near a tie. Paired
  comparisons must come from one machine, and the selection's stability deserves its own
  check.

## G14 (2026-12-02): a search of 1–5 generations keeps most or all of the search's gain on ACIC

`docs/fedgm_capped_search.md`: `fgms_sel` with the GA stopped after G generations, paired
exactly with the full search (the GA's random stream is a prefix). ACIC 1,540 datasets
(Narval); IST, IHDP local.

| | G = 1 | G = 2 | G = 5 | G = 10 | G = 20 | full | equal weights |
|---|---|---|---|---|---|---|---|
| ACIC RMSE | 0.2050 | 0.2044 | **0.2015** | 0.2026 | 0.2026 | 0.2024 | 0.2129 |
| evaluations | 200 | 300 | 600 | 1,100 | 2,100 | 5,200 | 0 |
| z vs full / share of gain kept | +1.7 / 75% | +1.4 / 81% | −0.4 / 109% | 0.0 / 97% | +0.1 / 98% | — | — |

- **By the rule fixed before the run, G = 1 is recommended:** the smallest cap with z ≤ 2
  against the full search on ACIC, and no loss on IST or IHDP. It still beats equal
  weights (z −3.6).
- **G = 5 keeps the whole gain** at 600 evaluations. The choice between 2 and 6 rounds is
  for the supervisors.
- **For Prof. Xiaoxiao's question (fewer FL iterations):** the search's rounds fall from a
  median of about 50 to 2–6, and its releases from 5,200 to 200–600 per dataset, without a
  detectable loss of accuracy.

## G15 (2026-12-02): outcome-weighted or distributional objectives beat max |SMD| on ACIC by 2–3%; a LASSO-weighted distance with no search does as well

`docs/fedgm_objective_swap.md`: `fgms_sel` with only the search objective changed, plus
O5 = a fixed distance with weights (LASSO slope × SD)², no search. All on Narval, paired
exactly. ACIC 1,539 datasets, IST 200, IHDP 100.

| RMSE (z; ACIC ratio) | ACIC | IST 235 | IST 50 | IHDP |
|---|---|---|---|---|
| max \|SMD\| (current) | 0.2024 | 0.0245 | 0.0483 | 0.547 |
| mean \|SMD\| | 0.2080 (**+3.0**; 1.028) | −1.0 | +0.7 | −1.4 |
| outcome-weighted SMD | 0.1998 (**−2.0**; 0.980) | **−2.4** | −0.8 | −1.0 |
| binned Wasserstein-1 | 0.1967 (**−2.7**; 0.970) | −0.5 | +1.4 | −1.6 |
| MMD | 0.1969 (**−3.4**; 0.971) | −0.2 | +0.4 | −1.5 |
| LASSO-weighted distance, no search | **0.1960** (−1.9; 0.968) | −1.2 | −1.0 | −1.1 |
| equal weights, no search | 0.2130 (**+4.1**; 1.061) | −0.9 | −0.2 | −1.3 |

**Under the fixed rule:**
- Three objectives qualify to replace max |SMD|: outcome-weighted SMD (barely), Wasserstein-1,
  and MMD (which passes the stricter bar).
- Mean |SMD| is worse.
- The no-search LASSO-weighted distance is "as good as the search", and nominally the best.
- The four winners tie each other on ACIC (|z| < 0.8).
- Without the bias adjustment, the same four are 10% better than max |SMD| (z −4 to −7).

**Answer to "is mean balance the cause?":** partly.
- Balance on means, weighted equally across covariates, is the wrong target.
- Weighting covariates by their outcome effect, or matching distributions, helps.
- The best arm has the worst max |SMD| (0.251 vs 0.215).

**Implications:**
- **Cost:** the no-search distance removes all of the search's ≈ 50 rounds.
- **Privacy:** it releases the selection LASSO's coefficients instead of only the selected
  list. No search rounds means no repeated releases of matched-control sums.
- **Is it genetic matching?** It is not, because no GA runs.
- **If the GA must stay:** the outcome-weighted SMD keeps the current release, plus the
  slopes; Wasserstein-1 needs 10 counts per covariate per evaluation.
- **The choice is for the supervisors.**
- **Scope:** effects are small (2–3%) after the bias adjustment, and are 1 benchmark
  family's evidence (ACIC); IST and IHDP tie.

## G16 (2026-12-04): matching beats the outcome model alone on ACIC, not on IST or IHDP

Question (an outside review of the pipeline summary): if the ridge correction is that good,
does matching add anything? `experiments/checks/regression_only.py`: τ̂ = mean over treated of
Y − m̂0, the same cross-fitted `binned_t` score on all covariates, no matching. Post-hoc, no
rule fixed before the run. z > 0 = the outcome model alone is worse.

| RMSE | ACIC (1,540) | IST 235 | IST 50 | IHDP |
|---|---|---|---|---|
| outcome model alone | 0.2538 | 0.0237 | **0.0435** | 0.376 |
| + matching, equal weights (`sel_c`) | 0.2128 (**z +4.6**, ratio 1.17, 56/77 settings) | 0.0239 (−0.2) | 0.0480 (**−2.0**) | 0.359 (+0.3) |
| + matching, genetic search (`fgms_sel`) | **0.2024** (**z +5.6**, ratio 1.25, 63/77) | | | |

- The correction without matching is 17–25% worse on ACIC, where the outcome surfaces are
  nonlinear. Matching removes part of what the outcome model gets wrong.
- On IST and IHDP matching adds no accuracy, and may cost some with 50 treated (variance).
- The outcome model alone belongs in every comparison table as a baseline: it needs no
  matching and no search rounds.

## G17 (2026-12-04): one-round searches match the full genetic search; the no-search LASSO-weighted distance is still at least as good

`docs/fedgm_fewer_rounds.md` (ACIC 1,540, IST 200, IHDP 100). ACIC RMSE: full search 0.2024
(52 rounds); site-local searches with one global round 0.2027; one-round grid 0.2037; warm start
0.1994 (53 rounds); FedLW (no search) **0.1960**.
- By the rule, the site-local search is the recommended way to keep a genetic search: 1 round, no
  accuracy loss in any family.
- No search arm beats FedLW. On fresh ACIC reps 50–59 (770 datasets, the choosing half of
  `docs/fedgm_stopping.md`), FedLW also beats the full search: 0.1878 vs 0.1951, ratio 0.953,
  z −2.1. G15 had the same direction (z −1.9). On IST and IHDP it ties (|z| ≤ 2.0).
- A warm start does not shorten the search under the current stopping rule.

## G18 (2026-12-04): double selection and the outcome-adaptive LASSO do not beat the outcome LASSO

`docs/fedgm_selection.md`, Part IV, current pipeline, equal weights. ACIC RMSE 0.2226 and 0.2240
vs 0.2129 (z +1.5, +1.3); IST and IHDP tie. Without the bias adjustment both are 31–39% worse on
ACIC (z > 13). The outcome LASSO stays.

## G19 (2026-12-04): the search stops after 3 rounds with a noise-scaled rule, without losing accuracy on the standard benchmarks

`docs/fedgm_stopping.md`. Warm start; an improvement counts only if it exceeds κ = 0.25 of the SMD's sampling
error; stop after 2 generations without one. Chosen on half the data, confirmed on the other half:
ACIC RMSE ratio 0.982 (z −1.2), IST |z| ≤ 0.6. Median 3 rounds instead of about 53. Not shown on heavy tails (G20).

## G20 (2026-12-04): on heavy-tailed covariates the genetic search is worth its rounds; the proposed heavy-tail pipeline is not adopted

`docs/fedgm_heavytail.md`. **Corrects the scope of G15 and G17.**
- **Heavy-tailed ACIC** (rank-driven outcomes): the no-search method (FedLW) is 25–48% worse than the full search (z +6.5
  to +9.6). On every other benchmark FedLW was as good or better. FedDSM ties the full search at all three tail levels.
- **The proposal** (rank-based scaling + short search + Huber correction) wins on heavy-tailed ACIC, loses on ACIC (z +14.6)
  and on all 5 long-tailed scenarios, so it is not adopted. Most of the ACIC loss is the linear correction.
- **Standard errors:** none covers 92–98% everywhere; all fail on ACIC (85% or less).

## G21 (2026-12-04): with heavy tails the outcome LASSO drops the variables that matter, but matching on all covariates is still worse

`experiments/checks/tail_selection.py` (post-hoc; heavy-tailed ACIC, 4 × 100 datasets, no search). Prompted by a colleague's concern
that selection may omit the variables that differentiate the long tails.

| Tail | strongest outcome variable (X5) selected | X41 | X3 | RMSE, selected (equal weights) | RMSE, all covariates |
|---|---|---|---|---|---|
| normal | 100% | 100% | 97% | 0.104 | 0.172 |
| 3 | 100% | 97% | 86% | 0.133 | 0.185 |
| 2 | 49% | 28% | 26% | 0.150 | 0.188 |
| 1.5 (heaviest) | 19% | 5% | 3% | 0.168 | 0.194 |

- The outcomes depend on the variables' ranks, so a linear LASSO on the raw scale misses them. The fix to test is a log-type
  transform before selection, not dropping selection: all covariates lose at every level (z +5.9 to +11.5).
- One data design, which we wrote.

## G22 (2026-12-04): the outcome LASSO keeps confounders and outcome predictors and drops instruments and noise, unless effects are curved

`experiments/checks/selection_roles.py` (rule fixed before the first run; the stress test is post-hoc). 40 covariates with known roles, 2,000
controls, 50 or 235 treated, 4 setups × 100 datasets. Shares kept by ours: strong confounders 100%, weak confounders 97–100%, outcome-only
100%, instruments 2–9%, noise 2–4%. Meets the rule. Double selection keeps 94–100% of the instruments. The outcome-adaptive LASSO is similar to
ours, but keeps 85% of the weak confounders when covariates are correlated.
- **Stress:** 600 controls: weak confounders 84%. **Curved outcome effects: strong confounders 1%** (a linear LASSO cannot see them). The
  estimate did not suffer there (RMSE 0.163 vs 0.235 with the true set), because the bias correction uses all covariates.
- Long tails: G21.

## G23 (2026-12-04): the balance objective's sums leak little per round; binned Wasserstein slightly more than SMD

`experiments/privacy/e6_balance_release.py` (E6; design fixed before the run; the 50-treated IST cohort added after). Tracing attack on the matched controls,
assuming secure aggregation (only sums over all sites are seen). AUROC after 100 weightings (one search round): SMD 0.52–0.53, binned
Wasserstein-1 0.52–0.56 (ACIC, IHDP, IST 235 and 50 treated). Wasserstein releases about 5× more numbers on ACIC (84 vs 17).
- A lower bound: one attack, one round. The full search (about 52 rounds) and DP were not tested.

## G24 (2026-12-05): negative-control calibration after matching detects hidden confounding reliably, but removes it only when the negative controls are as sensitive to it as the outcome

`experiments/checks/nco_calibration.py` → `results/checks/nco_calibration.csv` (design fixed before the run). The
calibration step of FLAT-WHITE (Tong et al., npj Health Systems 2026; Schuemie's empirical null) after our no-search
pipeline (FedLW, 4 matches, ATT): the matches made for Y give each negative control an ATT; tau_l ~ N(b, sigma^2 +
se_l^2) by ML; calibrated tau - b, SE sqrt(se^2 + sigma^2). Simulation: 20 covariates, hidden U, 235 treated / 2,000
controls, 20 continuous negative controls, true ATT 1, 200 datasets per scenario. With our binned correction (refit
per negative control), L = 20:

| Scenario | RMSE uncal. → cal. | Coverage uncal. → cal. | CI width uncal. → cal. | Flag (b ≠ 0) |
|---|---|---|---|---|
| no hidden confounding | 0.103 → 0.087 | 0.945 → 0.985 | 0.38 → 0.39 | 47% |
| exchangeable (NCOs as sensitive to U as Y) | 0.397 → **0.092** | 0.015 → 1.00 | 0.38 → 0.87 | 100% |
| NCOs half as sensitive to U | 0.405 → 0.207 | 0.015 → **0.81** | 0.38 → 0.52 | 100% |
| NCOs driven by other measured confounders | 0.410 → 0.095 | 0.010 → 1.00 | 0.38 → 0.83 | 100% |

- Without the bias correction, the last scenario overcorrects (bias −0.21): the matches for Y leave the negative
  controls' own confounders unbalanced. **Calibrate the bias-corrected estimates, with the correction refit per negative control.**
- The flag fires in every hidden-confounding dataset (L = 5: 93–100%). In the no-confounding scenario it flags 47% (L = 20)
  / 18% (L = 5): there it detects the correction's real residual bias (0.03–0.04), not hidden confounding.
- Calibrated intervals are 2–2.3× wider; L = 5 gives RMSE 0.13 and coverage 0.95 in the exchangeable case.
- Limits: favourable design (continuous, linear, Gaussian; Y's sensitivity equals the negative controls' mean; no rare
  events; no survival outcome); no search; one simulation family. Rare binary negative controls (POG) not tested.

## G25 (2026-12-05): on IST with 12 real negative controls, risk-difference calibration is harmless and its alarm is well calibrated; ratio-scale calibration adds bias

`experiments/checks/nco_ist.py` → `results/checks/nco_ist.csv` (design fixed before the run). IST single_arm (235 treated),
12 real 14-day events and non-trial treatments (1.3–12% prevalence) as negative controls; true effect 0 because the
treatment is simulated. Hidden confounding by withholding consciousness, then also stroke subtype.
- **Withholding them created almost no bias** in 6-month death (−0.008 / −0.010, SE 0.026): the other covariates stand
  in for them. So this test cannot judge debiasing; G24 remains the only evidence on that.
- **Risk-difference scale (with the correction):** RMSE unchanged (0.026–0.027), coverage 0.94–0.95, width +1%;
  the alarm fires in 5–7% of datasets, about the nominal 5%.
- **Log risk-ratio scale:** an apparent bias of +0.08 on the log scale in every scenario, confounding or not (few
  events among 235 treated); coverage falls to 0.83–0.92. With rare negative controls and a small treated
  group, calibrate on the risk-difference scale.

## G26 (2026-12-05): a LASSO on binned covariates keeps the tail covariates, but under curved effects it keeps instruments and noise too, and matching gets worse

`experiments/checks/binned_selection.py` → `results/checks/binned_selection.csv` (rule fixed before the run). Outcome LASSO
(1-SE, controls) on the bias correction's basis (scaled covariate + treated-decile thresholds); no search,
equal weights, binned_t correction.

| Data | Kept: target covariates, ours → binned | Instruments / noise kept, binned | RMSE ours → binned (z) |
|---|---|---|---|
| 2×2, Pareto saturating | tail covariates: 0–100% (3 of 5 at 0%) → 100% | — | 0.140 → 0.135 (−1.2) |
| 2×2, Pareto loglinear | 12–100% → 100% | — | 0.113 → 0.111 (−0.5) |
| 2×2, lognormal cells | 100% → 100% | — | −1.5, −2.3 |
| Curved confounders (40 covariates) | strong confounders 1% → **100%** | **60% / 61%** | 0.163 → **0.238 (+8.1)** |
| Linear (40 covariates) | 100% → 100% | 9% / 2% | 0.100 → 0.105 (+2.3) |

- **Not adopted under the rule** (z > 2 in the curved and linear simulations). Each covariate enters through ~10
  columns, so noise covariates get ~10 chances. Lead: a group LASSO (one penalty per covariate).
- Our correction already rescues most of the curved case: ours keeps 1% of strong confounders and still has RMSE 0.163.

## G27 (2026-12-05): which patients the outcome LASSO uses (controls, treated, or all) makes no difference

`experiments/checks/selection_sample.py` → `results/checks/selection_sample.csv` (Narval; design fixed 2026-12-04). No search,
equal weights, binned_t correction; only the LASSO's sample differs. Paired z against controls, all |z| ≤ 1.5:
ACIC RMSE 0.210 / 0.200 / 0.197 (controls / treated / all), IHDP 0.401 / 0.406 / 0.392, IST 0.024 / 0.032 / 0.026
(50 treated: 0.048 / 0.057 / 0.047). The treated-only LASSO keeps nothing in 64% of IHDP and 91–97% of IST
datasets (falls back to all covariates). Controls-only stays: it needs no treated outcomes and ties the others.

## G28 (2026-12-05): a group LASSO keeps the right covariates without most of the noise, but accuracy does not improve; retention is not the bottleneck

Same check as G26 (`experiments/checks/binned_selection.py`, arm "group", added after G26; same data and rule). Group LASSO
(`src/estimators/group_lasso.py`, one penalty per covariate, orthonormalised groups, 1-SE) on the binned basis.

| Data | Kept, group LASSO | Instruments / noise kept | RMSE ours → group (z) |
|---|---|---|---|
| Curved confounders | strong confounders **100%** (ours 1%) | 22% / 12% (binned: 60% / 61%) | 0.163 → **0.236 (+9.0)** |
| Linear | 100% | 22% / 7% (ours 5% / 2%) | 0.100 → 0.103 (+0.8) |
| 2×2 cells | every tail covariate 100% | — | z −0.6 to +0.8 |

- **Not adopted** (z +9.0 under curved effects).
- With 15 instead of 29 covariates it is as bad as the plain binned LASSO, so the extra noise was not what hurt.
  Matching on the curved confounders themselves costs accuracy: the correction (all covariates, binned) already
  handles them, and each added matching covariate makes the matches worse on the others.
- So "keep every confounder" is the wrong target for this pipeline: keeping the tail covariates did not reduce error
  in any 2×2 cell either. The matching set should hold what the correction cannot fix.

## G29 (2026-12-05): tail heaviness, not only outcome shape, decides whether the search pays; the outcome-fit check ranks settings but not datasets

`docs/fedgm_tail2x2.md` (design fixed before the run), config `experiments/configs/tail2x2.py`, Narval, 4 cells × 100
ACIC-based datasets, ATT, binned_t correction. Paired z of the full search against no search (FedLW):

| Cell | RMSE no search → full search | z | Stop_k0.25_w2: z | Δr² |
|---|---|---|---|---|
| lognormal, keeps rising | 0.091 → 0.089 | −0.9 | +1.1 | 0.06 |
| lognormal, levels off | 0.087 → 0.079 | −2.5 | **+2.3** | 0.14 |
| Pareto, keeps rising | 0.105 → 0.088 | **−4.7** | −2.9 | 0.28 |
| Pareto, levels off | 0.153 → 0.110 | **−8.6** | −6.8 | 0.29 |

- The search helps in both Pareto cells, against the pre-run expectation (levels-off cells only). G20's "insurance
  when the outcome levels off" is revised: infinite-variance tails are the main trigger, shape a smaller one.
- Δr² (binned minus linear CV fit among controls) orders the four cells exactly as the gain; within a cell it does
  not predict the per-dataset gain (Spearman −0.05 to 0.25). A setting-level indicator; no threshold yet.
- Post-hoc, unpaired (G28's datasets): the gain comes from correcting LASSO-slope weights that the Pareto tail
  concentrates (79% on one covariate in Pareto-levels-off; equal weights beat FedLW there, 0.140 vs 0.153), not
  from the tail covariates the LASSO drops (G28: keeping them does not help).
- Stop_k0.25_w2 stops after about 3 rounds and is worse than no search in lognormal-levels-off; the same warm search
  run to the end matches the cold one. G19's stopping rule is not confirmed here.

## G30 (2026-12-05): confidence intervals, step 1: no candidate passes; ACIC's misses are mostly per-dataset bias

`experiments/checks/ci_candidates.py` → `results/checks/ci/{acic,ihdp,ist}.csv`, `docs/fedgm_ci.md` (design fixed before
the run). FedLW, binned_t correction; six variance candidates, with and without a bias allowance
|τ̂(binned_t) − τ̂(quad_ridge)|. Coverage without / with allowance:

| | cond | boot refit |
|---|---|---|
| ACIC (770) | 0.76 / 0.88 | 0.87 / **0.94** |
| IST, 235 / 50 treated | 0.93 / 0.94, 0.96 / 0.97 | 0.94 / 0.96, 0.97 / 0.98 |
| IHDP | **0.94** / 0.98 | 0.99 / 0.99 |

- None meets the rule (92–98% everywhere). Boot refit + allowance reaches it on ACIC and IST but is about 1.5x too
  wide on IHDP; `cond` is right on IHDP (sample-effect truth) and fails ACIC.
- ACIC draws a new outcome surface in every replication (checked in `aciccomp2016`), so within-setting spread is
  not variance; the earlier "SE 12% too small" (`docs/fedgm_ci.md` diagnosis) mixed bias into it. The allowance
  adds 7–12 points of coverage on ACIC, more than any change of variance formula.
- Next (proposal): a noise-only redraw check on ACIC to size the variance cleanly, then bias reduction or a
  calibrated allowance.

## G31 (2026-12-06): on ACIC with the outcome surface fixed, every SE is too large and bias is the real problem

`experiments/checks/ci_noise.py` → `results/checks/ci/acic_noise.csv` (Narval, design fixed before the run;
`docs/fedgm_ci.md` step 1b): ACIC replication 30 of the 77 settings, covariates, treatment and true outcomes fixed,
the N(0, 1) noise redrawn 40 times, whole pipeline per draw.

- **Variance:** SD of the centred error over the SE is 0.45–0.66 for all six candidates (`cond` 0.66, boot refit
  0.45); coverage of the dataset's own mean 99–100%. No candidate has the right size.
- **Bias:** median |bias| is 1.67 noise SDs (quartiles 0.79 / 3.07); 71% of datasets above 1. The allowance
  |binned_t − quad_ridge| tracks it loosely (Spearman 0.42) and is 65% of it on average. Coverage of the truth
  is as in step 1 (boot refit 0.87, with allowance 0.94): the too-wide SEs offset the bias. G30's "SE 12% too
  small" is reversed.
- **Post-hoc** (`experiments/checks/ci_noise_sigma.py`): `cond`'s nearest-neighbour noise variance is 6.2
  (treated) and 3.1 (controls) against the true 1, inflated by signal left in the residuals (treatment-effect
  heterogeneity among the treated, the correction's misfit); with the true variance `cond` is about right
  (spread / SE 1.15).
- Consequence for the CI work: shrink or bound the bias first (richer correction, calibrated allowance), and fix
  `cond`'s variance estimate; a different variance formula alone cannot give honest intervals on ACIC.

## G32 (2026-12-06): on heavy tails no zero- or one-round weighting replaces the search; G29's explanation is withdrawn

`experiments/configs/tail2x2_cap.py` (design fixed before the run; `docs/fedgm_tail2x2.md`, follow-up), Narval, same
400 datasets as G29 (FedLW reproduces exactly). Pareto cells, RMSE against full search 0.088 / 0.110:
FedLW 0.105 / 0.153; capped at 25% 0.104 / 0.149; at 20% 0.107 / 0.152; equal weights 0.117 / 0.148; one-round γ grid
0.105 / 0.142. Every arm is worse than the full search (z +4.7 to +9.0); the best recovers 26% of the gap. In the
lognormal cells capping at 25% ties FedLW; equal weights and the grid are worse (z up to +8.7).
- The search itself is needed on heavy tails. G29's post-hoc mechanism (weight concentration) is withdrawn:
  de-concentrating the weights recovers at most 13%.

## G33 (2026-12-06): ACIC's bias is the correction model's misfit; interactions do not fix it, and neither do treated-only variance models

`experiments/checks/ba_interactions.py`, `experiments/checks/ci_noise_sigma.py` (designs fixed before the runs;
`docs/fedgm_ci.md` step 2). On FedLW's matches, the true μ₀ as correction removes 93% of the bias (median |bias| / noise
SD 1.79 → 0.16; ACIC RMSE 0.229 → 0.064). Products of the top 5 / 10 selected covariates leave the bias unchanged
(ratio 0.99–1.00) and lower the RMSE by at most 4% (z −4.0); quad_ridge cuts the median bias 21%, RMSE not better.
None adopted. For `cond`, a forest of Y(1) on the treated alone lowers the treated noise estimate from 6.2 to 2.7
(truth 1), the controls' stays 3.2–4.8, and spread / SE reaches at most 0.74 (0.9–1.1 needed).
- One cause for both: the outcome models capture too little of ACIC's surfaces. Next lead: a more flexible private
  correction (treated-tree partitions filled by control leaf sums), checked for bias and variance together.

## G34 (2026-12-06): on heavy tails the site-local search keeps the full search's gain with one global round; short global searches and other objectives do not

`experiments/configs/tail2x2_rounds.py` (design fixed before the run; `docs/fedgm_tail2x2.md`, follow-up 2), Narval, the
400 datasets of G29 (full search reproduced exactly).
- **Site-local search** (each site searches on its own controls, one global round to pick the best proposal): recovers
  91% / 97% of the gap in the Pareto cells (z +0.7 / +0.4 against the full search), ties FedLW in the lognormal cells.
  The best fewer-round variant here, as on ACIC (G17). Its privacy cost is the sites' proposed weights, which E6/E7 do
  not measure.
- **Capped global searches:** 5 generations keep the gain in the Pareto cells (79%, 88%), but 1–10 generations are worse
  than no search in the lognormal cells (z up to +4.4 against FedLW); 20 is the smallest safe cap.
- **Objectives:** binned Wasserstein-1 and MMD are not better than max |SMD| (z +0.3 to +4.8); G15 does not extend
  to heavy tails.

## G35 (2026-12-06): under secure aggregation the whole search leaks no more than one round to the tracing attack

`experiments/privacy/e7_search_release.py`, `docs/privacy_e7.md` (design fixed before the run). E6's game and attack
replayed over every weighting the cold-start search evaluates (38–75 generations × 100), 80 datasets (IST, IHDP,
ACIC, Pareto 2×2). AUROC after the whole search 0.50–0.55 (means 0.50–0.53, decile shares 0.52–0.55), never above
the first round (0.51–0.56); TPR at 5% FPR 0.05–0.07. G23's one-round figure therefore stands for the full search,
for this attack and under secure aggregation. Not covered: differencing attacks across nearby weightings, the
site-local search's released proposals (G34), and the protocol without secure aggregation (E2/N18: most controls
re-identified).


## G36 (2026-12-06): LaLonde (PSID-1 part): the protocol reproduces the central pipeline exactly; the outcome LASSO leaves the treatment-side confounders unbalanced

`experiments/checks/lalonde_case.py`, `docs/lalonde_case.md` (design fixed before the run). NSW-DW treated (185) vs
PSID-1 (2,490) split into 5 sites at random or by prior earnings; seeds 0–19, placebo (re75) seeds 0–4. CPS-1,
the two-survey layout and centralized GenMatch wait for Narval.
- **Fidelity (all 5 layouts, CPS included):** pooled SDs and objective values from site messages match the central
  ones to ~1e-13 on 1,001 weightings, with identical matches and Δτ̂ = $0; the outcome LASSO from per-site, per-fold
  sums picks the same covariates in 100 / 100 (layout, seed) cases (slopes within $0.14 of sklearn's ~$500).
- **Balance:** the LASSO keeps education, re74, re75 (18 / 20 seeds) and drops age, black and married, which stay
  unbalanced (median |SMD| 1.32, 0.82, 1.27; age is worse than before matching, 1.01). The search on all 8 covariates
  (FedGM-all) brings every mean within 0.05 but leaves the share with zero 1974 earnings off by 0.65 SD (IPW 0.82):
  the zero inflation is not in the objective. Site-local search ≈ full search ≈ no search here (max |SMD| 1.23–1.32).
- **ATT:** ours $2,565–2,829, FedGM-all $1,321–1,331, IPW $1,759, AIPW $2,053; none flagged against $1,794 (SE $671).
- **Meta-analysis (single-arm):** by-earnings sites: one site −$19k, Q p ≈ 0, MetaLW −$2,606 (flagged), MetaAIPW
  $1,859. Random sites: MetaAIPW $2,142 (Q p 0.66) but MetaLW $4,466, flagged in all 20 seeds: matching inside
  500-control sites is far worse than matching on the pooled controls (FedLW $2,829).
- **Placebo (re75, truth 0):** fails for every method with an SE: ours +$1,343–1,417 (CI excludes 0 in 60–80% of
  seeds), FedGM-all −$1,900, IPW −$3,023, AIPW −$2,480 (100%), as Imbens & Xu report for these data.
- For the paper: real-data support for the federated protocol's exactness; a warning that outcome-only selection
  drops strong treatment-side confounders when overlap is poor (here the matched age gap grows).

## G37 (2026-12-07): the raw-|SMD| union fixes LaLonde's balance at the price of instruments; lambda.min and w1_binned do not help

`docs/fedgm_selection.md` Part V (rule fixed before the run). Equal weights, no search, binned_t; benchmarks ACIC
1,540, 2×2 400 (Narval), IST 200, IHDP 100; G22's roles design 400; LaLonde PSID-1 / CPS-1 × 20 seeds.
- **Union with raw |SMD| > 0.5:** benchmarks never worse (ACIC z −1.7; it adds a covariate in 7% of ACIC and 8% of
  IST datasets, never in the 2×2 or IHDP). LaLonde: adds age, black, married, nodegree; FedGM's max |SMD| over the
  8 covariates 1.32 → 0.19 (PSID-1), 2.10 → 0.17 (CPS-1). Roles design: instruments kept 6%, 23%, 59%, 73% (ours
  2–9%); RMSE z +2.6 at ρ = 0.5, 235 treated. Not the default; the documented fallback under poor overlap.
- **lambda.min:** ACIC z +2.4, 2×2 z +7.5; keeps 29–50% of instruments and noise. Rejected.
- **w1_binned on all 8 LaLonde covariates:** zero-earnings gap 0.62 / 0.35 SD vs 0.65 / 0.22 with max |SMD|. Does
  not close it; centralized GenMatch leaves 0.44 / 0.30 despite its KS fitness. No point-mass guideline.

## G38 (2026-12-07): LaLonde complete: our search on all covariates balances as well as GenMatch; site-by-site matching fails only with small sites

`docs/lalonde_case.md` part 2 (CPS-1 and both-survey layouts, 20 seeds; centralized GenMatch, D&S settings, 5 seeds;
Narval).
- **Balance:** FedGM-all's max |SMD| over the 8 covariates is 0.05 / 0.01 / 0.00 (PSID-1 / CPS-1 / both) vs
  GenMatch's 0.15 / 0.03 / 0.03 and IPW's 0.08 / 0.06 / 0.05. All leave the 1974 zero-earnings gap (FedGM-all
  0.65 / 0.21 / 0.33, GenMatch 0.44 / 0.30 / 0.19, IPW 0.82 / 0.65 / 0.66 SD). With the outcome LASSO, black stays
  unbalanced on CPS-1 (2.09): G37's union is the fallback.
- **GenMatch reproduction:** CPS-1 $1,541 (seed range 1,151–1,692) vs D&S $1,734; PSID-1 $288 vs $1,045, with
  balance p-values 0.000–0.005 vs D&S's 0.029 (as genmatch-lalonde, N6).
- **Meta-analysis:** with random CPS-1 sites of ~3,200 controls the matching meta-analysis agrees with pooled
  matching (MetaLW $1,418, Q p 0.60); with PSID-1 sites of ~500 it fails ($4,466). Under earnings layouts both
  meta-analyses break (Q p ≈ 0). The case for pooling controls: sparse or covariate-shifted sites.
- **Placebo (re75)** fails almost everywhere; the only pass (80% of seeds) is ours with selection on both
  surveys pooled.
