# Findings: FedDSM (side project)

Federated double-score matching (our method): match on (logit ê, cross-fitted prognostic
score) with every model fitted from per-site sums. Code: `src/estimators/feddsm.py`,
`src/estimators/flex_outcome.py` (its centralized forest references),
`src/privacy/feddsm_attacks.py`.

New entries: **D1, D2, …**, dated, newest last. Findings that concern both projects or
the shared datasets and baselines go in `docs/findings.md` (N21 onwards); Fed-GenMatch's
in `docs/findings_fedgm.md`.

## Earlier entries (in `docs/findings.md`, not moved)
- N4–N9: from equal-outcome-model matching to FedDSM; authors' DGPs, LaLonde, ACIC 2016
- N10–N13: ACIC 2016 against flexible centralized AIPW; forest, tuned and binned scores
- N16: centralized R GenMatch vs FedDSM on IST and ACIC ATT
- N19: what FedDSM's messages reveal (privacy E2b). Its "reconstructs no covariate
  values" covers only the attacks run there. Solving the per-fold B'B does reconstruct
  records and outcomes: D2.

Design and inference notes: `docs/feddsm_protocol.md`, `docs/feddsm_inference.md`.

## D1 (2026-11-19, ACIC revised 2026-11-20): coverage of the IF SE: nominal where the estimate is unbiased; ACIC undercovers from per-dataset bias

The SE: `docs/feddsm_inference.md` candidate A (plug-in influence function; matches and
both scores treated as fixed), in `feddsm.py` since commit a3191836. Run:
`experiments/feddsm_se_runs.sh` → `results/feddsm_se/<config>`. These are the original
configs and seeds: τ̂ is identical to the committed runs, and only the SE is new.
Summary: `experiments/checks/feddsm_se_summary.py` → `coverage.csv` (per scenario)
and `coverage_by_family.csv` (rows pooled per family). FedDSM (bias-adjusted), 95%
normal CI; MC SE of coverage in brackets.

| Family (reps) | Estimand | PS | Coverage | Median SE/SD | Reading |
|---|---|---|---|---|---|
| Khellaf DGPs A/B, 6 scenarios (100) | ATE | x / site / khellaf | 96.7 / 95.8 / 96.8% (0.7–1.0) | 1.06 | nominal |
| | ATT | x / site / khellaf | 95.5 / 95.7 / 96.0% (0.8) | 1.02 | nominal |
| IHDP (100) | ATE | site / khellaf | 97 / 98% (1.4–1.7) | 1.8–1.9 | conservative: fixed design, truth = sample ATE |
| | ATT | site / khellaf | 99 / 96% (1.0–2.0) | 1.1–1.6 | conservative |
| IST obs_good, obs_poor, obs_site (100 each) | ATE | site | 96.3% (1.1) | 1.07 | nominal |
| | | x | 92.0% (1.6) | 1.04 | obs_site 82%: bias/SD −1.4, the PS omits the site confounder |
| | ATT | site | 95.3% (1.2) | 1.06 | nominal |
| | | x | 86.7% (2.0) | 1.03 | obs_site 72%: the same bias |
| IST single_arm (100) | ATT | x | 91% (2.9) | 0.94 | slightly low, within 1.4 MC SE of 95% |
| Long-tailed, 5 scenarios (100) | ATT | x | 97.0% (0.8) | 0.96 (0.90–1.08) | nominal; t3_observed 99% with bias/SD −0.9, because its large negative errors come with large SEs (corr. −0.91) |
| IST real treatment (100) | ATE / ATT | x, site | 93 / 98% | 0.93–1.04 | noisy reference (SE 0.6–0.7 pp): not a check of the SE |
| **ACIC 2016, 77 settings (20)** | **ATT** | x | **68.2% (1.2)** | **0.53 (0.27–1.47)** | **undercovers** |
| **ACIC 2016** | **ATE** | x | **63.8% (1.2)** | **0.42 (0.05–1.43)** | **undercovers** |

- **Where the SE's spread matches, coverage is nominal**, including at poor local overlap,
  with no local overlap, at poor global overlap (IST obs_poor), and on long-tailed
  covariates. The only failures with a correct PS are on ACIC.
- **IST obs_site with ps = x** shows the SE does not hide a misspecified PS. The SE is
  right (SE/SD 1.0–1.1), but the estimate is biased, as N14 showed. ps = site restores
  nominal coverage.
- **ACIC: the first reading, withdrawn (2026-11-20).** The first reading ("the SE
  is too small, not the estimate too biased"; "the missing variance comes with the bias
  adjustment", from FedDSM-noBA's SE/SD of about 1.0) is **withdrawn**. ACIC draws a new
  response surface in every replication (correlation of mu0 between replications
  0.06-0.45, checked on settings 1 and 20), so the spread over a setting's 20
  replications includes each surface's own matching bias, which no SE covers. The first
  reading averaged the bias over replications ("92% coverage with a correct SE") and so
  counted those per-surface biases as variance. FedDSM-noBA's SE/SD of 1.0 says
  nothing either: elsewhere its SE is 3.5-13 times its SD.
- **ACIC: the cause is per-dataset bias, not a small SE (conditional check, 2026-11-20).**
  `experiments/checks/feddsm_acic_conditional.py` holds each dataset fixed (X, sites, W,
  μ0, μ1, folds) and redraws only the outcome noise 50 times (residuals resampled); 11
  settings (1, 8, …, 71) × replications 0–3 = 44 datasets per estimand
  (`results/checks/feddsm_acic_conditional/summary.csv`). FedDSM:

  | | SE / conditional SD, median (range) | \|bias\| / conditional SD, median | \|bias\| / SE, median | datasets with \|bias\| > 1.96 SE | coverage over redraws |
  |---|---|---|---|---|---|
  | ATT | 2.97 (1.40–5.24) | 2.88 | 0.99 | 32% | 66.5% |
  | ATE | 2.66 (0.71–4.45) | 2.54 | 1.07 | 39% | 60.7% |

  - The SE is larger than the noise-only SD in every ATT dataset and in 42 of 44 ATE
    datasets. It is not too small for the noise. (A ratio above 1 is expected: the
    conditional SD leaves out the sampling variation of the units themselves, which the
    IF SE includes.)
  - Coverage is all or nothing per dataset. Half the datasets cover in ≥ 95% of redraws,
    and a quarter almost never cover (correlation of |bias|/SD with coverage −0.83 / −0.88).
    The datasets that fail are the ones whose matching bias exceeds about 2 SEs. That
    bias is fixed for a given response surface, so no SE can cover it.
  - This explains D1's ACIC row. The spread over replications (SE/SD 0.42–0.53) includes
    the per-surface biases, which change sign across surfaces.
  - The bias is FedDSM's quadratic prognostic score missing ACIC's non-linear surfaces,
    as N10/N11 showed. Forest scores close most of the gap, and "binned" closes 43% / 58%
    (N13). The fix is a better score, not a different SE.
  - The coverage on the competition's original outcome is 64% (ATT) and 66% (ATE),
    in line with D1's pooled 68% / 64%.
  - FedDSM-noBA: its SE is 4–5× the conditional SD, and coverage over redraws is 78–79%.
    The SE is still unusable (see below).
- FedDSM-noBA's SE is not usable: from 1.0 to 13 times its SD (Khellaf 3.5, IHDP 11.5),
  because without the adjustment the plug-in residual is the outcome's full variation.
  Report the SE for FedDSM only.
- Scope: IF SE A only; candidate C (multiplier bootstrap) not run. ACIC: 20 reps per
  setting, so the per-setting numbers are noisy; the pooled 1,540 rows are not.

## D2 (2026-11-20): FedDSM v0's per-(site, fold) sums give away whole cells: members and outcomes

Closes N19's open point ("solving the per-fold B'B for records is untested"). Privacy E2c:
`experiments/privacy/e2c_feddsm_records.py`, attack in `src/privacy/feddsm_attacks.py`
(`cell_membership`, `cell_outcomes`); rows and `cells.csv` in
`results/privacy/e2c_feddsm_records/`.

**Threat model.** As E2b (`docs/privacy_e2b.md`). The attacker sees what v0 releases for
each control site and cross-fitting fold: B'B and B'Y on the 38-column prognostic basis
(31 covariates, squares and products of the 3 continuous ones, intercept). The attacker
knows the IST population's covariates (public trial data), but not who is in the dataset
or in the cell.

**Attack.**
- Members: an integer program over the site's population patients (518–5,784
  candidates), Σ z_i vech(b_i b_iᵀ) = vech(B'B), z binary (HiGHS via scipy `milp`).
- Outcomes: with the members found, Σ y_i b_i = B'Y with y binary.
- Uniqueness is checked with the truth, as evaluation only: maximize the disagreement
  with the true answer under the same constraints. 0 means the sums allow no other answer.
- Budget: 15 min per cell.

**Data.** IST single_arm, datasets 0–4: 9 control sites × 5 folds = 45 cells each, about
2,760 control patients. All 175 cells of up to 80 patients were attempted. The 20 larger
cells (sites 0 and 1: 116–233 patients) were attempted in datasets 0–1 only.

| Cell size | Cells | Patients | Members found exactly | Unique | Outcomes found exactly | Median time |
|---|---|---|---|---|---|---|
| ≤ 38 (the basis size) | 150 | 3,558 | 100% | 100% | 100% of patients | 0.2 s |
| 39–80 | 25 | 1,556 | 100% | 100% | 100% | 4 s |
| 81–150 | 10 | 1,190 | 5 of 10 (13 s – 13 min) | 4 of 10 | 50% | 15 min (limit) |
| > 150 | 10 | 2,303 | 0 (time limit) | — | — | 15 min (limit) |

- **Every cell the solver finished was exact**: 180 of 180, with the right patients, the
  right covariate rows and every 6-month death (1,184 deaths). In 179 of them no other
  answer fits the sums. The exception swaps two patients whose covariates are identical
  (the site has 4 duplicated rows), so the records are still exact.
- **41% of all control patients** (5,706 of 13,822, over the 5 datasets) were recovered
  with their outcome. That includes every patient at the 7 smaller sites. The rest are
  the two large sites' cells, which were either beyond the 15-min budget or not
  attempted.
- **The outcomes are unique even in cells larger than the basis**, where B'Y alone would
  have many real-valued solutions: binary y leaves only one.
- **Size is not a protection.** The large cells failed on this budget, not because the
  sums allow other answers. A 116-patient cell took 13 min, and another took 39 s. A
  longer run or a better solver may well finish the rest. They should be counted as
  "not yet attacked", not "safe".
- **Tooling note.** In the first pass, HiGHS's presolve reported 40 small cells
  "infeasible", although the true members satisfy the sums exactly. `_milp_equal` now
  retries without presolve, and those cells were redone (`--retry-infeasible`; the
  `retried_without_presolve` column). 39 then solved exactly, in about 1 s; the 40th, a
  122-patient cell, timed out.

**Consequence.** v0's per-(site, fold) sums are a release of the cell's records. This
holds whenever the attacker knows the population's covariates, and it also exposes
outcomes, which FedDSM's estimate never sends (D1's "outcomes never leave a site" is
true of the estimate, not of the prognostic fit). The v1 protocol must not release
per-site cells: the cross-fitted fit needs only the per-fold totals over sites, so those
should go through secure aggregation (`docs/feddsm_protocol.md`). Whether totals over
about 550 patients per fold resist the same attack is not measured. The > 150 band only
shows the solver running out of time, which is not evidence of safety.

## D3 (2026-11-20): pooling the prognostic sums across sites cuts membership inference, but does not remove it

The protection for D2. The cross-fitted prognostic fit needs only each fold's sums
totalled over the control sites: the fit for fold f uses the other folds' totals. Under
secure aggregation the coordinator therefore learns 5 fold totals of about 550 patients,
not 45 per-(site, fold) cells. E2d: `experiments/privacy/e2d_feddsm_pooled_folds.py` →
`results/privacy/e2d_feddsm_pooled_folds/` runs E2b's tracing attack (N19) on both
releases, with E2b's 10 datasets, seeds and pools. Its per-cell rows equal E2b's
(450 of 450 AUROCs identical).

| Release of the prognostic sums | Releases | Patients each | AUROC, median (max) | TPR at 1% FPR, median (max) | ε lower bound at 1% FPR |
|---|---|---|---|---|---|
| per-(site, fold) cell, ≤ 30 patients (v0) | 289 | 17–30 | 0.94 (0.98) | 30% (67%) | 3.4 |
| cell, 31–150 | 111 | 31–130 | 0.86 (0.93) | 10% (39%) | 2.3 |
| cell, > 150 | 50 | 221–234 | 0.79 (0.83) | 5% (9%) | 1.6 |
| **fold total over all sites (v1)** | 50 | 545–564 | **0.69 (0.71)** | **2.8% (4.7%)** | **1.0** |

- Pooling removes the small cells, which were the worst releases. Against the cells most
  patients are in (≤ 30), the attacker's TPR at 1% FPR falls from 30% to 2.8%.
- **It is not a guarantee.** At AUROC 0.69, an attacker who holds a patient's record can
  still tell members from non-members better than chance. The totals are still 676
  numbers about 550 patients, and D_eff/n ≈ 1.2 keeps the tracing signal (Gaussian
  prediction 0.78; observed 0.69). A formal bound needs noise on the totals (DP) or
  fewer released numbers, at a cost in accuracy that is not measured.
- **Not measured:**
  - Record reconstruction from the totals. D2's attack already times out above 150
    patients, so a time-out here would show nothing.
  - The PS Newton sums, which are still per site (N19: AUROC 0.66–0.80). Pooling them
    too is the same change.
  - The scores sent to the matcher (N19: they link every control to its record when
    the attacker holds the site's records). That is v1's secure matching, not this
    protection.
- Accuracy is unchanged by construction: the totals give the same fits, so τ̂ and the SE
  are identical.
