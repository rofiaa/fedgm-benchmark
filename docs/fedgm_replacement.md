# Fed-GenMatch: 1 or 4 matches, with or without replacement (design fixed 2026-11-26, before the run)

## Question

Bret's derivation allows 1:m matching **without** replacement: one global assignment
(min-cost flow), each treated unit gets m distinct controls, each control is used at most
once. Our pipeline uses m = 4 **with** replacement (each treated unit's 4 nearest
controls). Earlier evidence changed two things at once or was in Bret's pipeline:
- G1: replacement alone at m = 1 changed nothing (Bret's pipeline);
- G6: 1:1 without → 4 with replacement improved IST at 50 treated (Bret's pipeline);
- 4 matches without replacement was never run.

This separates the two factors in **our** pipeline: is the gain from m = 4, and does
replacement cost or gain accuracy at m = 4?

## Arms (only `m` and `reuse` change)

Pipeline: the phase-2 search arm `fgms_sel` (strict outcome LASSO with the all-X fallback,
pooled diagonal normaliser, fixed pooled SMD denominator, GA, bias adjustment with
`binned_t`; estimands FedGM and FedMaha, w = 1). Same dataset seed (`same_seed`), so the
same selection and GA start.

| Arm | m | Replacement |
|---|---|---|
| `fgms_sel` (baseline, existing rows in `results/prog_e2e_<fam>_search`) | 4 | with |
| `rp_m4_wor` | 4 | without (Bret's assignment at m = 4) |
| `rp_m1_wr` | 1 | with |
| `rp_m1_wor` | 1 | without (Bret's assignment at m = 1) |

Data: IST `single_arm` (235 treated, 2,765 controls) and `single_arm_nt50` reps 350–449
(Narval); IHDP reps 0–99 (local; 139 treated, 608 controls, so m = 4 without replacement
uses 556 of 608 controls); ACIC reps 30–49 (Narval, after the normaliser run).

Feasibility (measured before the run): without replacement needs n_c ≥ m·n_t.
ACIC: m = 1 feasible on ≈ 55% of datasets, m = 4 on ≈ 3% (2 settings). Infeasible
datasets give error rows and are reported as counts, not dropped silently.

## Tests (paired, `FedGM-BA@binned_t` primary, FedMaha-BA@binned_t secondary)

1. **Replacement at m = 4** (`rp_m4_wor` vs `fgms_sel`): IST both cohorts, IHDP; ACIC
   only as a feasibility count (too few datasets for a test).
2. **Number of matches with replacement** (`rp_m1_wr` vs `fgms_sel`): all families.
3. **Replacement at m = 1** (`rp_m1_wor` vs `rp_m1_wr`): IST, IHDP, ACIC on the feasible
   datasets.
Also: distinct controls used, max |SMD|, KS, search evaluations. IST/IHDP: paired
squared-error z; ACIC: log RMSE ratio over settings (as in the normaliser comparison),
restricted to settings where both arms are defined.

**Reading rule, fixed now.** With replacement stays the default: without replacement is
infeasible on 97% of ACIC datasets at m = 4 and needs a cross-site global assignment
(the distance matrix that let us re-identify 98% of controls). The run measures what that
choice costs:
- if `rp_m4_wor` is better than `fgms_sel` (z < −2) on IST or IHDP, report it as an
  accuracy cost of replacement where without replacement is feasible;
- a tie (|z| ≤ 2) means replacement costs nothing where both are possible;
- test 2 attributes the m = 4 gain in our pipeline (with bias adjustment and selection),
  which G6 measured only in Bret's.

Expectations: test 1 a tie on IST (11.8 controls per treated), worse without replacement
on IHDP (forced to use 91% of the controls); test 2 m = 4 better at 50 treated; test 3 a
tie (G1).

Configs: `experiments/configs/fedgm_replacement_{acic,ist,ihdp}.py`
(`prog_e2e_common.replacement_configs`); out `results/fedgm_replacement_<fam>`.

## Results

`python -m experiments.compare_fedgm_replacement` → `results/fedgm_replacement_<fam>/tests.csv`.

**IHDP (2026-11-26, reps 0–99, all four arms defined on all 100).** z < 0 = the first arm
lower; RMSE of FedGM-BA@bt (FedMaha-BA@bt in brackets).

| Test | RMSE | z | max \|SMD\| (z) | distinct controls |
|---|---|---|---|---|
| 1. m = 4: without vs with replacement | 0.369 vs 0.542 (0.366 vs 0.359) | −1.2 (+0.1) | 0.350 vs 0.419 (−1.8; w = 1 −2.2) | 556 vs 307 |
| 2. with replacement: m = 1 vs m = 4 | 0.571 vs 0.542 (0.469 vs 0.359) | +0.7 (+1.6) | 0.519 vs 0.419 (+5.7) | 113 vs 307 |
| 3. m = 1: without vs with replacement | 0.540 vs 0.571 (0.443 vs 0.469) | −0.5 (−0.4) | 0.423 vs 0.519 (−4.0) | 139 vs 113 |

- Accuracy: no test reaches |z| = 2 on IHDP. The search arm's 0.542 is driven by one
  dataset (G10).
- Balance: m = 4 balances better than m = 1 (test 2), and without replacement balances
  better than with (tests 1, 3; max KS the same direction), contrary to the expectation
  that using 91% of the controls would force poor matches. With replacement concentrates
  weight on fewer controls (307 distinct for 556 slots).
- IST (Narval 10665375) and ACIC pending.

**ACIC feasibility (2026-11-26, reps 30–49, 1,540 datasets, n_c vs m·n_t):** without
replacement, 1:1 is possible on 863 (56%), 1:4 on 21 (1.4%). So on ACIC the m = 4
replacement question has no answer: without replacement is not an option there.

**IST, local run (2026-11-26).** Narval's connection dropped before `rp_ist` (10665375) ran.
The GA search is not bit-identical across machines (a local rerun of `fgms_sel` on IST
reps 350–351 differs from Narval's by up to 0.6 pp; FedDSM-bt reproduces to 1e-16), so a
local arm cannot be paired with Narval's baseline. `fedgm_replacement_ist_local.py` runs
the baseline `fgms_sel` and the three arms together locally, reps 350–449
(`results/fedgm_replacement_ist_local`). If Narval's `rp_ist` also completes, it is a
second, independent copy; the local run is the one paired with its own baseline.

**IST results (local run, 2026-11-26, reps 350–449 per cohort, all four arms defined on
all 200 datasets).** RMSE of FedGM-BA@bt (FedMaha-BA@bt in brackets), 235 / 50 treated.
The local baseline reproduces Narval's within GA noise (RMSE 0.0243 vs 0.0245; 0.0500 vs
0.0483; median |Δτ̂| 0.5 pp).

| Test | 235 treated: RMSE, z | 50 treated: RMSE, z | max \|SMD\| z (235 / 50) | distinct controls (235 / 50) |
|---|---|---|---|---|
| 1. m = 4: without vs with replacement | 0.023 vs 0.024, −1.3 (−0.5) | 0.047 vs 0.050, −1.8 (−0.9) | +0.0 / −3.6 (Maha +11.7 / −3.2) | 952 vs 517 / 200 vs 166 |
| 2. with replacement: m = 1 vs m = 4 | 0.033 vs 0.024, **+3.7** (**+3.9**) | 0.060 vs 0.050, **+2.9** (**+3.6**) | +5.2 / +8.2 | 147 vs 517 / 44 vs 166 |
| 3. m = 1: without vs with replacement | 0.027 vs 0.033, **−2.8** (**−3.3**) | 0.058 vs 0.060, −0.9 (−0.5) | −6.1 / −2.0 | 238 vs 147 / 50 vs 44 |

Read by the rule fixed above:
- **Test 1 (replacement at m = 4): a tie** on both cohorts and IHDP (|z| ≤ 2). Replacement
  costs nothing detectable where both are possible; with replacement stays the default.
  Without replacement is slightly ahead in every cohort (z −1.2, −1.3, −1.8), so a
  pooled read would lean that way; not a decision under the rule.
- **Test 2 (m = 4 vs m = 1, with replacement): m = 4 is better on IST**, both cohorts
  and both estimands (z +2.9 to +3.9; RMSE −27% / −17%). On IHDP it ties (+0.7, +1.6).
  The G6 gain reproduces in our pipeline (selection + bias adjustment).
- **Test 3 (replacement at m = 1):** without replacement is better at 235 treated
  (z −2.8 / −3.3), a tie at 50 and on IHDP. Contrary to G1 (Bret's pipeline, no bias
  adjustment), in our pipeline 1:1 with replacement reuses few controls (147 for 235
  slots) and balances worse. Moot for the default (m = 4).
- Search cost (median evaluations, 235 / 50): base 4,050 / 3,000; m = 4 without 3,650 /
  3,200; m = 1 ≈ 2,900 / 1,650.
- ACIC: not run (Narval unreachable); only test 2 and test 3 on 56% of datasets are
  possible there.

**Narval copy of IST (`results/fedgm_replacement_ist`, job 10665375; fetched 2026-12-02).**
It completed. Against the local copy (4,800 matched rows):
- the covariate selections are identical on every dataset;
- yet only 16% of estimates are bit-identical. Equal-weight matching (FedMaha) already
  differs on 21% of datasets, by a median 0.004 (about one swapped match on a 0/1 outcome),
  most likely ties among IST's binary covariates broken differently by each machine's
  floating point. The prognostic scores differ in the last digits; the search amplifies
  both.
- RMSEs agree within Monte Carlo error (e.g. m = 4 without replacement: 0.0224 vs 0.0228
  at 235 treated, 0.0484 vs 0.0475 at 50).

Conclusion: paired comparisons must use rows from one machine, as this doc already does
(the local run is paired with its own local baseline). Conclusions unchanged.
