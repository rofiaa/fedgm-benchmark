# Fed-GenMatch objective: does the SMD denominator distort distributional balance? (design fixed 2026-11-24, before the run)

## Question

The draft's eq. 11 puts the matched controls' variance s_c²(W) in the SMD denominator,
so the search can lower |SMD| by spreading the matched controls out (the user's note to
Bret, 2026-11-23). G4 fixed the denominator (pooled SD before matching) and saw balance
improve and RMSE unchanged on IST. It did not measure variance balance or whole
distributions.

A proposal (2026-11-24) was to add a variance penalty to the objective,
L(W) = max_j |SMD_j| + λ max_j |log VR_j(W)|. The decision was to **measure first**, and
to add the penalty only if the measurement shows a problem:
- a penalty adds a tuning parameter λ;
- in the federated protocol it needs each site's matched-control Σx² at every
  evaluation (thousands of rounds; matched-set sums leak, N18);
- a diagnostic at the end is one release.

This ablation changes **one thing**, the denominator; everything else is identical
(data, seeds, normaliser, selection, matching constraints, GA). The diagnostics are
computed from the final match only (tested: they do not change any estimate or the
search).

## Diagnostics (`src/estimators/balance.match_diagnostics`, result extras `diag_*`)

Variance ratio VR_j = weighted treated variance / weighted matched-control variance
(controls weighted by their match counts).
- **VR is reported for continuous covariates only.** For a binary covariate, VR is a
  function of the two proportions, which the SMD already covers.
- `diag_vr_out`: share of continuous covariates with VR outside [0.5, 2] (the usual
  rule of thumb; Rubin 2001, Austin 2009).
- `diag_vr_logmean`: mean_j log VR_j, signed. A value < 0 means the matched controls are
  more spread out than the treated, which is the direction eq. 11 rewards.
- `diag_vr_worst`: max_j max(VR_j, 1/VR_j).
- `diag_ks_max`, `diag_ks_mean`: weighted Kolmogorov–Smirnov statistic over all
  covariates (for a binary covariate it equals |difference in proportions|). It is the
  whole-distribution check for long-tailed covariates, and R's GenMatch balances on KS
  by default.

**IST has only 3 continuous covariates (of 31)**, so its VR diagnostics carry little
information; ACIC (more continuous covariates, many long-tailed) is the deciding family.

## Part I: Bret's design (N15/G4), IST single-arm

Config `experiments/configs/fedgm_objective.py`, reps 0–99, `single_arm` (≈ 235 treated)
and `single_arm_nt50`. S_t normaliser, 1:1 without replacement, all 31 covariates.
- **A** = draft (eq. 11 denominator), config id `fedgm_treated_raw`.
- **B** = fixed pooled denominator, `fgs_den_all`.
- **References:** FedMaha (w = 1: same normaliser and matching, no search) and FedDSM
  (`feddsm_x`).

The config ids, datasets and seeds are those of `results/fedgm_ablation` and
`results/fedgm_select_fix`, so the run must reproduce their estimates exactly (checked
on rep 0 before launch: identical). The rerun only adds the diagnostics.

## Part II: the current design, ACIC and IST

`experiments/configs/prog_e2e_common.search_configs` (the phase-2 search run, extended
before submission):
- **B′** = `fgms_sel`: 4 matches with replacement, pooled-diagonal normaliser, strict
  outcome LASSO with the all-X fallback, fixed denominator. Bias adjustment with
  `binned_t` (`FedGM-BA@binned_t`) is the primary estimand.
- **A′** = `fgms_sel_dm`: the same arm with eq. 11's denominator. It uses the same
  dataset seed, so the same selection and the same GA start.
- **References:** FedMaha (w = 1) on the same selection (inside each arm), and FedDSM-`bt`
  (`dsm_bt`; same seed as the phase-2 fast run, so the same estimate).
- **Data:** ACIC reps 30–49 (1,540 datasets) and IST `single_arm` / `single_arm_nt50`
  reps 350–449, on Narval.

## Tests (z < 0 = the first arm is lower)

Paired over datasets for IST. For ACIC: mean per setting, then paired over the 77
settings (as phase 2). |z| > 2 = a difference.

- **Q1. Does eq. 11 distort variances?** A vs B, and A′ vs B′, on `diag_vr_logmean`,
  `diag_vr_out`, log `diag_vr_worst` and `diag_ks_max`.
- **Q2. Does the search under the fixed denominator distort them?** B′ vs FedMaha
  (w = 1), and B′ vs FedDSM-`bt`, same four diagnostics.
- **Q3. Accuracy.** A′ vs B′ on `FedGM-BA@binned_t`:
  - ACIC: log RMSE ratio over settings;
  - IST: paired squared-error z;
  - Part I: A vs B on FedGM (the G4 comparison, now with the diagnostics).
- **Trigger for a variance-penalty variant (C), fixed now.** C is built and tested only
  if, on ACIC, B′ is worse than **both** references on `diag_vr_out`, with:
  - z > +2 against each; and
  - a mean difference of at least 0.05 (one continuous covariate in 20 pushed outside
    [0.5, 2]).

  Otherwise variance balance and KS stay reported metrics, not objective terms.
  - If A′ is worse than B′ (Q1), that confirms the gaming, but it does not trigger C:
    B′ already removes the incentive.
  - If C is triggered, it gets its own design (λ chosen on reps 0–19, tested on fresh
    reps), and its federated cost (matched Σx² per evaluation) is part of the decision.
- **Multiplicity:** about 30 tests; 1–2 with |z| > 2 by chance. Q1 and Q2 conclusions
  need the same sign on ACIC and IST, or |z| > 3.

## Expectations (written down so the result can contradict them)

- **Q1:** A is more spread out than B (`diag_vr_logmean` lower), but only slightly: G4
  found the draft's objective 6% below its true max |SMD| at 235 treated.
- **Q2:** B′'s variance balance is no worse than w = 1, because the search only reweights
  covariates and has no variance term to game. No trigger.
- **Q3:** A′ ≈ B′ in RMSE, as in G4.

## Cost

- **Part I:** about 3 h locally (7 workers).
- **Part II:**
  - ACIC: one task per dataset with A′, B′ and FedDSM-`bt`, about 0.3–0.8 h each (G7's
    strict-LASSO arm: median 0.12 h, max 0.39 h).
  - IST: 200 tasks.

## Result, Part I (2026-11-24): IST, Bret's design

Run `results/fedgm_objective` (200 datasets); tests `experiments/compare_fedgm_objective.py`
→ `results/fedgm_objective/tests.csv`. **Reproduction: every estimate equals the stored
one (1,400 of 1,400 rows, max difference 0)**, so the run only added the diagnostics.
Means over datasets; z paired; 235 / 50 treated.

| Test | Diagnostic | 235 treated | 50 treated |
|---|---|---|---|
| Q1 A vs B | mean log VR | 0.205 vs 0.201 (z +0.9) | 0.300 vs 0.290 (+0.9) |
| | share VR outside [0.5, 2] | 0 vs 0 | 0.080 vs 0.047 (+1.8) |
| | max KS | 0.102 vs 0.100 (+1.5) | **0.172 vs 0.158 (+4.0)** |
| | mean KS | 0.019 vs 0.019 (−0.4) | 0.031 vs 0.029 (+2.6) |
| Q2 B vs w = 1 | share VR outside | **0 vs 0.237 (−15.6)** | **0.047 vs 0.280 (−11.8)** |
| | max KS | **0.100 vs 0.247 (−48.9)** | **0.158 vs 0.266 (−19.3)** |
| Q2 B vs FedDSM | mean log VR | 0.201 vs 0.155 (+8.5) | 0.290 vs 0.181 (+10.8) |
| | share VR outside | 0 vs 0 | 0.047 vs 0.023 (+2.0) |
| | max KS | 0.100 vs 0.101 (−0.4) | 0.158 vs 0.146 (+3.7) |
| Q3 A vs B | RMSE (pp) | 3.0 vs 2.9 (+0.5) | 6.7 vs 6.0 (+2.0) |

- **No variance inflation on the continuous covariates.**
  - Mean log VR is positive in every arm, A included: the matched controls are *less*
    spread out than the treated, not more.
  - A and B do not differ on it (z +0.9 in both scenarios).
  - The direction eq. 11 rewards (log VR < 0) does not appear.
- **The draft is worse on whole distributions at 50 treated** (max KS +4.0, mean KS
  +2.6). IST's covariates are mostly binary. For a binary covariate the KS equals the
  difference in proportions, and "spreading out" the matched controls means moving
  their proportion toward 0.5, which changes the mean too. So the gaming shows up in
  the binary covariates' means, which the VR diagnostic (continuous only) cannot see.
  This is an interpretation: per-covariate KS was not stored.
- **The search improves variance and distributional balance; it does not distort
  them.** Against w = 1, the fixed-denominator search lowers the share of VR outside
  [0.5, 2] from 0.24 to 0, and max KS from 0.25 to 0.10 (z −12 to −49).
- **Against FedDSM:**
  - B's matched controls are more under-dispersed (mean log VR higher, z +8.5 / +10.8).
  - At 50 treated, B is slightly worse on max KS (+3.7) and VR share (+2.0).
  - Small in absolute terms: 0.047 vs 0.023 of 3 continuous covariates.
- **Q3 repeats G4's comparison on the same data:** 6.7 vs 6.0 pp at 50 treated,
  z +2.0. It is not new evidence.
- **Trigger:** decided on ACIC (Part II). Nothing in Part I points to a variance
  problem under the fixed denominator.

## Part III: treated SD vs pooled SD (design fixed 2026-11-24, before the run)

Question (the user, 2026-11-24): with everything else held the same, does a fixed
**treated** SD in the SMD denominator perform differently from the fixed **pooled** SD
before matching (B′)? The treated SD is the usual ATT convention (cobalt). It needs no
control data, but in our pipeline the normaliser (`pooled_diag`) still needs the
pooled release, so a switch would bring no privacy gain on its own.

- **T′** = `fgms_td`: B′ (`fgms_sel`) with `smd_den="treated"`, the only difference. Same
  dataset seed, so the same selection and GA start.
- **Floor:** a binary covariate has the smoothed treated variance p̃(1 − p̃),
  p̃ = (Σx + 1)/(n_t + 2), as in the "diag" normaliser. So a covariate that is constant
  among the treated gets a small but non-zero SD. With few treated, rare binaries may
  then dominate the max |SMD|; that is part of what is tested.
- **Data:** ACIC reps 30–49 and IST reps 350–449 (Narval), IHDP reps 0–99 (local).
  Paired with B′ from `results/prog_e2e_{acic,ist,ihdp}_search`.
- Configs: `experiments/configs/fedgm_treated_sd_{acic,ist,ihdp}.py`. Out:
  `results/fedgm_treated_sd_{acic,ist,ihdp}`.

**Tests** (as Parts I–II; z < 0 = T′ lower):
- **Accuracy:** `FedGM-BA@binned_t`, T′ vs B′. ACIC log RMSE ratio over settings
  (primary); IST and IHDP paired squared-error z.
- **Diagnostics:** the same five, T′ vs B′.
- **Search rounds:** `n_evals`, log ratio.

**Decision rule, fixed now:**
- **Switch to the treated SD** only if ACIC z < −2 on accuracy and no z > +2 against
  T′ on IST or IHDP.
- **Otherwise keep the pooled SD.** In a tie the switch has no privacy benefit, because
  the normaliser still needs the pooled release.

**Expectation:** a tie in accuracy, since Part II found the denominator does not matter
in this pipeline. T′ may balance rare binaries harder at the expense of the continuous
covariates.

## Result, Part II (2026-11-24): our pipeline, ACIC and IST

Runs: `results/prog_e2e_{acic,ist}_search` (1,540 ACIC, 200 IST datasets, complete).
`FedGM-BA@binned_t`; diagnostics are those of the FedGM match. ACIC: means over the 77
settings, z paired over settings. IST: 235 / 50 treated, paired over datasets.

| Test | Diagnostic | ACIC | IST 235 | IST 50 |
|---|---|---|---|---|
| Q1 A′ vs B′ | mean log VR | 0.081 vs 0.081 (+0.2) | 0.047 vs 0.043 (+3.1) | +1.3 |
| | share VR outside | 0.028 vs 0.028 (−0.7) | 0 vs 0 | −1.0 |
| | max KS | 0.119 vs 0.119 (−0.6) | −0.3 | +0.2 |
| | mean KS | 0.020 vs 0.020 (+2.2) | −3.0 | −2.0 |
| Q2 B′ vs w = 1 | share VR outside | **0.028 vs 0.034 (−7.4)** | 0 vs 0 | 0.013 vs 0.013 |
| | max KS | **0.119 vs 0.133 (−10.5)** | +1.2 | +1.3 |
| Q2 B′ vs FedDSM-`bt` | share VR outside | **0.028 vs 0.001 (+14.8)** | 0 vs 0 | 0.013 vs 0.027 (−1.2) |
| | worst VR (max(VR, 1/VR)) | **2.50 vs 1.56 (+20.7)** | 1.25 vs 1.51 (−17.3) | 1.39 vs 1.63 (−7.7) |
| | max KS | **0.119 vs 0.064 (+16.9)** | 0.145 vs 0.096 (+14.9) | 0.208 vs 0.142 (+14.6) |
| Q3 A′ vs B′ | RMSE | 0.203 vs 0.202 (log ratio +0.4) | 2.4 vs 2.5 pp (−0.6) | 5.0 vs 4.8 pp (+1.9) |
| | median search rounds | 5,300 vs 5,200 (log z −1.3) | 4,600 vs 4,400 | 3,250 vs 3,350 |

- **Q1: in our pipeline the denominator makes no difference.** On ACIC, every variance
  and KS diagnostic and the RMSE are equal (|z| ≤ 0.7, except mean KS +2.2 at 0.020 vs
  0.020). IST's |z| ≈ 3 entries go in opposite directions and are below 0.005 in size.
  The gaming seen in Bret's 1:1 pipeline (Part I) does not appear with 4 matches with
  replacement. Nor does the extra search cost: 5,200 vs 5,300 rounds.
- **Q2: the search improves balance over w = 1 on ACIC** on every diagnostic (z −6 to
  −26). On IST it is better on variances, neutral on max KS and slightly worse on mean
  KS at 235 treated (0.028 vs 0.026, z +4.6).
- **Q2: FedDSM's matches are far better balanced on ACIC** (share VR outside 0.001 vs
  0.028; max KS 0.064 vs 0.119), yet Fed-GenMatch is more accurate (0.202 vs 0.231,
  prognostic_privacy.md phase 2). Balance and accuracy disagree again (N15, G4).
  - Interpretation, untested: Fed-GenMatch matches only on the covariates the strict
    LASSO selected, while the diagnostics cover all covariates. FedDSM matches on a
    propensity score, which balances all of them in expectation. The covariates left
    unbalanced are those the outcome model found unimportant.
- **Trigger: not met.** B′ is better than w = 1 (z −7.4) and worse than FedDSM-`bt` by
  0.027 < 0.05. Under the rule, variance balance and KS stay reported metrics; no
  variance-penalty variant is built.

**Decision.** Keep the fixed pooled denominator:
- it is never worse (Part I: better at 50 treated in Bret's pipeline; Part II: equal);
- it removes the incentive by construction;
- it needs one pooled release before matching instead of the matched controls' Σx² at
  every evaluation.

The treated-SD alternative is Part III.

## Result, Part III (2026-11-24): treated SD vs pooled SD

Runs: `results/fedgm_treated_sd_{acic,ist,ihdp}` (1,540 / 200 / 100 datasets, complete),
paired with B′ in `results/prog_e2e_*_search`. T′ − B′; z < 0 = treated SD lower.

| | ACIC | IST 235 | IST 50 | IHDP |
|---|---|---|---|---|
| RMSE, T′ vs B′ | 0.205 vs 0.202 (log ratio **+2.5**) | 2.4 vs 2.5 pp (−0.8) | 5.2 vs 4.8 pp (+1.8) | 0.442 vs 0.542 (−1.4) |
| share VR outside | 0.028 vs 0.028 (−0.1) | 0 vs 0 | 0.013 vs 0.013 | — |
| max KS | 0.119 vs 0.119 (+0.2) | +0.6 | +0.2 | — |
| mean KS | 0.020 vs 0.020 (+2.6) | −2.1 | −2.2 | — |
| search rounds (log ratio z) | +0.3 | −0.4 | −0.9 | +1.5 |

(IHDP's B′ run predates the diagnostics.)

- **Under the rule: keep the pooled SD.** The switch needed ACIC z < −2. ACIC goes the
  other way: the treated SD is slightly worse (0.205 vs 0.202, z +2.5, 1.5% of RMSE).
- **Neither direction is a conclusion.** |z| < 3, and the signs disagree across
  families (IST 235 −0.8, IHDP −1.4, IST 50 +1.8).
- **The two denominators produce nearly the same matches:** every diagnostic and the
  search rounds are equal on ACIC (|z| ≤ 0.3 except mean KS +2.6, at 0.020 vs 0.020).
- **Why:** with one weight per covariate and a pooled-diagonal normaliser, the
  denominator mainly decides which covariate is "worst" in the max. In practice the
  search lands in the same place.

**Decision (Parts I–III).** The SMD denominator in our pipeline stays the fixed pooled SD
before matching. Of the three:
- it is never detectably worse;
- it is better than the draft's in Bret's pipeline at 50 treated;
- it is better than the treated SD on ACIC (borderline).

Its one release before matching is already needed by the normaliser.
