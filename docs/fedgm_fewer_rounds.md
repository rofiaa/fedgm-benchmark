# Fed-GenMatch with fewer search rounds, without a cap (design fixed 2026-12-03, before the run)

## Question

The user asked (2026-12-03) for the best genetic-matching approach in the single-arm
setting, and how to make the search need fewer rounds naturally, without capping it.

**What we already know:**
- The search's gain is about 5% on ACIC and none on IST or IHDP (G10).
- A no-search distance does as well as the search on every family (G15). It weights each
  selected covariate by (LASSO slope × pooled SD)².
- So most of the search re-finds what the outcome model already knows.
- In the single-arm setting the treated are shareable. A control site can therefore
  evaluate matches between the treated and its own controls without any communication.

**One round = one exchange with the control sites.** For the GA, that is one generation:
its whole population is evaluated in one exchange, as in G14.

## Arms

Everything except the search is the `fgms_sel` pipeline:
- strict outcome LASSO among controls (1-SE), with the all-X fallback;
- pooled diagonal normaliser, fixed pooled SMD denominator;
- 4 matches with replacement;
- bias adjustment with `binned_t`; ATT; `same_seed`.

The objective is max |SMD|, as in the reference, so only the search strategy changes.
The exception is A-W1.

**LASSO weights.** λⱼ = (bⱼ sⱼ)², divided by their geometric mean, over the selected
covariates.
- b = the selection LASSO's slopes; s = the pooled SDs.
- These are the no-search FedLW weights (G15), rescaled. Rescaling does not change the
  matches.
- After the all-X fallback, λ = 1.

| Estimand (config) | Search | Rounds (federated) |
|---|---|---|
| reference: `ob_max` `FedGM` (from `results/fedgm_objswap_<fam>`) | GA, cold start: uniform log10 w in [−2, 2], plus W = I | generations + 1 |
| **A** `FedGM` (`fr`) | GA, **warm start**: member 0 is W = I; member 1 is log10 λ (clipped to [−2, 2]); the other 98 are log10 λ + N(0, 0.5²) per gene, clipped. GA constants and stopping rule unchanged (stop after 10 generations without improvement, at most 100) | generations + 1 |
| **B** `FedGrid` (`fr`) | **one-parameter grid**: w(γ) = λ^γ, γ ∈ {0, 0.04, …, 2} (51 values; γ = 0 is equal weights, γ = 1 is FedLW). Keep the γ with the smallest global max \|SMD\| (first if tied) | **1** (51 evaluations) |
| **C** `FedSite` (`fr`) | **propose locally, choose globally**: each control site with ≥ 20 controls runs the cold-start GA on (all treated, its own controls). It uses the same normaliser and SMD denominator (global, one round already counted), and its own GA generator seeded from (dataset seed, site). The site proposals are then evaluated globally, and the one with the smallest global max \|SMD\| is kept. No site qualifies → equal weights | **1** (one evaluation per proposing site). Local searches need no communication |
| **A-W1** `FedGM` (`fr_w1`) | A, with the binned Wasserstein-1 objective (G15's best objective with a cheap federated form) | generations + 1 |
| `FedLW` (`fr`) | none; **pairing check** | 0 |

**Pairing check.** `FedLW-BA@binned_t` from `fr` must equal `ob_max`'s
`FedLW-BA@binned_t` exactly, on every dataset.
- That shows the selection and slopes are identical (the same machine, Narval), so `fr`
  pairs with the `ob_max` reference.
- A mismatch invalidates the pairing for that family.

**Releases (privacy):**
- **A:** one round of matched-control sums per generation, as now, plus the LASSO slopes.
  The slopes go to the coordinator to build the start.
- **B:** one round of 51 candidate evaluations, plus the slopes.
- **C:** no slopes. Each proposing site releases its weight vector (p numbers), then one
  round of evaluations.

## Data (Narval; one task per dataset runs `fr` and `fr_w1`)
- ACIC reps 30–49 (77 settings, 1,540 datasets; 4 sites, both arms at each);
- IST `single_arm`, `single_arm_nt50`, reps 350–449 (treated at an extra site 9; C
  searches at the control sites);
- IHDP reps 0–99 (8 sites).

## Metrics and reading rule (fixed now)

**Primary:** RMSE of each arm's `-BA@binned_t` estimate, against the reference
`ob_max` `FedGM-BA@binned_t`.
- ACIC: log RMSE ratio over the 77 settings (z, geometric-mean ratio).
- IST, IHDP: paired difference in squared error (z).
- z < 0 means the arm is better.

**An arm "keeps the search's accuracy"** if no family has z > 2 against the reference.

**Recommendation:** among the arms that keep the accuracy, the one with the fewest median
ACIC rounds. If rounds tie, the lower ACIC RMSE.

**Secondary:**
- **Each search arm against `FedLW` (no search):** the arm "earns its rounds" only if its
  ACIC z < −2 against `FedLW` and no family has z > 2.
- The same comparisons without the bias adjustment.
- Rounds; evaluations; local evaluations (C); B's chosen γ; C's chosen site.
- Max |SMD| and max KS over all covariates; runtime.

**Multiplicity:** 4 arms × 4 scenarios = 16 primary tests. One |z| > 2 by chance is
plausible.

**Expectations, written so the result can contradict them:**
- A keeps the accuracy with about 11–20 rounds (vs a median of about 50).
- B keeps the accuracy in 1 round. Minimizing max |SMD| may pull γ away from 1, toward
  better balance but not better RMSE (G15: FedLW has the worst balance and the best
  RMSE).
- C is the most uncertain: ACIC sites have a few hundred controls, but IHDP sites have
  about 75. Local optima may not transfer.
- A-W1 is about as good as `ob_w1` (0.197 on ACIC) with fewer rounds.
- No search arm earns its rounds over `FedLW` on ACIC.

Out: `results/fedgm_fewer_rounds_<fam>`; `python -m experiments.compare_fedgm_fewer_rounds`.

## Results (2026-12-04; ACIC 1,540 datasets, IST 200, IHDP 100; all on Narval)

ACIC: the reference has no bias-adjusted row for one dataset, so tests against it use 1,539. **Pairing check:** FedLW equals `ob_max`'s exactly on every dataset.

`-BA@binned_t` against the cold full search (`ob_max`). z > 0 = worse. "Rounds" are ACIC medians.

| Arm | Rounds | ACIC RMSE (ratio, z) | IST 235 | IST 50 | IHDP | vs FedLW on ACIC (z) |
|---|---|---|---|---|---|---|
| full search (reference) | 52 | 0.2024 | | | | |
| A, warm start | 53 | 0.1994 (0.980, −2.1) | −0.4 | +1.2 | −1.0 | +0.7 |
| B, one-round grid | 1 | 0.2037 (1.010, +0.7) | −0.6 | −0.3 | −1.1 | **+3.5** |
| **C, site search** | 1 | 0.2027 (1.000, 0.0) | −0.2 | +0.8 | −1.3 | +1.8 |
| A-W1, warm start with Wasserstein-1 | 60 | 0.1961 (0.967, −3.3) | −0.1 | +0.8 | −1.3 | 0.0 |
| FedLW, no search | 0 | 0.1960 | | | | |

**Under the rule:**
- Every arm keeps the search's accuracy (no z > 2 against the reference).
- **Fewest rounds:** B and C tie at 1; C has the lower ACIC RMSE, so **C is recommended** among
  the search arms.
- **No search arm earns its rounds over FedLW** (none has ACIC z < −2). B is clearly worse.

**Expectations vs results:** the warm start does not shorten the search (expected 11–20 rounds,
got 53): any improvement > 1e-12 resets its wait. C did better than expected. The interim
ACIC numbers (616 datasets: C at z +2.2) did not hold.
