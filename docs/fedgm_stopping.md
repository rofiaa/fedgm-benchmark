# Fed-GenMatch: when should the genetic search stop? (design fixed 2026-12-04, before the run)

## Question

The search stops after 10 generations without *any* improvement (> 1e-12). It runs about 50
generations on ACIC, although generations 5 to 51 lower max |SMD| by only 0.012, under half
the sampling error of one SMD (median 0.027), and RMSE does not improve (G14). The user asked
(2026-12-03) for a feasible stopping criterion that is not a fixed cap.

## Rules

Every rule is evaluated on **one** full search per dataset. The search logs its best weights
after each generation. Stopping never changes the random stream, so the weights at generation
g are exactly those of a search stopped there (tested).

**Noise-scaled tolerance, `Stop_k<κ>_w<w>`.** An improvement counts only if it lowers the best
objective by more than δ = κ √(1/n_t + 1/(M n_t)) below the last counted value (M = 4). Stop
after w generations without one. κ ∈ {0.05, 0.1, 0.25, 0.5}, w ∈ {2, 3, 4}: 12 rules.

**Match stability, `Stop_match_w<w>`.** Stop when fewer than 1% of the treated have a different
set of 4 matches than w generations earlier. w ∈ {2, 3, 4}: 3 rules.

Neither rule looks at outcomes. Each is applied to two searches: the cold start (config
`sr_cold`) and the warm start around the LASSO weights (`sr_warm`, docs/fedgm_fewer_rounds.md):
30 rule × start combinations. The 100-generation ceiling stays.

Pipeline otherwise `fgms_sel`: outcome LASSO (1-SE), pooled diagonal scaling, max |SMD| over
the selected covariates, 4 matches with replacement, `binned_t`, ATT. References in the same
run: the full cold search (`sr_cold` FedGM) and the no-search LASSO-weighted distance (FedLW).

## Data (Narval)

Fresh ACIC and IST datasets, because G14 (which motivated the rules) used reps 30–49 and
350–449. A rule chosen among 30 on the same data would look too good, so choosing and
confirming are separate.

| | Choose | Confirm |
|---|---|---|
| ACIC (77 settings) | reps 50–59 | reps 60–69 |
| IST `single_arm`, `single_arm_nt50` | reps 450–499 | reps 500–549 |
| IHDP (no fresh replications exist) | reps 0–99 | — |

## Reading rule (fixed now)

Estimand: `-BA@binned_t`. Tests against the full cold search: ACIC log RMSE ratio over the 77
settings; IST and IHDP paired squared errors.

A rule **keeps the accuracy** if its ACIC ratio is ≤ 1.01 (at most about a fifth of the
search's 5% gain lost), its ACIC z ≤ 2, and no other scenario has z > 2.

1. **Choose:** among the combinations that keep the accuracy on the choosing data, the one with
   the fewest median ACIC rounds (generations + 1); ties go to the lower ACIC RMSE.
2. **Confirm:** it is recommended only if it also keeps the accuracy on the confirming data.
   If not, no rule is recommended. The others are reported, not retried.

**Secondary:** the chosen rule vs FedLW (does any search earn its rounds?); rounds on every
family; how often the 100-generation ceiling is reached.

**Expectations:** a tolerance with κ = 0.1–0.25 stops after about 5–15 generations and keeps the
accuracy. The warm start stops earlier than the cold one under these rules, unlike under the
current one. No search beats FedLW.

Out: `results/fedgm_stopping_<fam>`; `python -m experiments.compare_fedgm_stopping`.

## Results (2026-12-04; all 1,540 ACIC datasets, IST 200, IHDP 100; Narval)

**Confirmed: warm start, κ = 0.25, w = 2 (`sr_warm Stop_k0.25_w2`).** Median 3 rounds instead of about 53.
Against the full cold search, `-BA@binned_t`; z > 0 = worse:

| | Choose: RMSE ratio, z | Confirm: RMSE ratio, z |
|---|---|---|
| ACIC | 1.007, +0.4 | 0.982, −1.2 |
| IST 235 treated | z +1.2 | z −0.1 |
| IST 50 treated | z +0.1 | z +0.6 |
| IHDP | z −1.3 | (no fresh data) |

- The 100-generation ceiling was never reached.
- **No search earns its rounds over the no-search FedLW on ordinary ACIC:** on all 1,540 datasets
  the stopped search is 4.0% worse (z +3.3) and the full search 4.3% worse (z +2.8).
- **Limit, found afterwards (`docs/fedgm_heavytail.md`):** on heavy-tailed ACIC, a short warm-started
  Wasserstein-1 search with this rule is worse than the full search (z +4.4 to +7.3). That arm also
  differs in its objective and start, so the rule alone is not shown to be the cause.
- Three of these datasets ran on a node later found faulty (`nc10901`); reruns elsewhere reproduced them exactly.
