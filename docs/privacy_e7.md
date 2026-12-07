# E7: membership inference over a whole genetic search (fixed 2026-12-06, before the run)

**Why.** E6 (G23) measured what one round of the balance objective leaks: 100 random weightings, AUROC 0.52–0.56. The
full search runs about 50–80 rounds, and its weightings are chosen by the members' data. The one-round number cannot
stand for the method until the whole search is tested.

**Design** (`experiments/privacy/e7_search_release.py`). E6's game and attack unchanged: controls split into A
(members' part, where the release is computed), B (non-members), C (attacker's reference); treated matched 4 nearest
with replacement within each part; the attacker knows the treated, the target's record and C; secure aggregation (only
sums over sites seen); scores summed over every released weighting. New: the weightings are the ones the cold-start
search evaluates on (treated, A), in order, with the objective that matches the release (max |SMD| for the means,
binned Wasserstein-1 for the decile shares).

**Reported.** AUROC and TPR at 5% FPR after 1 weighting (no search), 1, 5, 10, 20, 52 rounds, and the whole search.

**Data.** E6's datasets (IST 235 and 50 treated, IHDP, ACIC) plus the two Pareto cells of the 2×2 data (10 each).

**Reading rule.** The method's membership risk is the AUROC after the whole search; the curve shows how fast it grows
with rounds, which with G32 / follow-up 2 gives the accuracy–privacy trade-off of fewer rounds. A lower bound (one
attack); DP is not applied.

## Results (2026-12-06, Narval job 11618395, 36 min; `results/privacy/e7_search_release.csv`)

80 datasets (IST 10, IST 50 treated 30, IHDP 10, ACIC 10 settings, Pareto 2×2 cells 10 + 10). Searches ran 38–75
generations on average (100 weightings each). AUROC (mean over datasets; SE 0.003–0.016):

| Data | Release | 1 weighting | 1 round | 5 | 10 | 20 | 52 | whole search |
|---|---|---|---|---|---|---|---|---|
| IST | means | 0.503 | 0.521 | 0.517 | 0.512 | 0.510 | 0.507 | 0.508 |
| | decile shares | 0.520 | 0.523 | 0.525 | 0.522 | 0.519 | 0.512 | 0.517 |
| IST, 50 treated | means | 0.504 | 0.524 | 0.523 | 0.522 | 0.516 | 0.514 | 0.516 |
| | decile shares | 0.528 | 0.536 | 0.533 | 0.531 | 0.527 | 0.527 | 0.523 |
| IHDP | means | 0.532 | 0.538 | 0.537 | 0.534 | 0.533 | 0.511 | 0.526 |
| | decile shares | 0.548 | 0.562 | 0.559 | 0.558 | 0.561 | 0.575 | 0.553 |
| ACIC | means | 0.521 | 0.534 | 0.527 | 0.525 | 0.528 | 0.532 | 0.524 |
| | decile shares | 0.548 | 0.563 | 0.562 | 0.560 | 0.558 | 0.555 | 0.551 |
| Pareto, rising | means | 0.500 | 0.506 | 0.502 | 0.500 | 0.500 | 0.502 | 0.500 |
| | decile shares | 0.535 | 0.543 | 0.543 | 0.539 | 0.534 | 0.530 | 0.530 |
| Pareto, levels off | means | 0.504 | 0.524 | 0.523 | 0.521 | 0.518 | 0.516 | 0.516 |
| | decile shares | 0.535 | 0.557 | 0.556 | 0.552 | 0.546 | 0.536 | 0.538 |

TPR at 5% FPR after the whole search: 0.051–0.070 (chance 0.05).

- **The whole search leaks no more than one round under this attack:** AUROC after the whole search 0.50–0.55,
  never above the first round's 0.51–0.56; it peaks in round 1 and drifts down. The search's later weightings are
  close to each other, so they add correlated, not new, evidence. (IHDP's 52-round column covers only the few
  datasets whose search ran that long.)
- Decile shares (Wasserstein) leak slightly more than means (SMD) everywhere, as in E6.
- **Scope.** Secure aggregation is assumed: the coordinator sees only sums over all sites, not which controls were
  matched. Without it, E2 (N18) showed the search's messages re-identify most controls. One attack (tracing with
  summed scores); attacks that difference releases of nearby weightings are not tested, so this is a lower bound.
  The site-local search's released proposals (G34) are not covered.
