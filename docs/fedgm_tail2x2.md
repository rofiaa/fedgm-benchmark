# Tail type × outcome shape: when is the genetic search worth its rounds? (fixed before any run, 2026-12-05)

## Why

The search beat no search by 25–48% on heavy-tailed ACIC (G20) but never helped in the long-tailed
simulation (N20). The two differ in how heavy the tails are (Pareto index ≤ 2 vs lognormal / t3) and in
how the outcome behaves far out in the tail (levels off vs keeps rising). This run separates the two
factors, and tests whether a check on the control outcomes can tell beforehand when search will help.

## Data (`src/dgps/heavytail.generate_2x2`, config `experiments/configs/tail2x2.py`)

The 4,802 ACIC patients; treatment, sites and the effect exactly as in `heavytail.generate` (functions of
the five TAIL covariates' ranks and of real covariates), so they are identical in the four cells for one
seed. The five TAIL covariates are observed as:
- **lognormal:** exp(Z), Z the normal score of the rank;
- **Pareto:** expm1(E / 1.5), E the exponential score (tail index 1.5, infinite variance).

The outcome depends on the observed values through f(x), standardized over the patients, weights
A = (1, 0.8, 0.6, 0.4, 0.2), plus 0.5 Z₁Z₂, five real binaries and N(0, 1) noise:
- **loglinear:** f = log(1 + x) (keeps rising);
- **saturating:** f = x / (x + median x) (flat in the tail).

4 cells × 100 datasets (reps 0–99). ATT, truth = sample ATT.

## Arms (one seed per dataset; 4 matches with replacement; binned_t correction)

- **No search:** FedLW (LASSO-slope weights, 0 rounds).
- **Full search:** cold-start FedGM (about 52 rounds).
- **Stopping rule:** warm-started search with `Stop_k0.25_w2` (the candidate, G19), and the other rules
  read off the same searches.
- **Outcome model alone:** the binned_t score (Reg).
- **Diagnostics** (same dataset seed): r²_lin = 1 − (minimum 5-fold CV MSE of the linear LASSO of Y on X
  among controls) / Var(Y_c); r²_binned = the same for the cross-fitted binned_t score;
  **Δr² = r²_binned − r²_lin** (the outcome-fit check); whether the 1-SE outcome LASSO keeps each TAIL
  covariate.

## Reading rule (fixed now)

Paired squared errors per dataset, z = mean difference / SE; z < −2 = better than no search.
1. **Which factor matters:** the search's z against no search in each cell. Expectation before the run:
   search helps (z < −2) in both saturating cells and not in the loglinear ones. If it also helps in
   Pareto-loglinear, tail heaviness matters on its own (through the LASSO dropping tail covariates).
2. **Does the outcome-fit check predict it:** cells ordered by mean Δr² vs by the search's gain; within
   each cell, the Spearman correlation between Δr² and the per-dataset gain (no-search squared error minus
   search squared error). A useful check orders the cells correctly; a threshold is chosen only after
   this run and must be confirmed on other data.
3. LASSO retention of each TAIL covariate per cell, alongside.

Narval: `sbatch --array=0-399 experiments/slurm/array.sh experiments/configs/tail2x2.py
results/fedgm_tail2x2 0 lognormal_loglinear lognormal_saturating pareto_loglinear pareto_saturating`.

## Results (2026-12-05, Narval array 11585472; tasks 206 and 216 failed at import on the node and were rerun as 11596223; 4 × 100 datasets)

Paired squared errors against no search (FedLW); z < −2 = better than no search. All with the binned_t correction.

| Cell | RMSE no search | Full search (cold, ~73 rounds) | z | Stop_k0.25_w2 (warm, ~3 rounds) | z | Warm search run to the end: z | Outcome model alone: z |
|---|---|---|---|---|---|---|---|
| lognormal, loglinear | 0.091 | 0.089 | −0.9 | 0.094 | +1.1 | −0.7 | +14.2 |
| lognormal, saturating | 0.087 | 0.079 | −2.5 | 0.093 | **+2.3** | −1.2 | +16.4 |
| Pareto, loglinear | 0.105 | 0.088 | **−4.7** | 0.094 | −2.9 | −5.1 | +9.9 |
| Pareto, saturating | 0.153 | 0.110 | **−8.6** | 0.125 | −6.8 | −8.1 | +9.3 |

| Cell | r²_lin | r²_binned | Δr² | Spearman(Δr², gain) | LASSO keeps X3 / X5 / X41 / X33 / X34 |
|---|---|---|---|---|---|
| lognormal, loglinear | 0.62 | 0.67 | 0.055 | 0.04 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |
| lognormal, saturating | 0.54 | 0.68 | 0.138 | −0.05 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |
| Pareto, loglinear | 0.38 | 0.65 | 0.275 | −0.02 | 0.09 / 0.79 / 0.53 / 1.00 / 1.00 |
| Pareto, saturating | 0.39 | 0.68 | 0.292 | 0.25 | 0.01 / 0.00 / 0.02 / 0.99 / 1.00 |

1. **Which factor matters:** tail heaviness, on its own: the search helps in both Pareto cells, including the
   loglinear one, against the expectation (saturating cells only). Shape adds a smaller effect (lognormal-saturating
   is borderline, z −2.5).
2. **The outcome-fit check orders the four cells exactly as the search's gain** (Δr² 0.06 < 0.14 < 0.28 < 0.29;
   z −0.9 > −2.5 > −4.7 > −8.6), but does not predict which datasets gain within a cell (Spearman about 0, 0.25 in
   Pareto-saturating). It is a setting-level indicator, not a per-dataset switch. No threshold chosen yet; it must be
   confirmed on other data.
3. Under Pareto tails the 1-SE LASSO drops tail covariates (X3, X41, X5), but the search cannot bring them back
   (it reweights the kept ones), and keeping them did not reduce error (G28). **Post-hoc (not in the design;
   different datasets, unpaired, so indicative):** equal weights (G28's run, 50 datasets per cell) have RMSE
   0.132 / 0.124 / 0.113 / 0.140 in the four cells, against FedLW's 0.091 / 0.087 / 0.105 / 0.153; in
   Pareto-saturating FedLW puts 79% of the weight on one covariate (search: 64%; lognormal-loglinear: 35% / 34%).
   So the search gains by correcting LASSO-slope weights that a heavy tail concentrates, not by recovering covariates.
4. **The stopping rule stops too early here** (about 3 rounds): it keeps most of the gain in the Pareto cells but is
   worse than no search in lognormal-saturating, while the same warm-started search run to the end is as good as
   the cold one. Stop_k0.25_w2 is not confirmed as a replacement for the full search.

## Follow-up: capped LASSO weights (fixed 2026-12-06, before the run)

Config `experiments/configs/tail2x2_cap.py`, same datasets and dataset seeds (FedLW must reproduce the rows above).
Zero-round arms: FedLW capped at 20% / 25% of the total weight per covariate (excess spread over the others in
proportion), equal weights on the selected covariates (FedMaha), and the γ grid (w = λ^γ, γ ∈ [0, 2], best by the
balance objective; one round of 51 evaluations). Reading: per cell, paired z against FedLW and against the full
search; an arm closes the gap if it recovers ≥ 75% of the RMSE difference between FedLW and the full search without
being worse than the full search at z > 2, and is not worse than FedLW (z > 2) in the lognormal cells.
Narval only: the 1-SE LASSO's selection is machine-dependent (Mac vs Narval keep 14 vs 9 covariates on
Pareto-levels-off rep 0), so pairing with the Narval rows needs Narval.

### Results (2026-12-06, Narval array 11616231; FedLW reproduces the earlier rows exactly)

RMSE (paired z against FedLW; against the full search; share of the FedLW-to-full-search gap recovered):

| Arm | lognormal, rising | lognormal, levels off | Pareto, rising | Pareto, levels off |
|---|---|---|---|---|
| FedLW (no search) | 0.091 | 0.087 | 0.105 | 0.153 |
| capped 25% | 0.091 (−0.2; +0.9) | 0.091 (+1.7; +3.1) | 0.104 (−0.3; +5.0; 5%) | 0.149 (−1.4; +8.4; 10%) |
| capped 20% | 0.097 (+2.8; +3.0) | 0.092 (+1.6; +3.3) | 0.107 (+0.6; +5.4) | 0.152 (−0.4; +9.0; 3%) |
| equal weights | 0.140 (+8.7; +8.9) | 0.130 (+8.6; +9.4) | 0.117 (+3.4; +6.5) | 0.148 (−1.6; +7.4; 13%) |
| γ grid (1 round) | 0.104 (+4.6; +4.4) | 0.097 (+2.9; +4.6) | 0.105 (+0.2; +4.7) | 0.142 (−3.0; +6.3; 26%) |
| full search | 0.089 | 0.079 | 0.088 | 0.110 |

- **No zero- or one-round arm closes the gap** (best: the γ grid, 26% in Pareto-levels-off); all stay worse than the
  full search in the Pareto cells (z +4.7 to +9.0). The genetic search itself is needed on heavy tails.
- **This contradicts the post-hoc explanation in the Results above** (item 3): spreading the concentrated
  LASSO-slope weights recovers at most 13%, so the search's gain is not mainly from undoing the concentration.
  What the search finds instead is open (its weights are in the rows: `fedgm_w_*`).


## Follow-up 2: fewer rounds and other balance objectives (fixed 2026-12-06, before the run)

Config `experiments/configs/tail2x2_rounds.py`, same datasets and seeds, Narval. Arms: the cold max |SMD| search
(must reproduce `tx_cold`), and from its log the best weights after G = 1, 2, 5, 10, 20 generations (capped searches,
G14); site-local searches with one global round (FedSite, G17); cold full searches with binned Wasserstein-1 and with
MMD as the objective (G15). Reading: per cell, paired z against the max |SMD| full search and against FedLW. A
fewer-round arm keeps the gain if z < 2 against the full search and it recovers ≥ 75% of the FedLW-to-full-search
gap; report the smallest such G per cell. An objective is better if z < −2 against max |SMD| in a Pareto cell and
z ≤ 2 everywhere. Rounds reported with each arm.

### Results, follow-up 2 (2026-12-06, Narval array 11616904; the cold search reproduces `tx_cold` exactly)

RMSE (paired z against the full search; share of the FedLW-to-full-search gap recovered; global rounds). Full search
0.089 / 0.079 / 0.088 / 0.110 (about 72–80 rounds); FedLW 0.091 / 0.087 / 0.105 / 0.153.

| Arm | lognormal, rising | lognormal, levels off | Pareto, rising | Pareto, levels off |
|---|---|---|---|---|
| capped, 1 generation | 0.109 (+4.7) | 0.104 (+5.5) | 0.102 (+4.2; 17%) | 0.129 (+5.1; 56%) |
| capped, 2 | 0.105 (+4.9) | 0.101 (+5.9) | 0.094 (+2.5; 60%) | 0.124 (+3.6; 69%) |
| capped, 5 | 0.101 (+4.0) | 0.092 (+4.1) | **0.091 (+1.6; 79%)** | **0.115 (+1.7; 88%)** |
| capped, 10 | 0.096 (+2.8) | 0.089 (+3.2) | 0.086 (−0.9; 109%) | 0.112 (+0.6; 97%) |
| capped, 20 | 0.091 (+1.3) | **0.081 (+0.9; 78%)** | 0.088 (+0.2; 98%) | 0.114 (+1.7; 92%) |
| site-local, 1 global round | 0.093 (+1.5) | 0.084 (+1.9; 41%) | **0.089 (+0.7; 91%)** | **0.112 (+0.4; 97%)** |
| full, Wasserstein-1 (~59–73) | 0.104 (+4.8) | 0.092 (+4.1) | 0.096 (+3.0; 50%) | 0.111 (+0.3; 98%) |
| full, MMD (~66–90) | 0.101 (+4.2) | 0.088 (+2.6) | 0.093 (+1.5; 71%) | 0.120 (+3.2; 76%) |

(lognormal-rising: the FedLW-to-full gap is 0.002, so the recovered share is not meaningful there.)

- **Fewer rounds.** In the Pareto cells 5 generations keep the gain under the rule (79% and 88%, z < 2), 10 match the
  full search. But short searches are **worse than no search** in the lognormal cells (1–10 generations: z against
  FedLW +0.5 to +4.4), so a fixed small cap is not safe; 20 generations is the smallest cap that ties or beats FedLW
  everywhere.
- **The site-local search keeps the gain with one global round** in both Pareto cells (91%, 97%) and ties FedLW in the
  lognormal cells (z vs FedLW +0.5, −1.2). Its sites search locally (about 90–99 local generations), so the
  communication is one round, but each site's proposed weights are computed from its own controls and released; E6 /
  E7 do not cover that release.
- **Objectives.** Neither Wasserstein-1 nor MMD beats max |SMD| on heavy tails (z +0.3 to +4.8 against it); G15's
  ACIC ranking does not carry over. max |SMD| stays.

