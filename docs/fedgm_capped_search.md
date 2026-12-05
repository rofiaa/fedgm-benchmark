# Fed-GenMatch: how many search generations are needed? (design fixed 2026-11-27, before the run)

## Question

Prof. Xiaoxiao (2026-11-26): reduce the number of federated iterations before adding
cryptographic protocols. The genetic search is almost all of them (median 5,200
evaluations per ACIC dataset). G10: equal weights (no search) lose about 5% RMSE on
ACIC and nothing on IST or IHDP. How much of that 5% does a short search recover?

## Arms (only the generation cap changes)

The phase-2 search arm `fgms_sel` (strict outcome LASSO with the all-X fallback, pooled
diagonal normaliser, fixed pooled SMD denominator, 4 matches with replacement, GA with
100 candidates per generation, bias adjustment with `binned_t`; ATT), with the GA stopped
after G generations, G ∈ {1, 2, 5, 10, 20}. Same dataset seed (`same_seed`).

The GA draws its random numbers in the same order every generation, so cap G returns
the full search's best weights at generation G. **Each cap pairs exactly with the full
search run on the same machine** (checked on IHDP reps 0–1: where the full search stopped
at generation 11, cap 20 reproduces its estimate, generations and evaluations).

| Arm | Generations | Evaluations (releases) | Rounds if a generation is one message |
|---|---|---|---|
| equal weights (FedMaha-BA, from the baseline run) | 0 | 0 | 0 |
| cap 1, 2, 5, 10, 20 | ≤ G | 100 (G + 1) | G + 1 |
| full search (baseline) | median ≈ 40–50 | median 3,000–5,200 | ≈ 40–50 |

Rounds and releases are reported separately: batching a generation into one message
divides the rounds by 100 but not the privacy exposure (each evaluation is a release).

## Data and baselines (same machine as each baseline)

- IST `single_arm` and `single_arm_nt50`, reps 350–449: local; baseline `fgms_sel` in
  `results/fedgm_replacement_ist_local` (local).
- IHDP reps 0–99: local; baseline `nm_pdiag` in `results/fedgm_normaliser_ihdp` (local,
  reproduces `fgms_sel`).
- ACIC reps 30–49 (77 settings): Narval, when the connection is back; baseline `fgms_sel`
  in `results/prog_e2e_acic_search` (Narval). Two waves of 770 tasks.

Reproduction check: every dataset whose full search stopped at or before G must give the
baseline's estimate exactly at cap G. A mismatch means the pairing is invalid.

## Metrics and reading rule (fixed now)

Primary: RMSE of `FedGM-BA@binned_t`. ACIC: log RMSE ratio over the 77 settings (as G10);
IST, IHDP: paired squared errors. Also max |SMD|, max KS, evaluations, runtime.

For each cap: z vs the full search and z vs equal weights, and the share of the search's
gain retained, (RMSE_equal − RMSE_cap) / (RMSE_equal − RMSE_full), on ACIC.

- **Recommended cap = the smallest G that ties the full search on ACIC (z ≤ 2 on the
  log ratio)**, provided it does not lose to the full search on IST or IHDP (z ≤ 2).
- If no cap up to 20 ties the full search on ACIC, report the retained share per cap and
  leave the choice to the supervisors (cost against 5%).
- IST and IHDP are expected to tie at every cap (the search does not help there).

Out: `results/fedgm_capped_<fam>`; `python -m experiments.compare_fedgm_capped`.

## Results

**IST and IHDP (local, 2026-11-27).** RMSE of FedGM-BA@bt; z < 0 = the cap is lower.
Reproduction: every dataset whose full search stopped at or before G gives the full
search's estimate exactly (27 IST, 20 IHDP datasets at G = 20).

| Cap (evaluations) | IST 235: RMSE, z vs full / vs equal | IST 50: RMSE, z vs full / vs equal | IHDP: RMSE, z vs full / vs equal |
|---|---|---|---|
| 1 (200) | 0.0241, −0.2 / +0.2 | 0.0501, +0.1 / +1.3 | 0.490, −1.2 / +0.8 |
| 2 (300) | 0.0245, +0.3 / +0.7 | 0.0494, −0.4 / +0.8 | 0.498, −1.0 / +0.9 |
| 5 (600) | 0.0241, −0.4 / +0.3 | 0.0501, +0.1 / +1.1 | 0.487, −1.0 / +0.8 |
| 10 (1,100) | 0.0238, −1.1 / −0.1 | 0.0494, −0.8 / +0.8 | 0.516, −1.0 / +1.3 |
| 20 (2,100) | 0.0243, −0.1 / +0.5 | 0.0484, −2.3 / +0.3 | 0.544, +0.2 / +1.3 |
| full (median 4,050 / 3,000 / 3,850) | 0.0243 | 0.0500 | 0.542 |
| equal weights (0) | 0.0239 | 0.0480 | 0.359 |

- As expected, every cap ties both the full search and equal weights on IST and IHDP
  (one |z| > 2 in 30 tests, in the cap's favour). Balance (max |SMD|) is the same at every
  cap. These families cannot choose the cap; ACIC decides (Narval, pending).

**ACIC (Narval, 2026-12-02; reps 30–49, 1,540 datasets, two waves 11280107 / 11286099).**
Reproduction exact: every dataset whose full search stopped at or before G gives the full
search's estimate (79 datasets at G = 10, 241 at G = 20; max |Δτ| = 0). Mean per-setting
RMSE of FedGM-BA@bt; z of the log RMSE ratio over the 77 settings (> 0 = the cap is worse).

| Cap (evaluations) | RMSE | z vs full | z vs equal | share of the search's gain kept |
|---|---|---|---|---|
| 1 (200) | 0.2050 | +1.7 | −3.6 | 75% |
| 2 (300) | 0.2044 | +1.4 | −3.9 | 81% |
| 5 (600) | **0.2015** | −0.4 | −4.9 | 109% (point estimate below the full search) |
| 10 (1,100) | 0.2026 | 0.0 | −4.1 | 97% |
| 20 (2,100) | 0.2026 | +0.1 | −4.3 | 98% |
| full (median 5,200) | 0.2024 | — | — | 100% |
| equal weights (0) | 0.2129 | — | — | 0% |

**Under the rule (fixed before the run): the recommended cap is G = 1.**
- It is the smallest cap that ties the full search on ACIC (z +1.7 ≤ 2).
- It does not lose to it on IST or IHDP (z −0.2, +0.1, −1.2).
- Every cap beats equal weights on ACIC (z −3.6 to −4.9).

**What the rule does not capture, for the supervisors' choice:**
- A tie at z ≤ 2 is not proof of equivalence: G = 1 keeps 75% of the gain, at a point
  estimate 1.3% above the full search.
- G = 5 keeps all of it (−0.4).
- Cost: G = 1 is 200 evaluations (2 rounds if a generation is one message); G = 5 is 600
  (6 rounds). The full search is a median 5,200 evaluations (about 50 rounds).
- Either cuts the search's communication and releases by 9–26×. Equal weights (0 search
  rounds) give up the whole 5%.
