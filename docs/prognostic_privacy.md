# Prognostic score: privacy-utility ablation (design, fixed 2026-11-22 before the run)

Origin: the user (2026-11-22). "Find a prognostic method that models the outcome best
while having a low privacy cost; a reasonable privacy-utility trade-off." Every proposal
is judged on both axes (standing rule).

Why the prognostic model: on ACIC (20 reps, ATT) it is the largest component.
- Swapping FedDSM's polynomial m̂0 for a centralized forest: mean per-setting RMSE
  0.314 → 0.136 (log ratio −0.79, z −12.6).
- The binned score (N13) gets 0.211, but discloses patients (D8,
  `docs/feddsm_protocol.md`).
- Forest PS instead of logistic: 0.136 → 0.126. Bias adjustment on/off: 0.328 → 0.314.
- Fed-GenMatch gets the outcome model only through bias adjustment (G7: without it,
  4–5× worse on ACIC), so it depends on m̂0 at least as much.
- On IST, three prognostic models tied (AUC ≈ 0.79; G5). There, the outcome has little
  modelable signal, so the score is not the main lever.

## Setting (what may be shared)

- **Bret's single-arm assumption** (Fed-GenMatch's federated derivation): the treated
  patients' rows (covariates, treatment, outcome) are shareable with all parties;
  control rows stay at their site. FedDSM does not need this assumption, but uses the
  same score, so the score's privacy cost is the same for both methods.
- m̂0 is fitted on **controls only**. Every candidate's privacy cost therefore falls on
  the controls.
- **Free public information** under this assumption: anything computed from the treated
  rows. This design uses it in three places:
  - covariate ranges and cut points: treated min/max and deciles;
  - tree thresholds: values of randomly chosen treated patients;
  - the outcome clipping bound for DP.
  Treated values are also where an ATT score must be accurate.
- Cross-fitting as in FedDSM: 5 folds within each site; controls get the fit without
  their fold, treated get the fit on all controls.

## Candidates (m̂0 models)

| ID | Model | What control sites release | Rounds |
|---|---|---|---|
| `quad` | FedDSM's default: least squares on main effects + squares + products of continuous covariates (floor) | B′B, B′Y per fold | 1 |
| `main` | ridge on main effects only | B′B, B′Y, Y′Y per fold | 1 |
| `quad_ridge` | ridge on the `quad` basis, λ by held-out fold error | same | 1 |
| `binned_exact` | N13's binned score (exact pooled deciles), reference only: known leak D8 | per-site, per-fold sums; the deciles | 1 + quantiles |
| `binned_t` | ridge on main effects + 1{x > c}, c = **treated** deciles of each continuous covariate | B′B, B′Y, Y′Y per fold | 1 |
| `rtrees` | random-split trees: T trees of depth D. Each node splits on a random covariate at the value of a random treated patient (independent of the controls). Leaf mean shrunk toward the global mean with prior count s. Defaults T = 200, D = 6, s = 5, fixed before the run; variants T ∈ {50, 500}, D ∈ {4, 8} | per tree and fold: leaf counts and leaf sums of Y (no covariate sums) | 1 |
| `rff` | ridge on D = 300 random Fourier features (Gaussian kernel, bandwidth = median distance among treated, public seed) | B′B, B′Y, Y′Y per fold | 1 |
| `hgb` | histogram gradient boosting (sklearn defaults). Equivalent to federated histogram GBDT under secure aggregation, without DP: **utility reference** for a many-round method | per round: gradient histograms | ≈ trees × depth (hundreds to thousands) |
| `rf` | centralized random forest (N11's ceiling) | — (not federated) | — |

**Amendment (2026-11-22, after a 2-dataset pilot: IHDP rep 0 and ACIC setting 1 rep 20,
before the run).**
- **What the pilot showed.** Random-split trees were weak (IHDP treated R² 0.24 vs 0.91
  for `quad`). Every model collapsed under DP at ε ≤ 10 on IHDP's 608 controls.
- **The idea.** Under the single-arm assumption the treated outcomes Y(1) are public,
  so a model's *structure* can be learned from them at no cost to the controls. The
  controls then pay only for filling in or calibrating it.

Added candidates, all using `treated_forest`: a forest on the treated rows (100 trees,
min leaf 5); treated rows use out-of-bag values.

| ID | What | Control release |
|---|---|---|
| `t1_raw` | f̂1(x) itself, no control information (reference: zero control cost) | none |
| `ttrees` | the treated forest's leaves, filled with the controls' leaf means (same release and DP as `rtrees`) | leaf counts and sums |
| `tcal` | ridge of y on [f̂1, 1]: calibrates the treated model to Y(0) | 2-column sums |
| `tcal_main` | ridge of y on [f̂1, main effects, 1] | (d + 2)-column sums |

**Risk:** these rely on Y(1) and Y(0) sharing prognostic structure. With strong effect
heterogeneity, f̂1 is the wrong shape. The calibration and main effects correct part of
it.

Ridge models choose λ from a fixed grid by held-out fold error computed from the
released sums (post-processing, no extra release).

## Privacy levels

| Level | Release | Protection |
|---|---|---|
| L0 | per site, per fold (as FedDSM today) | none |
| L1 | per fold, summed over sites by **secure aggregation** | Binned: threshold columns dropped until every bin has ≥ k = 10 controls in every fold. Trees: leaf sums suppressed in cells with < 10 controls |
| DP-ε | per-fold sums (secure aggregation) + Gaussian noise on the released vector; no minimum cell size (the noise replaces it; suppression decided on exact counts would itself leak) (analytic Gaussian mechanism, Balle & Wang 2018; check before citing), δ = 1e-6, ε ∈ {10, 3, 1} | **Every feature in [−1, 1]:** scaled by treated ranges, controls clipped into them. **Y:** centred at the treated median and clipped to ±B, with B = 2 × the 99th percentile of \|Y_t − median\| (treated: free). **Sensitivity:** joint L2 over all released numbers. A control is in one fold, so the folds compose in parallel; for trees, it is in one leaf per tree. |

DP is applied where the release is a fixed vector of sums: `main`, `quad_ridge`,
`binned_t`, `rtrees`, `rff`. `quad` (unpenalized) is not run under noise. `hgb` under DP
(per-round histograms, composition over rounds) is deferred to phase 2. It runs only if
`hgb` without DP clearly beats every one-round candidate at L1.

## Metrics

**Utility** (score accuracy where an ATT score must be right; N11 showed it tracks
FedDSM's RMSE):
- **ACIC, IHDP:** R² of m̂0 against the true μ0 among the treated, and RMSE(m̂0 − μ0)
  among the treated. Truth: `with_truth=True` loaders.
- **IST** (real binary death as Y(0)): Brier score and AUC of m̂0 against the treated
  patients' real Y(0).

**Privacy:**
1. formal (ε, δ) for DP levels;
2. **exact exposure** (D1/D8 differencing attack): share of controls alone in a released
   group, and in a group of 2. Groups are:
   - for sums of main effects: per-cell 1D bins (reveals the full record);
   - for trees: leaves (reveals Y and a covariate box, not the record).
   L1's k = 10 rule makes this 0 by construction. Inclusion–exclusion across trees and
   reconstruction from "more numbers than unknowns" (D2) are not covered here: phase 2
   membership attack.
3. rounds and released numbers per fold.

**Cost:** runtime.

## Data (fresh where possible)
- **ACIC 2016, ATT:** reps 20–29 × 77 settings = 770 datasets. Never used (all earlier
  runs used 0–19).
- **IST:** `single_arm` and `single_arm_nt50`, reps 300–349 (earlier: 0–299).
- **IHDP:** reps 0–99 (used before by FedDSM, never to choose a score).

## Decision rule (fixed now)

- **Frontier.** For each dataset family, plot mean utility against privacy level per
  candidate.
- **Primary choice:** the candidate with the highest mean treated R² on ACIC at **DP
  ε = 3**. Ties (paired over settings, |z| < 2): the one with fewer released numbers,
  then fewer rounds.
- **Secondary choice:** the best at L1 (no noise, no exact exposure).
- **No-harm:**
  - IHDP: treated R² no more than 0.02 below `quad` at L0;
  - IST: Brier no more than 0.002 above `quad` at L0.
  A candidate failing either is reported and not chosen.
- **Report** how much of the gap between `quad` (L0) and `rf` (centralized) each
  candidate closes at each level.
- **Expectations,** written down so the result can contradict them:
  - `tcal` / `tcal_main` keep most of their utility under DP (few released numbers);
    they lose where effects are very heterogeneous;
  - `rtrees` is the best one-round model at L1, because it captures steps and
    interactions;
  - `quad` collapses under DP (1,355 columns on ACIC);
  - `binned_t` sits close to `binned_exact`;
  - `rff` does poorly on step-shaped outcomes.

## Phases
1. **This screen** (local; scores only, no matching).
2. **End to end:** the 2–3 frontier candidates in FedDSM and in Fed-GenMatch, on fresh
   ACIC reps 30–49, IST and IHDP.
   - Fed-GenMatch: weights = 1 with bias adjustment, strict-LASSO selection, all-X
     fallback; the search version on Narval.
   - Membership attack on the released sums (E1's tracing attack).
   - DP-GBDT, if earned.
3. **Write-up:** shared finding (`docs/findings.md`, N22).

## Result (phase 1, 2026-11-23)

Runs: `results/checks/prognostic_screen/` (770 ACIC + 100 IHDP + 100 IST datasets, 0
errors), `summary.csv`. Treated R² of m̂0 against the true μ0. ACIC is the mean over
settings.

| Candidate | Rounds | ACIC L0 | ACIC L1 | IHDP L1 | IST Brier L1 (235 / 50 treated) | Exact exposure at L0 (ACIC / IHDP) |
|---|---|---|---|---|---|---|
| `quad` (FedDSM default, floor) | 1 | 0.487 | 0.487 | 0.872 | 0.087 / 0.082 | 0 / 0 |
| `quad_ridge` | 1 | 0.676 | 0.676 | 0.904 | 0.086 / 0.081 | 0 / 0 |
| `binned_exact` (N13; leak D8) | 1 + quantiles | 0.783 | — | — | 0.086 / 0.081 | 3.0% / 61% |
| **`binned_t`** | 1 | 0.736 | **0.727** | **0.878** | **0.086 / 0.081** | 1.8% / 61% (0 at L1) |
| `tcal_main` | 1 | 0.681 | 0.681 | 0.879 | 0.087 / 0.083 | 0 / 0 |
| `main` | 1 | 0.456 | 0.456 | 0.882 | 0.085 / 0.080 | 0 / 0 |
| `rff` | 1 | 0.442 | 0.442 | 0.859 | 0.088 / 0.082 | 0 / 0 |
| `ttrees` | 1 | 0.503 | 0.030 | 0.242 | 0.097 / 0.104 | 100% / 100% (Y) |
| `rtrees` | 1 | 0.014 | 0.003 | 0.129 | 0.103 / 0.097 | 83% / 99% (Y) |
| `tcal` | 1 | 0.342 | 0.342 | 0.245 | 0.098 / 0.110 | 0 / 0 |
| `t1_raw` (no control data) | 0 | −0.52 | — | −16.6 | 0.094 / 0.094 | — |
| `hgb` (many rounds, no DP) | ≈ 3,000 | — | **0.905** | 0.684 | 0.092 / 0.088 | not audited |
| `rf` (centralized) | — | 0.847 | — | 0.760 | 0.088 / 0.083 | — |

**Under the rule:**
- **Primary (best at DP ε = 3): no candidate qualifies.** Every sums-based model has
  R² < 0 at ε ≤ 3 on ACIC, and at ε = 10 except `tcal` (0.34, its no-noise value).
  `tcal` keeps its utility at every ε on all three families. Its 2 released numbers per
  fold carry little noise.
  - Post-hoc check (10 ACIC datasets): a noise-aware penalty floor (λ·n ≥ c·σ·√p, c ∈
    {1, 3}) does not rescue `main`, `binned_t` or `tcal_main`.
  - So the failure is the mechanism at these sizes (noise on a p × p matrix per fold,
    sensitivity ≈ p, a few hundred controls per fold), not the tuning.
- **Secondary (best at L1): `binned_t`.**
  - ACIC 0.727: closes 67% of the R² gap between `quad` (0.487) and the centralized
    forest (0.847).
  - Passes no-harm: IHDP 0.878 vs `quad` 0.872; IST Brier ≤ `quad`'s.
  - No exact exposure at L1 (k = 10 rule).
  - Against `binned_exact` (leaks; 0.783), the safe version costs 0.056 of R².
- **`hgb` is best on ACIC (0.905, above the forest) but fails no-harm** (IHDP 0.684,
  −0.19; IST Brier +0.005). It also needs about 3,000 rounds. DP-GBDT is not pursued.

**Against the expectations:**
- `rtrees` was expected to be the best one-round model; it is the worst. Splits that
  ignore the data waste most cuts.
- Learning the structure from the treated:
  - `t1_raw` fails: Y(1) and μ0 differ in shape on ACIC and IHDP.
  - `ttrees` is useful at L0 (0.503) but loses everything at L1: its leaves are small,
    so the k = 10 rule suppresses them.
  - `tcal_main` ≈ `quad_ridge`: the treated forest adds nothing over main effects plus
    ridge.
- **`quad_ridge` is a free gain:** FedDSM's own basis with a ridge penalty chosen from
  the same sums (plus y′y per fold) lifts ACIC R² from 0.487 to 0.676.

**Next (phase 2, not started):**
1. End to end in FedDSM and Fed-GenMatch on fresh ACIC reps 30–49, IST and IHDP:
   `binned_t`@L1 (chosen), `quad_ridge`@L1 (cheapest gain), `quad` (today).
2. A membership attack on the L1 release. `binned_t` releases ≈ 183k numbers per
   dataset, of the order of the controls' unknowns (D2), so exact-differencing safety
   does not imply privacy.
3. A DP redesign for a formal guarantee:
   - few dimensions (e.g. `tcal` plus a few treated principal components);
   - per-row norm clipping well below √p;
   - one release without cross-fitting (5× less noise variance at the treated).

## Phase 2: end to end (design and reading rule fixed 2026-11-23, before the run)

Configs: `experiments/configs/prog_e2e_common.py` and `prog_e2e_{acic,ist,ihdp}[_search].py`.
All arms are ATT and run on the same datasets, so every comparison is paired.
- **Scores:**
  - `quad` (FedDSM default);
  - `qr` = `quad_ridge`@L1;
  - `bt` = `binned_t`@L1, the phase-1 choice;
  - FedDSM only: `bx` = N13's binned score (leaky reference).
- **FedDSM** (`dsm_*`): ps = "x" everywhere. On IHDP that means the 25 covariates
  including the site dummies, as Fed-GenMatch and R GenMatch use. It differs from
  N13's IHDP runs (ps = "site").
- **Common seeds:** FedDSM's arms share one seed per dataset, so only the score differs.
- **Fed-GenMatch:**
  - 4 matches with replacement, G4's corrections;
  - bias adjustment with each score, applied to one set of matches (estimators
    `FedMaha-BA@<score>`, `FedGM-BA@<score>`), so the score is the only difference;
  - covariates: strict outcome LASSO (1-SE) with the all-X fallback (`fgm_sel_*`), or
    all X (`fgm_all_*`);
  - weights: w = 1 locally (FedMaha, FedMaha-BA); the GA on Narval (`fgms_sel_*`:
    FedGM, FedGM-BA).
- **Data:**
  - ACIC reps 30–49 (1,540 datasets, never used);
  - IST `single_arm` and `single_arm_nt50`, reps 350–449 (never used);
  - IHDP reps 0–99 (the screen's no-harm check used them).

**Reading rule.**
- **Metrics:**
  - **ACIC, primary:** the paired log RMSE ratio over the 77 settings. Secondary: the
    paired per-setting RMSE difference and the relative-MSE z (G7).
  - **IST, IHDP:** the paired squared-error z (G1/G5), per scenario.
  - |z| > 2 = a difference.
- **P1. Does the score matter end to end?** `bt` vs `quad`, and `qr` vs `quad`, within
  FedDSM (FedDSM), Fed-GenMatch w = 1 (FedMaha-BA, `sel`) and Fed-GenMatch with the
  search (FedGM-BA). A score is **adopted** for a method if:
  - ACIC z < −2 on the primary metric; and
  - no harm: z > +2 against `quad` in any IST scenario or IHDP is harm.
- **P2. Which method, with the same safe score?** Fed-GenMatch(`bt`) vs FedDSM(`bt`),
  w = 1 and search. Fed-GenMatch is called the better federated method at this privacy
  level only if:
  - ACIC z < −2; and
  - no z > +2 on IST or IHDP.
- **P3. Cost of safety:** FedDSM `bt` vs `bx`.
- **P4. Selection:** `sel` vs `all` with each score (w = 1).
- **Multiplicity:** about 25 primary tests, so 1–2 with |z| > 2 by chance. A conclusion
  needs the same sign on all of ACIC, IST and IHDP, or a z beyond ±3.
- **Expectations,** written down so the result can contradict them:
  - `bt` helps FedDSM on ACIC (as N13's binned score did), and is neutral on IST/IHDP;
  - with `bt`, the Fed-GenMatch vs FedDSM gap stays where G7 left it (Fed-GenMatch
    ahead on per-setting RMSE, not clearly on relative MSE).

## Result (phase 2, 2026-11-23; search arms added 2026-11-24)

Runs: `results/prog_e2e_{acic,ist,ihdp}` (fast arms: 1,540 ACIC, 200 IST, 100 IHDP
datasets) and `results/prog_e2e_{acic,ist,ihdp}_search` (the GA, complete 2026-11-24).
Fed-GenMatch rows are w = 1 (FedMaha-BA) unless they say "search". Tests: `experiments/compare_prog_e2e.py` → `tests.csv` per family.
z < 0 = the first arm is better.

**ACIC (77 settings × 20 reps; mean per-setting RMSE).**

| Arm | Mean RMSE | Median ratio to FedDSM-quad |
|---|---|---|
| FedDSM, `quad` (today) | 0.309 | 1.00 |
| FedDSM, `qr` | 0.296 | 0.95 |
| FedDSM, `bt` (safe) | 0.231 | 0.76 |
| FedDSM, `bx` (leaky, N13) | 0.204 | 0.69 |
| Fed-GenMatch w = 1, selection, no BA | 0.498 | 1.78 |
| Fed-GenMatch w = 1, selection, BA@`quad` | 0.264 | 0.84 |
| Fed-GenMatch w = 1, selection, BA@`qr` | 0.265 | 0.84 |
| Fed-GenMatch w = 1, selection, BA@`bt` | 0.213 | 0.73 |
| Fed-GenMatch search, selection, BA@`quad` | 0.243 | — |
| **Fed-GenMatch search, selection, BA@`bt`** | **0.202** | — |
| Fed-GenMatch w = 1, all X, BA@`bt` | 0.239 | 0.82 |

| Test | ACIC log-ratio z (setting z, rel-MSE z) | IST z (235 / 50 treated) | IHDP z | Verdict |
|---|---|---|---|---|
| P1 FedDSM `bt` vs `quad` | **−5.3** (−5.8, −1.8) | +0.5 / −1.4 | +0.8 | **adopted** |
| P1 FGM w=1 `bt` vs `quad` | **−5.2** (−5.5, −3.2) | −1.5 / −1.4 | −1.2 | **adopted** |
| P1 FedDSM `qr` vs `quad` | −1.7 (−2.5, 0.0) | −0.6 / +0.1 | −0.5 | not adopted |
| P1 FGM w=1 `qr` vs `quad` | −0.1 (+0.2, −1.4) | −1.9 / −2.7 | −0.5 | not adopted |
| P1 FGM search `bt` vs `quad` | **−4.8** (−4.8, −2.5) | −0.5 / −1.6 | +1.2 | **adopted** |
| P1 FGM search `qr` vs `quad` | −1.5 (−1.1, −1.8) | −0.5 / −2.3 | −0.9 | not adopted |
| P2 FGM w=1 `bt` vs FedDSM `bt` | **−2.4** (−2.8, −1.3) | −0.8 / +0.1 | −0.3 | meets P2; misses the multiplicity guard |
| P2 FGM w=1 `quad` vs FedDSM `quad` | −3.0 (−4.0, +0.8) | +0.4 / −0.9 | +1.7 | — |
| **P2 FGM search `bt` vs FedDSM `bt`** | **−3.7** (−3.4, −2.4) | −0.4 / +0.2 | +0.9 | **meets P2 and the guard** |
| (ref) FGM search `bt` vs FedDSM `bx` | +0.3 (−0.2, +2.9) | 0.0 / +0.7 | +1.6 | tie on RMSE; leaky FedDSM ahead on rel. MSE |
| FGM search vs w = 1 (`bt`) | −2.3 (−1.6, −1.0) | +0.8 / +0.2 | +1.3 | search helps on ACIC only |
| (ref) FGM w=1 `bt` vs FedDSM `bx` | +1.9 (+1.2, +3.3) | −0.4 / +0.6 | +0.8 | leaky FedDSM still ahead on ACIC |
| P3 FedDSM `bt` vs `bx` (safety cost) | **+5.2** (+4.5, +5.5) | +0.5 / +0.6 | +0.7 | real on ACIC |
| P4 selection vs all X, `bt` | **−3.7** (−3.9, −1.5) | +1.0 / −0.7 | −0.2 | selection helps |
| P4 selection vs all X, `quad` | **−5.5** (−5.4, −2.0) | −0.5 / −0.6 | +0.6 | selection helps |
| P4 selection vs all X, `qr` | **−9.3** (−8.6, −5.2) | +0.6 / −0.6 | +0.3 | selection helps |

**Under the rule:**
- **P1: `binned_t`@L1 is adopted for FedDSM and for Fed-GenMatch, w = 1 and search.**
  ACIC z ≈ −5 in all three, no harm anywhere, beyond ±3 (the multiplicity guard). It cuts
  ACIC RMSE by a sixth to a quarter (FedDSM 0.309 → 0.231; Fed-GenMatch w = 1
  0.264 → 0.213; search 0.243 → 0.202).
- **`quad_ridge` is not adopted.** Its R² gain in phase 1 (0.49 → 0.68) does not reach
  the estimate. The one |z| > 2 (IST 50 treated, Fed-GenMatch, −2.7) is the 1–2 chance
  hits the rule expects among ≈ 25 tests, and it has no ACIC support.
- **P2: with the search, Fed-GenMatch is the better federated method at this privacy
  level.** With `bt`: ACIC 0.202 vs 0.231, log ratio z −3.7 (per setting −3.4, relative
  MSE −2.4). It ties on IST (−0.4 / +0.2) and IHDP (+0.9). This meets P2 and the guard
  (|z| > 3); unlike G7 and w = 1, it also holds on relative MSE.
  - w = 1 is ahead but not conclusive (−2.4; IST 50 treated +0.1).
  - Against leaky FedDSM (`bx`), the search ties on RMSE (0.202 vs 0.204, z +0.3) but
    trails on relative MSE (+2.9): Fed-GenMatch's rare large errors remain.
  - The search beats w = 1 on ACIC (−2.3) and not elsewhere (IHDP +1.3, ns).
- **P3: the safety fix costs FedDSM 0.027 of RMSE on ACIC** (0.231 vs 0.204, z +5.2),
  i.e. a quarter of the leaky score's gain over `quad`. Fed-GenMatch with the safe score
  recovers two thirds of that (0.213), but leaky FedDSM is still ahead on ACIC (+1.9
  log ratio, +3.3 relative MSE).
- **P4: strict-LASSO selection helps with every score on ACIC** (z −3.7 to −9.3), neutral
  on IST and IHDP. 3.6% of ACIC datasets selected nothing and fell back to all X. This
  replicates G7's strict-LASSO result on fresh reps (30–49), at w = 1.
- **Bias adjustment is essential on ACIC at w = 1:** without it 0.498, with `bt` 0.213.
  This is the opposite of G6 on IST, where BA did not matter.

**Against the expectations:** all three held. `bt` helps FedDSM on ACIC and is neutral on
IST/IHDP. With `bt`, the Fed-GenMatch vs FedDSM gap stays as in G7.

**Privacy of the adopted configuration:**
- Released per fold by secure aggregation: the `bt` sums, every bin with ≥ 10 controls per
  fold (no exact exposure; phase 1).
- Fed-GenMatch's bias adjustment adds one sum per site: Σ_c K_c m̂0_c over its matched
  controls (K_c = match counts), with m̂0 from the released coefficients.
- The membership-attack check on the `bt` release (item 2 below) is still open. Until it
  is done, "no exact exposure" is the only privacy claim.

**Still open:**
1. ~~Search arms~~ (done 2026-11-24, above).
2. Membership attack on the `bt` L1 release.
3. DP redesign (phase 1, "Next" item 3).

## Check E4 (2026-11-26): the `bt` L1 release contains exact two-way tables

`experiments/privacy/e4_bt_pairwise.py` → `results/privacy/e4_bt_pairwise.csv`.
The k-rule bounds only the 1D bins. But F'F per fold holds the joint count of every pair
of indicator columns (kept thresholds, binary covariates), so with the 1D counts and the
fold size, inclusion–exclusion gives **every two-way table between the discretised
covariates exactly** (binary × binary from Σ z_a z_b with z = ±1; threshold × threshold
from the orthant counts).

Share of controls that are alone in some cell of some two-way table of their fold (one of
exactly two in brackets); a few datasets per family:

| Family | controls | discretised covariates | alone | one of two |
|---|---|---|---|---|
| ACIC (10 settings, rep 30) | 1,547–3,887 | 63–66 | **60–99%** | 1–30% |
| IHDP (reps 0–4) | 608 | 25 | **49%** | 34% |
| IST (reps 350–352) | ≈ 2,760 | 31 | **9–10%** | 11–12% |

- Not an exact record disclosure: a cell reveals that exactly one control of the fold has
  that pair of bins, not who, and no outcome (F'y is released per 1D indicator only).
- But it is a uniqueness exposure: an attacker holding a target's record learns whether a
  control with that combination exists in the fold, a strong membership signal, and the
  2,000+ exact tables are the input of a reconstruction attack (as in census
  reconstruction from marginals). "No exact exposure" (phase 1) holds only for the 1D bins.
- Options: k-rule on two-way cells (would drop most thresholds); secure computation of
  the ridge solve so that only the coefficients are released (p numbers, not p²); DP noise
  on F'F (phase 1: utility lost at ε ≤ 3). Not yet decided.

## E5 (2026-11-26): membership inference, full sums vs coefficients only

`experiments/privacy/e5_bt_membership.py` → `results/privacy/e5_bt_membership.csv`
(design in the script's docstring, fixed before the run; B3 and the sign-flipped B2n/B3n
were added after the smoke test / first run, see below).

Game: controls split at random into members (the data) and non-members (same population,
not in the data), 50/50; treated public; the attacker holds the target's record (x, y).
IST `single_arm` reps 350–352, IHDP reps 0–2, ACIC 10 settings (rep 30).

| Release | Attack | ACIC AUROC | ACIC TPR @ 1% / 0.1% FPR | IHDP AUROC (TPR @ 1%) | IST AUROC (TPR @ 1%) |
|---|---|---|---|---|---|
| **Full sums (today's L1)** | two-way tables from F'F | **0.999** (0.995–1.000) | **98% / 63%** | 0.75 (6%) | 0.61 (2.4%) |
| | non-members excluded with certainty | 94% | | 16% | 6% |
| **Coefficients only** | loss under β | 0.55 (≤ 0.58) | 1.1% / 0.1% | 0.52 (0.9%) | 0.52 (1.3%) |
| | fold-out vs full gap, best sign | 0.57 (≤ 0.63) | 2.4% / 0.2% | 0.53 (2.3%) | 0.51 (1.6%) |

- **The full release identifies ACIC's controls almost perfectly** and leaks moderately
  on IHDP and IST. The attack uses only F'F (counts); it is a lower bound.
- **Releasing only the coefficients removes almost all of it**: AUROC 0.51–0.57, TPR at
  1% FPR at most 2.4% on average (chance = 1%). The residual comes from the cross-fitted
  fold-out coefficients (which the sites need for their controls' scores); members score
  *lower* on the fold-gap statistic (the other four fold-out models contain them with a
  larger weight), so B2/B3 were sign-flipped (B2n, B3n), as an attacker calibrating on
  simulated data would.
- Utility is identical (same coefficients). The cost moves to computation: the ridge
  solve (and the λ choice) inside secure computation, or a trusted aggregator.
- Not covered: reconstruction of records from the tables (would only strengthen A);
  stronger attacks on the coefficients (shadow models, LiRA); the Fed-GenMatch search
  messages.

## DP step 1: smaller releases (design fixed 2026-11-27, before the full run)

**Question** (Prof. Xiaoxiao, 2026-11-26: why does DP not work?). Phase 1 added Gaussian
noise to every summed cross-product of all features (p ≈ 270 on ACIC) and every model
with tens of features fell below R² = 0. Does DP work when the release is smaller?

**Variants** (`experiments/checks/prognostic_dp2.py`; phase 1's datasets, dataset seeds,
metrics; (ε, 10⁻⁶)-DP per control, ε ∈ {10, 3, 1}, plus L1 = no noise):
- `bt_all_cons`: phase 1's `binned_t` (reproduction; checked equal on one dataset per
  family before the run);
- `bt_all`: the same with the **tight sensitivity**: the release holds only the upper
  triangle of F'F, so one control changes it by at most √((p² + p)/2 + p + 1), not
  √(p² + p + 1) (tested in tests/test_prognostic_private.py);
- `bt_selc_q` / `main_selc`: binned score at the treated **quartiles** / main effects only,
  on the covariates of the strict outcome LASSO among the controls. **Reference only**:
  that selection releases the controls' cross-products and is not protected here;
- `bt_selt_q` / `main_selt`: the same on the covariates of the outcome LASSO among the
  **treated** (min-loss rule; free under the single-arm assumption);
- `<variant>_psd` (added after a 3-dataset smoke test, before the full run): the same
  noise draw, each fold's noisy F'F projected to the nearest positive semi-definite matrix
  (post-processing, so the guarantee is unchanged). The smoke test showed blow-ups that
  were not monotone in ε (one ACIC dataset: R² 0.39 at ε = 3, −7·10⁷ at ε = 10): an
  indefinite noisy F'F, not the noise size.

**Reading rule (fixed now).** Reference at each ε: phase 1's 2-number model `tcal`
(median treated R², ACIC 0.31 / 0.30 / 0.16 at ε = 10 / 3 / 1; IHDP 0.17 / 0.15 / 0.07;
IST Brier 0.102).
- A variant **works under DP at ε** if its median treated R² beats `tcal`'s on ACIC and
  IHDP, and its IST Brier is ≤ `tcal`'s, at that ε.
- Primary level ε = 3 (as phase 1). Adoptable variants: those not relying on the control
  selection (`bt_all*`, `*_selt*`). The `*_selc*` variants measure what a protected
  control selection would buy.
- Also reported: share of datasets with R² < 0 (instability), median p, released numbers.
- Not in this step: noise on the coefficients only (needs its sensitivity bound checked),
  end-to-end Fed-GenMatch with a DP score, the membership audit of the DP releases.

Out: `results/checks/prognostic_dp2/` (`--summarize` → summary.csv).

### DP step 1: results (2026-11-27; ACIC 770, IHDP 100, IST 100 datasets)

Median treated R² (ACIC, IHDP) and Brier (IST, lower is better); p = median features.
Reference `tcal` (2 numbers): ACIC 0.31 / 0.30 / 0.16, IHDP 0.17 / 0.15 / 0.07 at
ε = 10 / 3 / 1; IST Brier 0.102. Reproduction: `bt_all_cons` equals phase 1's
`binned_t` exactly on the checked datasets.

| Variant | p (ACIC) | ACIC: none / ε10 / ε3 / ε1 | IHDP: none / ε10 / ε3 / ε1 | IST Brier: ε10 / ε3 / ε1 |
|---|---|---|---|---|
| all covariates, phase 1 sensitivity | 273 | 0.79 / −0.78 / −3.2 / −63 | 0.90 / −0.05 / −0.49 / −11 | 0.123 / 0.145 / 0.153 |
| all covariates, tight | 273 | 0.79 / −0.50 / −2.1 / −18 | 0.90 / −0.04 / −0.21 / −1.5 | 0.112 / 0.143 / 0.159 |
| all covariates, tight + PSD | 273 | 0.79 / −0.04 / −0.16 / −0.35 | 0.90 / 0.00 / −0.41 / −0.98 | 0.100 / 0.106 / 0.115 |
| treated-selected, binned, PSD | 67 | 0.62 / 0.01 / −0.03 / −0.15 | 0.72 / 0.21 / 0.04 / −0.21 | 0.093 / 0.102 / 0.110 |
| treated-selected, main, PSD | 32 | 0.43 / 0.02 / −0.02 / −0.08 | 0.72 / 0.29 / **0.17** / −0.02 | 0.089 / **0.099** / 0.112 |
| *control-selected, binned, PSD (ref.)* | 25 | 0.65 / 0.30 / 0.05 / −0.06 | 0.91 / 0.37 / 0.07 / −0.21 | 0.090 / 0.096 / 0.112 |
| *control-selected, main, PSD (ref.)* | 9 | 0.45 / 0.32 / 0.14 / −0.02 | 0.90 / 0.48 / 0.21 / −0.02 | 0.089 / 0.097 / 0.111 |

Under the rule (works at ε if it beats `tcal` on ACIC and IHDP and matches its IST Brier):
- **No adoptable variant works under DP at ε = 3, or at ε = 10: all fail on ACIC**, where
  the best adoptable median R² at ε = 3 is −0.02 (`tcal` 0.30). On IHDP and IST the
  treated-selected main-effects model passes at ε = 3 (0.17 vs 0.15; Brier 0.099).
- Even the unprotected control selection with main effects only (p = 9) reaches 0.14 on
  ACIC at ε = 3, half of `tcal`. So on ACIC the 2-number model stays the best DP option.
- **What helped:** the PSD repair (post-processing) removes the blow-ups: all covariates
  at ε = 10 from −0.50 to −0.04, and the share of datasets with R² < 0 falls in every
  variant. The tight sensitivity helps less (noise ≈ 1/√2). Fewer features help most.
- **Treated-outcome selection** (min-loss rule) keeps a median of 31 covariates on ACIC
  against 7 for the control selection (1-SE), and fewer on IHDP (6 vs 12) and IST (3.5 vs
  11; empty, so all covariates, on 16% of IHDP and 34% of IST datasets). It fits Y(0)
  worse without noise (ACIC 0.62 vs 0.65 binned; IHDP 0.72 vs 0.91), consistent with the
  end-to-end selection run (docs/fedgm_selection.md, Part III).
- Not tested (hypothesis for why ACIC stays hard even at p = 9): ACIC's outcome is
  clipped to a wide treated-based bound, so after scaling the signal in F'y is small
  against noise of fixed size. A tighter outcome bound or noise on the coefficients only
  are the next candidates.

`python experiments/checks/prognostic_dp2.py --summarize` → `results/checks/prognostic_dp2/summary.csv`.
