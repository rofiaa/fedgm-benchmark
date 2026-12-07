nar# The proposed heavy-tail-aware pipeline, against ours (design fixed 2026-12-04, before the run)

## Question

The user shared a proposed Fed-GenMatch pipeline for long-tailed covariates (2026-12-04) and
asked to run it on heavy-tailed data and on our previous benchmarks. Does it beat our current
pipelines, and are its confidence intervals valid?

Already known from a quick check (`docs/fedgm_tails_se.md`), before this design: with **no
search**, the proposed normal-score scaling was worse than raw covariates in 4 of 4 long-tailed
scenarios. This run tests the proposal as a whole, search included.

## Arms (one seed per dataset; ATT; 4 matches with replacement)

| Config | Estimand | What it is |
|---|---|---|
| `ht_ns` | `FedGM` | **The proposal**, normal-score version |
| `ht_iqr` | `FedGM` | **The proposal**, its alternative scaling: (x − median) / IQR of the treated |
| `ht_cur` | `FedLW` | Ours, no search: LASSO-slope weights (G15, G17) |
| | `FedGM` | Ours, short search: warm start, Wasserstein-1, stopping rule κ = 0.25, w = 2 |
| | `FedMaha` | Equal weights |
| `ht_reg` | `Reg` | The outcome model alone (G16) |
| `ht_full` | `FedGM` | The current full search (max SMD, cold start). New data only; on ACIC, IST and IHDP it is `ob_max` in `results/fedgm_objswap_<fam>` |
| `ht_dsm`, `ht_ps` | FedDSM, pooled propensity weighting | Comparators, new data only |

**The proposal, as implemented:**
- covariates scaled by the treated distribution (normal scores clipped at 1/(2 n_t), or
  median / IQR; SD where the IQR is 0); binary columns unchanged; no further scaling;
- outcome LASSO among controls (1-SE);
- genetic search: population 50, warm start at |β|, max Wasserstein-1, stop at the first
  generation that improves by less than 0.01 / √n_t;
- bias correction by a Huber ridge on all covariates, and, to separate the two, by our
  `binned_t` score;
- standard errors below.

**Departures from the proposal, and why:**
- The LASSO is not sample-split. Selecting on one half of the controls and matching on the other
  would change every arm. The intervals ignore selection, as ours do.
- Wasserstein-1 uses the treated deciles, not 100 quantiles.
- The kernel-ridge alternative is not run: it was screened before and lost to `binned_t` (N22).
- Everything runs centrally. The secure matching it needs is not built.
- No trimming: it changes the target patients.

## Standard errors (reported for every matching arm)

`se_prop` (as proposed), `se_pop`, `se_cond`: formulas in `docs/fedgm_tails_se.md`. 95% coverage of
the true effect in the treated patients at hand.

## Data

| Data | Datasets | Notes |
|---|---|---|
| **Heavy-tailed ACIC** (new, `src/dgps/heavytail.py`) | 4 tail levels × 100 | Real ACIC covariates. 5 continuous ones are mapped through their ranks to Lomax(α), α ∈ {1.5, 2, 3}, or to a normal. Treatment, outcomes, sites and truth depend on ranks only, so they are **identical** across tail levels: only tail heaviness changes |
| Long-tailed simulation (N20) | 5 scenarios × 100 | |
| ACIC 2016 | 1,540 (reps 30–49) | Same datasets as the current results |
| IST single-arm | 200 (reps 350–449) | Same |
| IHDP | 100 | Same |
| LaLonde: NSW treated vs PSID-1 and vs CPS-1 | 2 | Illustration only: one estimate each, benchmark $1,794 with SE $671. It cannot rank methods (N6) |

MIMIC-IV needs credentialed access and is one hospital, so it is not used.

## Reading rule (fixed now)

Primary arm for the proposal: the better of `ht_ns` / `ht_iqr` **by its Huber-ridge correction on
heavy-tailed ACIC**, named before looking at the other data. References: `ht_cur` `FedLW` (ours) and the
full search. Paired squared errors (ACIC: log RMSE ratio over the 77 settings); z < 0 = better.

The proposal **replaces** our pipeline only if, against `FedLW`, z < −2 on at least 2 of the 3 heavy-tail
levels and z ≤ 2 on every other benchmark. Otherwise it is not adopted. Parts of it that help on
their own are reported as leads, not adopted.

An SE is **usable** if its coverage is 92–98% on every benchmark.

**Expectations:** the normal-score version is clearly worse on heavy tails, because controls beyond
the treated range all look identical to the most extreme treated patients. The IQR version is close
to ours. Every SE undercovers on ACIC, where matching bias is large.

Out: `results/fedgm_heavytail_<data>`; `python -m experiments.compare_fedgm_heavytail`.

## Results (2026-12-04; Narval)

Datasets: heavy-tailed ACIC 400, long-tailed simulation 500 (7 reps rerun after a faulty node,
`nc10901`; the 30 datasets it had finished were reproduced exactly), ACIC 1,540, IST 200, IHDP 100. One ACIC dataset has no
bias-adjusted row for some arms.

**Verdict under the rule: the proposal is not adopted.** Its primary arm (normal scores, Huber) beats our
no-search method on 3 of 3 heavy-tail levels, but loses on all 5 long-tailed scenarios (z +5.6 to +11.3)
and on ACIC (z +14.6).

RMSE, and z against our no-search method (z < 0 = better):

| Arm | Tail 1.5 | Tail 2 | Tail 3 | Normal | ACIC |
|---|---|---|---|---|---|
| ours, no search | 0.179 | 0.142 | 0.112 | 0.084 | **0.196** |
| ours, short search | 0.138 (−7.4) | 0.121 (−5.3) | 0.113 (+0.2) | 0.085 | 0.197 (+0.5) |
| **current full search** | 0.121 (−9.6) | 0.106 (−7.5) | 0.090 (−6.5) | 0.080 (−1.3) | 0.202 (+1.9) |
| proposal, normal scores | 0.082 (−11.3) | 0.082 (−9.1) | 0.082 (−5.9) | 0.082 | 0.341 (+14.6) |
| proposal, IQR scaling | 0.156 (−3.8) | 0.108 (−6.4) | 0.081 (−6.1) | 0.084 | 0.347 (+16.2) |
| normal scores + our correction | 0.088 (−11.6) | 0.088 (−9.4) | 0.088 (−5.4) | 0.088 | 0.211 (+2.8) |
| FedDSM | 0.115 (−10.4) | 0.105 (−7.9) | 0.098 (−3.4) | 0.071 (−2.9) | not run |
| outcome model alone | 0.216 | 0.215 | 0.214 | 0.213 | 0.255 (+6.5) |

Long-tailed simulation, RMSE:

| Arm | Gaussian | lognormal latent | lognormal observed | t3 latent | t3 observed |
|---|---|---|---|---|---|
| ours, no search | 0.104 | 0.076 | 0.129 | 0.087 | 0.094 |
| current full search | 0.114 (+2.4) | 0.078 | 0.133 | 0.089 | 0.105 (+2.9) |
| proposal, normal scores | 0.160 | 0.147 | 0.265 | 0.131 | 0.186 |
| normal scores + our correction | 0.121 | 0.104 | 0.255 | 0.098 | 0.154 |

IST and IHDP mostly tie (|z| ≤ 2.1 for every arm).

**What this changes: a genetic search is worth its rounds when covariates are heavy-tailed.** On the new
data the no-search method is 25–48% worse than the full search at the three tail levels (z +6.5 to +9.6;
bias 0.163 vs 0.103 at tail 1.5). On ACIC, IST, IHDP and the long-tailed simulation it was as good or better.
So G15 and G17 do not extend to heavy tails. FedDSM ties the full search at all three tail levels.

**Scaling depends on what drives the outcome.**
- The new ACIC outcomes depend on the covariates' **ranks** by construction, so a rank-based scaling
  is identical at every tail level. This favours the proposal, and was noted before the run.
- In the long-tailed simulation the same scaling loses in every scenario.
- Raw covariates fail in the first case, normal scores in the second. Neither is safe alone.

**The Huber correction is the main reason the proposal fails on ACIC:** replacing it with our correction
takes RMSE from 0.341 to 0.211. It is not a coding error: on 77 ACIC datasets an ordinary linear ridge does
as badly (0.301 vs Huber 0.293; ours 0.196; no correction 0.346). A linear model cannot fit ACIC's outcomes.

**Intervals: none is usable.** Coverage (proposed formula) is 92–99% on IST, IHDP and most long-tailed scenarios,
but 85% on ACIC and 48–77% on heavy-tailed ACIC for the no-search method. The causes differ (post-hoc check, 2026-12-04:
intervals rebuilt with the estimator's actual SD over repeated datasets). On ACIC the SE is about 20% too small, and the
right SD would give about 93%. On heavy-tailed ACIC the SE is already large enough, but the bias is 1.6–2.2 SDs, so
the right SD gives only 39–68%: no SE formula or bootstrap can fix that. The proposal's own
arm covers 94% on heavy-tailed ACIC but 63% on ACIC.

**LaLonde (illustration; benchmark $1,794, SE $671):** proposal, normal scores $4,838 (PSID) / $3,043 (CPS);
proposal, IQR $1,672 / $1,917; ours, no search $2,851 / $1,902; outcome model alone $2,032 / $1,328; FedDSM
$1,119 / $1,566; pooled weighting $1,759 / $1,184. Two estimates cannot rank methods.

**Expectations vs results:** wrong on the normal scores (best, not worst, on the new ACIC data, by
construction; worst on the simulation). Right that every interval undercovers on ACIC.

**Limits:** one new data family, whose outcome design we chose; the three tail levels share the same treatment and
outcomes, so they are one piece of evidence, not three.
