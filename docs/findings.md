# Findings on the authors' code and paper

> **Logs by project (2026-11-19).** This file keeps F1–F7, N1–N20 and new findings on
> the shared datasets and baselines (N21 onwards). New Fed-GenMatch findings go in
> `docs/findings_fedgm.md` (G1, …), new FedDSM findings in `docs/findings_feddsm.md` (D1, …).

Issues found while wrapping Khellaf, Bellet & Josse (arXiv:2505.17961v4) and its code
(`third_party/FedCausal-ObservationalStudies`, commit `e5f4409`). The submodule is never
edited; each entry says how our wrapper (`src/estimators/fed_ps.py`) handles it.
Line numbers refer to `FedCaus_Obs/scripts/DGP_Fed.py` unless stated.

| # | Finding | Affects paper results? | Our handling |
|---|---|---|---|
| F1 | Site ordering breaks for K ≥ 10 | Possibly F.1 / Table 1 (K = 30); not in repo | Columns reordered |
| F2 | Site-wise Hajek IPW is inconsistent | **No**: all published figures use HT | `Hajek_pooled` added; `Hajek` parity-only |
| F3 | DGP A/B parameters: notebook ≠ paper; Fig. 2 true ATE not reproduced | Fig. 2 true-ATE line; **unresolved** | Paper values default, notebook as variants |
| F4 | Known FedAvg client drift (E > 1, fixed step, label-skewed sites) | Notebook Fig. 2a AIPW uses E = 3, T = 30 | Default E = 1, standardized X, stopping rule |
| F5 | "Fed-AIPW unbiased at all overlap levels" (text) vs Fig. 2b | Text vs figure | Reproduction target narrowed |
| F6 | `train_NN` early stopping keeps the last epoch, not the best | Minor; MW-NN results | Kept for parity; documented |

---

## F1. Membership-weight columns are in alphabetical site order (K ≥ 10)

**What.** Every membership classifier returns one column per site in *sorted-label*
order, `client1, client10, client11, client2, …`:
- `MW_estimation_pooled`: `LogisticRegression.predict_proba` (l. 360)
- `federated_logistic_regression`: `pd.get_dummies(df["client"])` fixes the order of
  the rows of Θ (l. 296)
- `train_NN`: `LabelEncoder` (l. 1291–1292)
- `MW_RF` branches: `RandomForestClassifier.predict_proba` (l. 1707, 2616)

The columns are then named and combined *positionally* as sites 1..K: `omega_mw_{k+1}`
(l. 334), `omega_mw_pool_{k+1}` (l. 352–353), `mw_logistic{k+1}`, then
`membership_weighting_vectorized(ω, ê_local)` (l. 369), which multiplies column k of ω
with site k's local score. For K ≤ 9 the two orders coincide; from K = 10 site 2's local
score is weighted by site 10's membership probability, and so on.

**Evidence.** 11 well-separated sites (`X1 = 3·H + noise`), authors'
`MW_estimation_pooled`; for each site, the column with the largest mean ω̂ over that
site's rows is `[0, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2]` instead of `[0, 1, …, 10]`.
No code path in the repo or notebook reorders the columns. The notebook only runs K = 3;
the K = 30 experiment (Table 1) and App. F.1 (large K) are not in the repo, so whether
they were affected cannot be checked.

**Our handling.** `fed_ps._site_order_numeric` maps the authors' columns back to numeric
order (`6469dc6`); our FedAvg loop builds classes in numeric order (`d321486`).
Test: `tests/test_fed_ps.py::test_membership_columns_in_numeric_site_order_for_k_ge_10`
(pooled and FedAvg).

---

## F2. The site-wise Hajek estimator is inconsistent

**What.** With `ht_or_hajek="Hajek"`, the final estimators call `ipw_function` (l. 377;
Hajek branch l. 393–398) on each site's rows with the **global** ê, then average the
sites with weights n_k/n (e.g. the `MW_logistic` block, l. 2006–2027). Within site k the
normalizer Σ_{i∈k} W_i/ê(X_i) estimates n_k · E[e_k(X)/e(X) | H = k], which is not n_k
because the global e(X) ≠ e_k(X). So each site's normalized mean is not that site's
E[Y(1)], and the n_k-weighted average does not undo it. HT has no normalizer: its
per-site sums average back to the pooled HT estimator, which is consistent. Normalizing
once over all sites ("pooled Hajek") is also consistent.

**Evidence.** Mini MC, poor local overlap, pooled logistic MW, 100 reps:

| DGP | Site-wise Hajek (authors) bias | Pooled Hajek bias | HT bias |
|---|---|---|---|
| B (MW well specified), τ = 4.83 | −1.035 ± 0.014 (`6de3c74`) | +0.004 ± 0.025 (`d321486`) | +0.015 ± 0.031 |
| A (MW misspecified), τ = 8.46 | −1.736 ± 0.022 (`6de3c74`) | +1.060 ± 0.030 (`d321486`) | +0.943 ± 0.040 |

In A the pooled Hajek shares HT's upward bias, which comes from the misspecified
logistic membership model (the paper: logistic MW is well specified only in DGP B).

**F2 does not affect the published figures.** Every `estimate_ipw` call in
`notebooks/simulations.ipynb` uses `ht_or_hajek="HT"`: Fig. 2 (all three overlap levels,
both DGPs: cells 7, 15, 25, 34, 43, 51) and Fig. 3 (cell 59). `estimate_aipw` has no
Hajek option. The issue only matters to someone calling the code with `"Hajek"`.

**Our handling.** `ipw_type="Hajek_pooled"` (`d321486`); `"Hajek"` reproduces the
authors' estimator and is used only in parity tests. HT is primary in the benchmark.
Tests: `tests/test_fed_ps_parity.py::test_ipw_mw_logistic_matches_authors[*-Hajek]`,
`tests/test_fed_ps.py::test_hajek_pooled_normalizes_over_all_sites`,
`tests/test_fed_ps.py::test_hajek_terms_average_to_tau`.

---

## F3. DGP parameters differ between the notebook and the paper — **unresolved**

**Status.** Timeboxed to one hour (17:59–18:01 on 2026-10-24; closed early after the
checks below ran out of hypotheses). The parameter differences are documented; the
figure's true-ATE values are **not** reproduced by any parameter set we can derive from
the paper or the code. Needs input from the authors.

**What.** `notebooks/simulations.ipynb` vs the paper's App. D:

| Parameter | Notebook | Paper | Default in `src/dgps/authors.py` |
|---|---|---|---|
| DGP A n_k | 500 (`50 * dim_x`) | 650 (Table 3) | 650 (`N_K_NOTEBOOK` = 500) |
| DGP A μ₃ | (3, 3, 3, 1, …) | (2, 2, 2, 1, …) (Table 3) | (2, 2, 2) (`MU3_NOTEBOOK` = 3) |
| DGP B n | 1500 | 4000 (Table 4) | 4000 (`N_B_NOTEBOOK` = 1500) |
| γ_k | leading 0, 11 entries | 10 entries | notebook's |
| Outcome μ₁, μ₀ | squares of X1–X6, interactions X10·intercept / X1·intercept | squares of X1–X5, X9·X10 / X1·X10 (Table 2) | notebook's (`generate_Y`) |
| Reps, poor overlap | `n_simulations = 1` (cells 24, 33) | 800 | — |

The γ shift: `treatment_cols = X1..X10 + ["intercept"]` puts the intercept *last*, so
the notebook's leading 0 multiplies X1 and the last entry multiplies the intercept.
The outcome differences come from `generate_Y`'s polynomial branch iterating over
`outcome_cols` (which include the intercept).

**Fig. 2's true-ATE lines, measured.** Page 7 rendered at 600 dpi; the red line's pixel
row interpolated between the two neighbouring gridlines: **DGP A 8.72** (left panel
8.707, middle 8.734), **DGP B 4.78** (4.776).

**What we get** (Monte Carlo, MC SE ≤ 0.008):

| Candidate | DGP A true ATE | Gap to 8.72 |
|---|---|---|
| Code outcome, notebook μ₃ = (3,3,3) | 9.776 | +1.06 |
| Code outcome, paper μ₃ = (2,2,2) | 8.456 | −0.27 |
| Paper Table 2 outcome formula, paper μ₃ | 7.47 | −1.25 |
| Paper Table 2 outcome formula, notebook μ₃ | 8.80 | +0.08 |
| Plotter `tau_star="expectancy_of_tau"` (linear-β formula) | ≈ 3.05 | — |

DGP B: ours 4.831, the figure 4.78, the notebook's hard-coded `tau_star=4.74` (cell 37):
three different values for the same estimand.

**Exact values (2026-11-04).** Both outcome versions have τ(x) = μ₁ − μ₀ with every
polynomial coefficient differing by 1/3, so the true ATE follows from the Gaussian
moments in closed form. Code outcome: **A 8.450, B 4.833** (our MC truths 8.456 and
4.831 agree, an independent check of `true_ate`). App. D Table 2 formula: A 7.472
(8.806 with the notebook's μ₃), **B 4.028**. Fig. 2's DGP B line (4.78) rules out the
Table 2 formula, so the published figure was produced with the code's outcome; our
setup (code outcome and γ, paper n_k, n and μ₃) is the closest available reproduction.
The DGP A gap (8.72 vs 8.45) remains.

**Ruled out.**
- *Notebook μ₃ with the code's outcome*: 9.78, far from 8.72.
- *Paper's Table 2 formula*: 7.47 with the paper's μ₃. With the notebook's μ₃ it gives
  8.80, closest of all, but that mixes the paper's outcome with the notebook's
  covariates, and the code cannot produce that outcome.
- *Unequal site weights*: per-site ATEs (paper μ₃) are 6.655 / 6.415 / 12.287; 8.72
  needs weight 0.38 on site 3 (0.22 with the notebook's μ₃), not 1/3 from equal n_k.
- *Other μ₃*: the code's outcome reaches 8.72 near μ₃ ≈ (2.25, 2.25, 2.25), which
  neither source uses.
- *The Plotter's other option*: the linear-β formula gives ≈ 3.05.
- *An older code version*: the submodule has one upload commit (`c140d28`) plus a
  folder rename (`e5f4409`); no history to compare.
- *Monte Carlo noise*: MC SE ≤ 0.008, versus gaps of 0.05–0.27.

The *estimates* match the figure better than the true-ATE line does: Fed-MW (logistic)
IPW median ≈ 9.25 in Fig. 2b vs 9.34 in our MC (`d321486`). So the bias we report
relative to our true ATE (+0.89 median) is larger than the figure suggests (≈ +0.55).

**Our handling.** Defaults follow the paper; `dgp_a_notebook_params()` /
`dgp_b_notebook_params()` and the constants above give the notebook's values
(`d321486`). Parity tests run on the notebook's settings
(`tests/conftest.py::dgp_a_poor`); the mini MC runs both μ₃ (`A`, `A_mu3nb`).

---

## F4. FedAvg membership weights: known client drift with E > 1

**What.** This is the well-known *client drift* of FedAvg: with more than one local
step per round (E > 1), a fixed step size η, and heterogeneous (here maximally
label-skewed) sites, FedAvg converges to a fixed point that is not the minimizer of the
global loss, with a bias that shrinks with η·E (e.g. Karimireddy et al., 2020,
"SCAFFOLD"; Li et al., 2020, "On the Convergence of FedAvg on Non-IID Data"). It is not
a coding error. `federated_logistic_regression` (l. 291–317) is FedAvg with E
full-batch local steps; for membership weights every site holds a *single* class
(H = k), the most extreme label skew, so local steps pull Θ toward "everything is my
site". The paper's App. C.2 notes convergence to the centralized solution "with a
suitable choice of learning rate and a moderate number of local steps".
The notebook's `federation_parameters_omega` is T = 30, η = 0.1, E = 3; it is passed in
the no-overlap DGP A **AIPW** cell (cell 8) and the DGP B no-overlap IPW cell (cell 15).

**Evidence.** One DGP A dataset (paper μ₃, seed 7), unscaled X, 30 000 rounds without
early stopping, max |ω̂_FedAvg − ω̂_pooled| and τ̂ difference:

| E | η | max abs ω gap | τ̂ gap |
|---|---|---|---|
| 3 | 0.1 | 0.132 | −0.344 |
| 3 | 0.01 | 0.026 | −0.036 |
| 1 | 0.1 | 1.6e−4 | −0.0004 |

At the notebook's T = 30 the fit is also far from converged (max ω gap 0.48 on the
parity dataset). With E = 1 on unscaled X, η ≥ 0.3 diverges and η = 0.1 needs
1400–2000 rounds.

**Our handling.** `FEDAVG_MW_DEFAULTS`: E = 1, η = 1, X standardized by its global
mean/SD, stop at relative Θ change < 1e−6, cap T = 1000; `mw_rounds` / `mw_converged`
are returned (`d321486`). In the mini MC every rep converged (max 105 / 309 / 934
rounds for A / A_mu3nb / B) and agreed with the pooled fit to 3 decimals.
`FEDAVG_MW_NOTEBOOK` (T = 30, E = 3, η = 0.1, unscaled) reproduces the authors exactly.
Tests: `tests/test_fed_ps.py::test_converged_fedavg_matches_pooled_fit[A, B]`,
`tests/test_fed_ps_parity.py::test_ipw_mw_logistic_matches_authors[logistic_fedavg-*]`.

---

## F5. Fed-AIPW with logistic MW is biased in DGP A (poor overlap), as Fig. 2b shows

**What.** §4.1 says Fed-AIPW "remains unbiased across all overlap levels by double
robustness". In DGP A, however, *both* nuisance models are misspecified for Fed-MW
(logistic): the membership model (the paper: logistic MW is well specified only in
DGP B) and the linear outcome model (the outcome is polynomial). Double robustness then
gives no guarantee. Fig. 2b (top) agrees with this, not with the text: the hatched green
box (Fed-MW logistic, AIPW) sits at ≈ 9.5 against a true-ATE line at ≈ 8.7, while
Fed-MW (NN) AIPW is centred on the line.

**Evidence.** 20 reps, pooled logistic MW, pooled-OLS outcome (`fed_ps.estimate(aipw=True)`):
DGP A (paper μ₃, τ = 8.456) bias +0.75 (SD 0.19); DGP B (τ = 4.831) bias +0.02 (SD 0.15).
Same with the authors' FedAvg-SGD outcome fit (+0.75 / +0.02).

**Our handling.** CLAUDE.md's reproduction target now reads "Fed-AIPW unbiased when
either nuisance model is well specified (MW-NN, or DGP B)". AIPW parity:
`tests/test_fed_ps_parity.py::test_aipw_mw_logistic_matches_authors[ols, fedavg]`.

---

## F6. `train_NN`'s early stopping restores the last epoch, not the best

**What.** `train_NN` (l. 1277–1357) keeps `best_model_state = model.state_dict()`
(l. 1338) when the epoch loss improves and calls `model.load_state_dict(best_model_state)`
after training (l. 1346). `state_dict()` returns references to the live parameter
tensors, not a copy, so the "best" snapshot keeps changing with the model and the
restore is a no-op: the returned net is the one from the last epoch, i.e. 5 epochs
(the patience) after the best training loss, or epoch 100. A copy
(`copy.deepcopy(model.state_dict())`) would be needed.

**Evidence.** Minimal reproduction: `m = nn.Linear(2, 1); best = m.state_dict();
m.weight += 1` → `best["weight"]` has changed too.

**Impact.** Small: the training loss is being minimized with no regularization, and
5 extra Adam epochs rarely move far from the best epoch; the stopping rule itself still
works. MW-NN behaves as the paper reports in our check (20 reps, `mw="nn"`, IF only):
AIPW bias −0.03 ± 0.04 in DGP A (logistic MW: +0.77) and −0.03 ± 0.02 in DGP B.

**Our handling.** `fed_ps` calls the authors' `train_NN` unchanged (parity:
`tests/test_fed_ps_parity.py::test_ipw_mw_nn_matches_authors`,
`::test_aipw_mw_nn_matches_authors`). Also: `train_NN` trains on the **pooled** data
(not FedAvg as in the paper's App. C), and with `rerun_NN=False` it returns the cached
model object instead of probabilities; `fed_ps` always passes `rerun_NN=True`.

---

## F7. The generator was not reproducible from its seed (our wrapper) — **fixed**

**What.** Two sources, found when Narval and the Mac produced different data for the
same `data_seed` (ps_mc reps 0–20: identical seeds, Fed-IPW-logistic τ̂ differing by up
to 1.2; true ATEs differing within MC error).
1. *DGP A and B, across machines.* The covariates are drawn with numpy's legacy
   `multivariate_normal` (directly in DGP B, through `scipy.stats.multivariate_normal.rvs`
   in DGP A), which colours standard normals with an SVD factor of Σ. Every Σ here has
   a repeated eigenvalue (e.g. 1,…,1,6 for I + 0.5J), so the factor is unique only up to
   a rotation within that eigenspace, and Apple Accelerate and OpenBLAS return different
   ones. Same normals, different rotation, different X. On one machine, DGP A repeated
   exactly.
2. *DGP B, on any machine.* `generate_multivariate_mixtures_of_normals` picks mixture
   components with Python's `random.choices`; `generate()` seeded only numpy's RNG.
   Two calls with the same seed gave different data.

**Effect.** Every dataset was a valid draw from the intended distribution, so the
preliminary MC metrics (results/ps_mc, not committed) are statistically valid, but the
datasets cannot be regenerated, so later estimators (GenMatch) could not be run on them.

**Fix** (`src/dgps/authors.py`, `_seeded_generator`; the submodule is unchanged).
`generate()` now seeds and restores both numpy's global RNG and `random`, and swaps in
a Cholesky sampler (`_mvn_cholesky`) for the two multivariate-normal calls. The Cholesky
factor is unique; any factor gives the same N(μ, Σ); the sampler consumes the same
standard normals, so all later draws (W, noise) stay aligned. Datasets therefore differ
from those drawn before the fix (same distribution). Tests: `tests/test_dgps.py`.
Cross-machine agreement is checked on reps 0–1 of the rerun.

## Checks of flagged results

### N1. NN IPW-HT bias in DGP A: not confirmed at 100 reps

**Flag.** A 20-rep check (`f733b73`) gave Fed-IPW-HT with MW-NN a bias of −0.34 ± 0.12
in DGP A (paper μ₃, τ = 8.456).

**Recheck.** 100 reps, IF inference
(`experiments/checks/nn_ipw_dgp_a_recheck.py` → `results/checks/nn_ipw_dgp_a_recheck.csv`):

| Method | Bias ± MC SE | Median bias | SD | Mean IF SE | IF coverage | min ê |
|---|---|---|---|---|---|---|
| NN, IPW-HT | −0.095 ± 0.053 | −0.200 | 0.529 | 0.751 | 0.98 | 1.9e−3 |
| NN, AIPW | −0.036 ± 0.021 | −0.068 | 0.213 | 0.252 | 0.98 | 1.9e−3 |
| logistic, IPW-HT | +0.930 ± 0.037 | +0.892 | 0.370 | 0.642 | 0.92 | 1.9e−2 |

**Conclusion.** The −0.34 was Monte Carlo noise (≈ 2 MC SE). At 100 reps the mean
bias is −0.10 ± 0.05, within 2 MC SE of zero. The median (−0.20) sits below the mean:
NN membership weights push the smallest global ê to ≈ 2e−3 (ten times smaller than
with logistic MW), which gives IPW-HT a right tail. Recheck in the six-scenario MC.

### N2. GenMatch pilot: every matching estimate is biased downward — matching discrepancy, not a bug

**Flag.** GenMatch pilot (`experiments/configs/gm_mc.py`, reps 0–1, all six scenarios,
`results/gm_mc`): GM, GM-BA, Maha and Maha-BA all underestimate the ATE in all 12
datasets, by −0.17 to −0.84, including good overlap, where the PS estimators are
unbiased. AI-SE coverage mostly fails.

**Check.** `experiments/checks/matching_bias.py` → `results/checks/matching_bias.csv`:
Mahalanobis matching with the same covariates and Match settings, compared with the
sample ATE mean(Y1* − Y0*):

| | Error vs sample ATE (12 datasets) |
|---|---|
| Maha (no adjustment) | −0.34 to −0.88 |
| Maha-BA, Z = X (linear; our GM-BA / Maha-BA) | −0.26 to −0.68 |
| Maha-BA, Z = X, X², X_iX_j | −0.10 to +0.10 |

Rebuilding the estimate from `index.treated`/`index.control`/`weights` reproduces
Match's number exactly.

**Conclusion.** The matches are correct: once the bias adjustment can represent the
quadratic outcome, the bias disappears. The bias is 1:1 matching's discrepancy in
11 continuous dimensions times the outcome's curvature (Abadie & Imbens 2006), and it
does not shrink much at n = 2000–4000. Linear bias adjustment removes only part of it.
A quadratic Z gives matching a correctly specified outcome model, while our AIPW
outcome models are linear in X. A fair comparison needs the same outcome-model class
on both sides (open decision).

### N3. GenMatch never reaches balance on the ATE; on the ATT it does (IHDP)

**Flag.** In the IHDP ATE run (`results/ihdp_mc`, 100 replications), GenMatch's
lexical fitness, the smallest balance p-value after matching, lies between 1e-7 and
6e-5 in every replication. The learned weights stay close to uniform, and GM-BA is no
better than Mahalanobis-BA. On the authors' DGPs (`results/gm_mc` pilot) it lies
between 1e-13 and 0.02.

**Check.** On IHDP replication 0, a short search (pop 200, 30 generations) and
MatchBalance on the same balance matrix:

| | Min balance p-value | Worst terms (std. diff. ×100) |
|---|---|---|
| GenMatch, ATE | 4e-7 | x3² (−23), x9 (22), site-5 dummy x23 (−15) |
| Mahalanobis, ATE | 4e-16 | x3² (−47), x1·x3 (31), x23 (−36) |
| GenMatch, ATT | 0.22 | about ±10 |
| Mahalanobis, ATT | 0.007 | x5² (24) |

genmatch-lalonde's IHDP run (ATT) reported 0.25.

**Conclusion.** The code is correct; the estimand is the problem. On the ATE, each of
the 608 controls needs a treated match among only 139 treated, and some regions have
almost none: X18 = 0 has 1 treated and 26 controls, site 5 has 2 treated and 53
controls. The weights cannot create treated units, so the imbalance is structural
(one-sided overlap). In the full ATT run (`results/ihdp_att_cc`, Narval), the min
p-value is 0.15–0.32 in every replication, and GM-BA beats Mahalanobis-BA (RMSE 0.61
vs 0.67).

IHDP ATT results (`experiments/configs/ihdp_att.py`; truth 4 in every replication):

- Errors are heavy-tailed for every method: |error| correlates 0.72 with the
  replication's outcome SD.
- The ATT has to impute the control surface for the treated, and that surface is
  exponential in Hill's surface B.

| | RMSE (100) | RMSE (90 calmer reps*) | Median \|err\| |
|---|---|---|---|
| Meta-SW AIPW | 0.40 | 0.18 | 0.11 |
| Fed-AIPW, NN weights | 0.40 | 0.27 | 0.14 |
| Fed-AIPW, logistic / FedAvg weights | 0.49 | 0.29 | 0.16 |
| Pooled PS-AIPW | 0.53 | 0.20 | 0.10 |
| GM-BA | 0.61 | 0.24 | 0.12 |
| Mahalanobis-BA | 0.67 | 0.29 | 0.13 |

\* Excluding the 10 replications with the largest outcome SD.

Paired |error| differences, GM-BA minus competitor, on the 90 calmer replications:

| Competitor | Difference |
|---|---|
| Fed-AIPW-logistic | −0.050 ± 0.021 |
| Fed-AIPW-NN | −0.030 ± 0.020 |
| Meta-AIPW | +0.027 ± 0.020 |
| Pooled AIPW | +0.021 ± 0.019 |

On the 10 extreme replications, GM-BA is the worst of these (mean |err| 1.25 vs
0.81–1.00). Fed-AIPW's −0.2 bias comes from its single linear outcome model;
Meta-SW's per-site models follow the curvature better.

**Cross-machine.** The PS configs ran on the Mac (`results/ihdp_att_mac`) and on
Narval:

- fed_logistic differs by up to 0.009 in τ̂. The authors' `MW_estimation_pooled`
  lbfgs fit does not converge on IHDP's unscaled covariates (sklearn
  ConvergenceWarning), so its stopping point depends on BLAS.
- fed_nn differs by up to 0.5% (torch); the others by < 1e-4.
- Negligible against the errors above (SD ≥ 0.36).

### N4. With equal outcome models and M > 1, matching ties AIPW on IHDP but does not beat it

`experiments/checks/ihdp_flexible_ba.py` → `results/checks/ihdp_flexible_ba.csv`.

**Setup.**
- Reuses each replication's stored GenMatch weights (no new search; the searches ran
  with M = 1).
- Matching: M ∈ {1, 2, 4, 8}, bias adjustment ∈ {none, linear, quadratic, random
  forest}.
- AIPW with the same outcome models.
- All outcome models are centralized and fitted on X1..X25: linear in-sample,
  quadratic 5-fold cross-fitted, random forest out-of-bag.
- Recomputed M = 1 matching reproduces the stored GM / Maha estimates to 4e-15.

**IHDP results.** RMSE over 100 replications, then over the 90 calmer ones:

| | ATT | ATE |
|---|---|---|
| AIPW, random forest, fed logistic / fed NN ê | **0.354 / 0.358** (0.16 / 0.17) | 0.131 / **0.126** |
| Best matching: Maha, M = 8, quadratic BA (ATT); Maha, M = 4, RF BA (ATE) | 0.385 (0.15) | 0.159 |
| GenMatch weights, best variant | 0.401, M = 8, quadratic | 0.164, M = 8, linear |
| Regression only, quadratic (ATT) / linear (ATE) | 0.404 | 0.175 |
| Previous GM-BA (M = 1, linear BA) | 0.581 | 0.190 |

**Paired |error|, best matching minus Fed-AIPW-RF:**
- ATT: +0.004 ± 0.027; −0.007 ± 0.012 on the calm 90.
- ATE: −0.001 ± 0.010 against fed logistic; +0.010 ± 0.009 against fed NN.
- Best GenMatch-weighted variant against Fed-AIPW-NN-RF on the ATE: +0.029 ± 0.011.

**Conclusion.**
- More neighbours plus a better bias adjustment remove most of matching's gap: GM's
  ATT RMSE drops by about 30%.
- With the same outcome model, the best matching ties federated AIPW and does not
  beat it.
- GenMatch's weight search adds nothing over Mahalanobis once M > 1 and a good
  adjustment are used.
- The outcome model does most of the work: regression alone is close.
- Model choice matters by side:
  - The forest, being piecewise flat, gives poor within-pair corrections for matching
    on the ATT.
  - The quadratic model extrapolates badly from 139 treated to the controls, so
    AIPW-quad fails on the ATE.

### N5. Double-score matching (DSM) reaches Fed-AIPW's accuracy; with the federated PS, site balance fails

`experiments/checks/ihdp_dsm.py` → `results/checks/ihdp_dsm.csv`.

**Setup.**
- Mahalanobis matching on V = (logit ê, m̂_0) for the ATT, and (logit ê, m̂_0, m̂_1) for
  the ATE.
- m̂_w are the cross-fitted outcome models of N4 (same seeds), so no unit's Y enters its
  own score.
- ê is the pooled logistic (X1..X25), federated logistic or federated NN score.
- The X + PS sets reproduce N4's estimates exactly.

**Prespecified variant: the score's outcome model also used for bias adjustment,
M = 4.**

| | ATT RMSE | Paired \|err\| vs Fed-AIPW-RF (log) | max \|SMD\| on X1..X25 | ATE RMSE | Paired vs Fed-AIPW-RF (log) |
|---|---|---|---|---|---|
| DSM, pooled PS, quadratic score | 0.283 | −0.036 ± 0.022 | 0.11 | 0.158 | +0.017 ± 0.009 |
| DSM, federated logistic PS, quadratic score | 0.321 | −0.014 ± 0.025 | 0.28 | 0.152 | +0.004 ± 0.009 |
| DSM, federated logistic PS, RF score | 0.417 | +0.037 ± 0.023 | 0.28 | 0.139 | −0.000 ± 0.006 |
| Best X + PS matching (N4) | 0.385 | — | 0.23 | 0.159 | — |
| Fed-AIPW-RF (logistic) | 0.354 | — | — | 0.131 | — |

The best cell of the whole grid (ATT 0.249) is selection-optimistic.

**Conclusion.**
- DSM is the first matching method to reach parity with Fed-AIPW using the same
  nuisance models. It is slightly ahead on the ATT (not significant) and tied on the
  ATE.
- Balance is acceptable only with the pooled PS.
- The federated ê(x) is a function of X1..X18 only (site enters through ω), so matching
  on it leaves the site dummies unbalanced (|SMD| 0.20–0.28 on X20, X23, X25 in
  replications 0–1). A federated DSM has to handle site balance explicitly.
- The best score model differs by target: quadratic for the ATT, RF for the ATE.

### N6. LaLonde: no method is consistently closest to the experimental benchmark

`experiments/checks/lalonde_ps.py` → `results/checks/lalonde_ps.csv`.

**Setup.**
- Dehejia–Wahba NSW treated with PSID-1 or CPS-1 controls, genmatch-lalonde's 8
  covariates and additive logistic PS.
- ATT on re78; benchmark $1,794 (SE $671).
- GenMatch estimates are genmatch-lalonde's: CPS-1 $1,698, PSID-1 $400; D&S report
  $1,734 / $1,045.

| | PSID-1 | CPS-1 |
|---|---|---|
| PS IPW-HT / Hajek | 1,778 / 1,759 | 1,197 / 1,184 |
| PS AIPW, linear / RF outcome | 2,053 / 1,738 | 1,275 / 1,618 |
| GenMatch (genmatch-lalonde) | 400 | 1,698 |
| Mahalanobis X + PS, M = 4, linear BA | 1,502 | 1,924 |
| DSM, M = 4, none / RF BA | 1,682 / 1,968 | 1,280 / 1,317 |

**Conclusion.**
- GenMatch is the closest on CPS-1 but among the furthest on PSID-1, where every PS
  weighting estimator is within $60 of the benchmark.
- Plain Mahalanobis with M = 4 does about as well as GenMatch on CPS-1.
- Almost all differences are within one benchmark SE, so LaLonde cannot rank these
  methods. It gives no evidence of a systematic GenMatch advantage.
- Caveat: genmatch-lalonde's PSID-1 search reached fitness 0.003 vs D&S's 0.029; a
  longer search might move its estimate.

### N7. FedDSM with exactly federated scores: on the ATT, better than the paper's Fed-AIPW, with good balance

`experiments/checks/ihdp_feddsm.py` → `results/checks/ihdp_feddsm.csv`.

**Components.** Every model is computed only from what sites would share:

| Component | Method | Check |
|---|---|---|
| Prognostic score m̂_w | quadratic least squares (X1..X25, squares/products of X1..X6) from summed per-site, per-fold B'B and B'Y; cross-fitted, site-wise folds | = centralized fit with the same folds (max diff 3e-12 sd(Y)) |
| PS "sitelogit" | logistic on X1..X25 (site dummies) + intercept, distributed Newton (summed gradients and Hessians) | the exact MLE; pooled_ps / the authors' compute_gamma stops lbfgs at 100 iterations, so it differs by up to 0.05 in logit |
| PS "fedavg" | Khellaf et al.'s federated PS: X1..X18, FedAvg membership | — |

Matching across sites (M = 4, quadratic BA, prespecified).

| | ATT RMSE | Paired \|err\| vs paper's Fed-AIPW (linear, FedAvg) | vs Fed-AIPW, same nuisances | max \|SMD\| (X1-18 / site) | ATE RMSE | ATE vs paper's Fed-AIPW |
|---|---|---|---|---|---|---|
| FedDSM, sitelogit PS | 0.293 | −0.129 ± 0.036 | −0.039 ± 0.024 | 0.11 (0.10 / 0.08) | 0.156 | −0.001 ± 0.011 |
| FedDSM, Khellaf fed PS | 0.287 | −0.118 ± 0.035 | — | 0.28 (0.19 / 0.28) | 0.157 | −0.006 ± 0.011 |
| FedDSM, sitelogit, within-site matching | 0.455 | −0.070 ± 0.042 | +0.020 ± 0.028 | 0.12 (0.12 / 0) | 0.233 | +0.038 ± 0.014 |
| Paper's Fed-AIPW / Meta-SW AIPW / Fed-AIPW-RF (central outcome) | 0.488 / 0.396 / 0.354 | | | | 0.157 / 1.61 / 0.131 | |

**Conclusion.**
- **ATT.** FedDSM with the site-aware PS meets all three gates: accuracy, no worse than
  Fed-AIPW, and balance. It beats the paper's fully federated Fed-AIPW by 3.6 paired SE
  and is level with or slightly ahead of every other estimator, at GenMatch-level
  balance (0.11).
- **Within-site matching** gives exact site balance but costs accuracy: bias +0.17 from
  the smaller control pools. The site-aware PS balances sites across sites anyway.
- **ATE.** Ties the paper's Fed-AIPW; balance stays poor (0.27, one-sided overlap).
- **Robustness.** With the same quadratic outcome model, AIPW is far worse on the ATE
  (0.34). Matching uses the model only for within-pair differences, so it is robust to
  that model's extrapolation.

**Caveats.**
- The sitelogit PS was added after seeing N5's balance failure.
- Sensitivity to M: ATT RMSE 0.330 / 0.293 / 0.338 for M = 1 / 4 / 8.
- One semi-synthetic dataset.
- No inference yet: the matching SE must account for the estimated scores.
- Cross-site matching on the 2-D scores is the step that needs a privacy design.

### N8. FedDSM on the authors' DGPs: oracle-level accuracy; the gain over the paper comes from the outcome model

`experiments/configs/feddsm_authors.py` (ATE) and `feddsm_authors_att.py` (ATT) →
`results/feddsm_authors{,_att}`.

**Setup.**
- Same datasets as `results/ps_mc_v2`: the rerun FedAvg estimator matches to 2e-15.
- 100 replications per scenario.
- FedDSM settings fixed before the run.
- PS: covariates only (primary; the paper's DGPs have no site confounding).

**Paired |err|, FedDSM minus competitor (± SE):**

| | A_no | A_poor | A_good | B_no | B_poor | B_good |
|---|---|---|---|---|---|---|
| ATE vs paper's Fed-AIPW (FedAvg) | −0.70 ± 0.03 | −0.64 ± 0.03 | −0.10 ± 0.02 | −0.05 ± 0.01 | −0.05 ± 0.01 | −0.010 ± 0.004 |
| ATE vs Fed-AIPW, NN membership | −0.09 ± 0.01 | −0.07 ± 0.01 | −0.02 ± 0.01 | −0.06 ± 0.01 | −0.06 ± 0.01 | −0.013 ± 0.004 |
| ATE vs Oracle AIPW | +0.003 | +0.001 | +0.002 | +0.002 | +0.006 | +0.005 |
| ATT vs paper's Fed-AIPW (FedAvg) | −0.25 ± 0.03 | −0.05 ± 0.02 | −0.01 ± 0.01 | −0.00 | −0.008 ± 0.003 | 0.000 |
| ATT vs Fed-AIPW, NN membership | −0.03 ± 0.01 | −0.02 ± 0.01 | +0.01 ± 0.01 | +0.00 | −0.007 ± 0.003 | 0.000 |

**RMSE:**
- ATE: FedDSM 0.12 / 0.15 / 0.14 / 0.08 / 0.09 / 0.09 against the Oracle's 0.11 /
  0.15 / 0.14 / 0.08 / 0.08 / 0.08.
- ATT: 0.28 / 0.29 / 0.26 / 0.12 / 0.10 / 0.11.

**Balance (max |SMD|):**
- ATT: 0.04–0.11 in every scenario.
- ATE: 0.04–0.09, except A_no and A_poor (0.18).

**Conclusion.**
- **Gates:** FedDSM is never worse than the paper's Fed-AIPW in any of the 12
  target-scenario cells, and is usually much better. It is within 0.006 of the Oracle
  on the ATE. Balance ≤ 0.12 holds in 10 of 12 cells.
- **The source of the gain is the outcome model.** FedAIPW-quad, with the same
  federated nuisances, is identical to FedDSM everywhere (±0.003). The quadratic
  prognostic model is correctly specified for these DGPs, so this is a favourable
  case: it shows FedDSM loses nothing, not that matching beats weighting.
- **The PS choice hardly matters** (covariates only, site-aware, or the paper's).
- **What matters next** is data where the quadratic model is misspecified (ACIC 2016),
  where IHDP suggested FedDSM is more robust than AIPW with the same model.

### N9. FedDSM on ACIC 2016: clear win on the ATT; on the ATE, wins but with outcome-model blow-ups

`experiments/configs/feddsm_acic{,_att}.py` → `results/feddsm_acic{,_att}`.

**Setup.**
- All 77 settings × the competition's replications 1–20; 4 sites assigned from X; 79
  covariates.
- FedDSM settings fixed beforehand (M = 4, covariate-only PS, quadratic prognostic
  model with the products-only-if-basis ≤ n_arm/2 rule, same-model bias adjustment).
- Truth: noiseless SATT/ATE per replication.
- 3,080 datasets, 0 errors.

**RMSE, mean over the 77 settings (paired |err|, FedDSM minus competitor ± SE over settings):**

| | ATT | vs FedDSM | ATE | vs FedDSM |
|---|---|---|---|---|
| FedDSM | 0.314 | — | 0.365 (median setting 0.292) | — |
| FedDSM, no bias adjustment | 0.328 | −0.014 ± 0.001 | 0.319 | −0.007 ± 0.010 |
| Fed-AIPW, paper (FedAvg) | 0.684 | −0.287 ± 0.021 | 0.799 | −0.295 ± 0.035 |
| Fed-AIPW, NN membership | 0.703 | −0.298 ± 0.024 | 0.843 | −0.309 ± 0.037 |
| Meta-SW AIPW | 0.673 | −0.288 ± 0.022 | 0.967 | −0.338 ± 0.052 |
| Pooled PS AIPW | 0.721 | −0.307 ± 0.024 | 0.794 | −0.303 ± 0.030 |
| Fed-AIPW with FedDSM's models | 0.698 (median 0.375) | −0.127 ± 0.033 | 1.857 (median 0.400) | −0.398 ± 0.156 |

**Gates.**
- ATT: lowest RMSE among the non-FedDSM comparators in 77/77 settings; RMSE ≤ Fed-AIPW
  with FedDSM's models in 58/77; max |SMD| ≤ 0.12 in 77/77 (0.04–0.08).
- ATE: RMSE ≤ the paper's Fed-AIPW in 74/77 and best comparator in 69/77; balance ≤ 0.12
  in 55/77.

**Knobs.** On the ATT the gain over the paper's Fed-AIPW holds at every level of every
knob (overlap, % treated, treatment and response model, alignment, heterogeneity).

**Weaknesses.**
- **Bias-adjustment blow-ups on the ATE:** 8/1,540 datasets with |err| > 2 (largest 14.4
  in setting 69; 1/1,540 without adjustment). The unstable step is the prognostic model:
  Fed-AIPW with the same model also blows up there (3.30). The n_arm/2 rule allows up
  to 1,355 terms on ≈ 3,000–4,000 controls (and fits the treated arm with many terms);
  a smaller or regularized basis is the obvious candidate, to be reported as a post-hoc
  change.
- **No flexible-outcome comparator here.** All PS comparators use linear outcome
  models (plus Fed-AIPW-quad). On IHDP, AIPW with a random forest was the best ATE
  method. A centralized AIPW-RF comparator on ACIC is still needed before claiming
  FedDSM beats flexible AIPW.
- **Bias is still non-zero:** +0.11 on the ATT.
- **20 replications per setting** (the competition has 100).

### N10. ACIC 2016: FedDSM does not beat flexible centralized AIPW (2026-11-09)

Centralized references with random-forest nuisances (`src/estimators/flex_outcome.py`;
300 trees, no tuning), same 77 settings × 20 replications as N9, paired on (setting, rep).
Script: `experiments/checks/acic_flex_compare.py` → `results/checks/acic_flex_*.csv`.
Mean per-setting RMSE (median setting in brackets):

| Method | ATE | ATT | Federable? |
|---|---|---|---|
| AIPW, RF outcome + RF PS | **0.249** (0.211) | **0.169** (0.160) | no |
| Regression only, RF | 0.307 (0.274) | 0.248 (0.239) | no |
| **FedDSM** | 0.365 (0.292) | 0.314 (0.305) | yes |
| FedDSM, no bias adj. | 0.319 (0.311) | 0.328 (0.319) | yes |
| Regression only, FedDSM's quadratic model | 0.416 (0.346) | 0.316 (0.283) | yes |
| Fed-AIPW (paper, FedAvg) | 0.799 (0.609) | 0.684 (0.671) | yes |

- **FedDSM minus AIPW RF+RF (paired, SE over settings):** ATE RMSE +0.116 ± 0.042
  (FedDSM better in 30/77 settings), ATT +0.144 ± 0.016 (8/77). The N9 claim "best
  comparator" therefore holds only against the linear/quadratic comparators.
- **Matching adds little beyond the outcome model.** Against regression with the same
  quadratic model: ATT −0.002 ± 0.005 (tie); ATE −0.051 ± 0.007 (MAE −0.042 ± 0.004).
- **Where FedDSM holds up:** linear response surfaces (6 of the 77 settings): better than
  RF+RF in 6/6 on the ATE (RMSE 0.261 vs 0.417) and 3/6 on the ATT (0.248 vs 0.245); no
  treatment-effect heterogeneity (2 settings), ATT 0.133 vs 0.195. It loses on step and
  exponential responses, consistent with the quadratic model being the limit.
- **AIPW-RF with the logistic PS is not a fair reference.** That PS is unclipped: largest
  weights 3×10⁶ in setting 19 (rep 2, error 10,694), and 3 datasets are 97% of its
  total absolute error (ATE RMSE 31.6, median setting 0.239). Clipped RF PS (OOB,
  [0.01, 0.99]) removes this; the normalized version has ATE RMSE 0.399.
- **Not like for like:** the RF references are centralized; FedDSM shares only sums.
  Forests are not available from sufficient statistics.

**Not tested:** clipped-logistic AIPW-RF. (The RF prognostic score: N11.)

### N11. ACIC 2016: with a forest prognostic score, double-score matching beats AIPW RF + RF (2026-11-09)

**Question.** Is FedDSM's gap to AIPW RF + RF (N10) due to the outcome model or to
matching on two scores? `flex_outcome.DSM_ESTIMANDS`: FedDSM's matching step (M = 4,
Mahalanobis on the scores, same bias-adjustment form) with the forests as m̂; centralized.
Configs `feddsm_acic_dsmrf{,_att}`, same 77 × 20 datasets and same forests as N10
(AIPW-RF-rfps reproduces exactly). Script: `experiments/checks/acic_dsmrf_compare.py`.

**Reading rule, fixed before the run:** share of FedDSM's paired RMSE gap to AIPW RF + RF
(ATE 0.116, ATT 0.144) closed by DSM-RF-rfps. ≥ 75%: the outcome model was the limit;
< 25%: matching itself costs accuracy. **Result: more than closed (ATE 141%, ATT 130%).**

Mean per-setting RMSE (median setting):

| Method | ATE | ATT |
|---|---|---|
| **DSM, RF score, logistic PS** | **0.189** (0.151) | 0.136 (0.129) |
| **DSM, RF score, RF PS** | 0.201 (0.162) | **0.126** (0.117) |
| AIPW RF + RF | 0.249 (0.211) | 0.169 (0.160) |
| Regression only, RF | 0.307 (0.274) | 0.248 (0.239) |
| FedDSM (quadratic score) | 0.365 (0.292) | 0.314 (0.305) |
| Regression only, quadratic | 0.416 (0.346) | 0.316 (0.283) |

- **Against AIPW RF + RF (paired, SE over settings):** DSM-RF ATE −0.060 ± 0.005 (72/77),
  ATT −0.034 ± 0.004 (64/77); DSM-RF-rfps ATE −0.048 ± 0.004 (74/77), ATT −0.043 ± 0.003
  (73/77).
- **Matching now adds accuracy:** DSM-RF vs regression with the same forests: ATE
  −0.118 ± 0.007, ATT −0.112 ± 0.007 (76/77 each). With the quadratic model it ties on the
  ATT and gains 0.051 on the ATE (N10). So matching's value depends on the score.
- **The logistic PS is enough:** DSM-RF vs DSM-RF-rfps: ATE −0.012 ± 0.004, ATT +0.010 ±
  0.003. The PS FedDSM can already federate exactly costs little; the outcome model is
  the piece to improve.
- **Blow-ups:** none with |err| > 2 for DSM-RF on the ATE (FedDSM: 8/1,540). Balance
  ≤ 0.12: DSM-RF 54/77 (ATE), 77/77 (ATT).
- **Bias adjustment adds little:** DSM-RF vs noBA: 0.189 vs 0.206 (ATE), 0.136 vs 0.142 (ATT).
- **Not uniform:** with linear response surfaces (6 settings) the quadratic score is
  better on the ATE (FedDSM 0.261 vs 0.281) and worse on the ATT (0.248 vs 0.156). On
  IHDP's ATT the forest score was worse than the quadratic one (0.417 vs 0.321,
  `experiments/checks/ihdp_dsm.py`).

**Score accuracy** (`experiments/checks/acic_score_quality.py`, replication 0 per setting):
R² of m̂₀ against the true mu.0 on the treated: quadratic mean 0.55 (min −0.85), forest
0.85. Held-out R² on controls tracks that true accuracy (Spearman 0.92 for the quadratic
score). The held-out gap to the forest predicts FedDSM's loss only moderately (ρ 0.46).

**Limits.** Centralized; the forests are not available from one-round sums. One untuned
forest; AIPW RF + RF is the only flexible reference (not the best ACIC competitors). No
SE for matching. 20 replications. ACIC's response surfaces are mostly step/exponential.

### N12. FedDSM with a tuned sums-only prognostic score (post-hoc; rule fixed before the run, 2026-11-09)

**Change.** `feddsm.estimate_multi(score="tuned")`: per arm, ridge over basis (main /
+ squares / + products) × λ, chosen by held-out squared error from per-site, per-fold
sums (B′B, B′Y, plus Y′Y per cell: new shared number; see `docs/feddsm_protocol.md`).
One round, like the original. Post-hoc: motivated by N10/N11, to be labelled so.
Primary PS per dataset, same folds as the quadratic FedDSM rows (paired).

**Rule fixed before the run.**
- *Primary, ACIC:* share of the RMSE gap between quadratic FedDSM and centralized
  forest-score matching (DSM-RF; ATE 0.365 → 0.189, ATT 0.314 → 0.136) closed by tuned
  FedDSM. ≥ 50% on both estimands: sums-only is enough, steps 2–3 are not needed. Under 25%
  on either: sums-only fixed bases are not enough. Otherwise partial.
- *No harm:* RMSE on any authors' DGP cell or on IHDP (ATE, ATT) must not exceed quadratic
  FedDSM's by more than 0.01; a larger increase is reported as harm.
- *Blow-ups:* the number of ACIC ATE datasets with |err| > 2 (quadratic FedDSM: 8/1,540).

**Result (script: `experiments/checks/feddsm_tuned_compare.py`).** Against the rule:
*sums-only fixed bases are not enough*, and the no-harm check fails on one cell.

| ACIC, mean per-setting RMSE | ATE | ATT |
|---|---|---|
| Quadratic FedDSM | 0.365 | 0.314 |
| **Tuned FedDSM** | **0.340** | **0.286** |
| Tuned FedDSM, no bias adj. | 0.305 | 0.297 |
| Forest-score matching (centralized) | 0.189 | 0.136 |
| Share of gap closed | **14%** | **16%** |

- **Primary: under 25% on both estimands.** Paired change vs quadratic: ATE −0.025 ± 0.012
  (better in 54/77), ATT −0.028 ± 0.005 (50/77). Still far from the forest score: +0.151 ±
  0.034 (ATE), +0.150 ± 0.015 (ATT).
- **Which model it picks:** "squares" in 96% of ACIC datasets, products in 2%, small penalty
  (median λ/n 3×10⁻⁴). So the 1,355-term model was rarely useful, but removing it gains
  little: the limit is the polynomial class on step/exponential surfaces.
- **No-harm check: fails on IHDP ATT** (RMSE 0.312 → 0.333, +0.021 > 0.01; paired |err|
  +0.005 ± 0.005). IHDP ATE improves (0.156 → 0.143). All 12 authors' DGP cells are within
  ±0.003.
- **Blow-ups not fixed:** ACIC ATE datasets with |err| > 2: 7/1,540 (was 8), largest 12.0
  (was 14.4), same datasets mostly. All 7 are one-term-overlap settings. Without bias
  adjustment none exceeds 2 (0/1,540), and their errors shrink (setting 69 rep 5: 0.89),
  so the adjustment amplifies them; a polynomial extrapolating to poorly overlapped patients
  is the likely cause (not tested). The forest score, which cannot extrapolate, has none.

**Decision under the rule:** do not replace the default with score="tuned"; a richer
sums-based basis (step 2) or an interactive model (step 3) is needed.

### N13. FedDSM with a binned sums-only score (post-hoc; rule fixed before the run, 2026-11-09)

**Change.** `score="binned"`: the N12 search (held-out squared error over basis × ridge
penalty) with one more basis, main effects + threshold indicators at each continuous
covariate's deciles (additive step functions, no interactions). One round of sums. New
estimand `FedDSM-clip`: each m̂_w clipped to the arm's observed outcome range before
matching and bias adjustment, to test the extrapolation explanation of the blow-ups.
Post-hoc. Primary PS per dataset, same folds as quadratic FedDSM (paired). New shared
items (`docs/feddsm_protocol.md`): covariate deciles; for clipping, each arm's min and max Y.

**Rule fixed before the run** (same thresholds as N12).
- *Primary, ACIC:* share of the RMSE gap between quadratic FedDSM and DSM-RF (ATE
  0.365 → 0.189, ATT 0.314 → 0.136) closed by binned FedDSM. ≥ 50% on both: one round of
  sums is enough, no interactive model needed. Under 25% on either: sums-only bases are
  exhausted, go to federated boosting. Otherwise partial.
- *No harm:* RMSE on any authors' DGP cell or IHDP (ATE, ATT) at most 0.01 above quadratic FedDSM.
- *Extrapolation:* supported if FedDSM-clip has at most 1 ACIC ATE dataset with |err| > 2
  (quadratic FedDSM: 8/1,540; tuned: 7/1,540).

**Results** (`experiments/checks/feddsm_binned_compare.py` → `results/checks/feddsm_binned_*.csv`;
77 × 20 ACIC datasets, 600 authors' per estimand, 100 IHDP, 0 errors). **Under the rule:
partial on the primary, no-harm fails on one cell, extrapolation explanation not supported.**

| ACIC, mean per-setting RMSE | ATE | ATT |
|---|---|---|
| Quadratic FedDSM | 0.365 | 0.314 |
| Tuned FedDSM (N12) | 0.340 | 0.286 |
| **Binned FedDSM** | **0.289** | **0.211** |
| Binned, clipped (`FedDSM-clip`) | 0.268 | 0.212 |
| Binned, no bias adj. | 0.254 | 0.221 |
| Forest-score matching (centralized) | 0.189 | 0.136 |
| Share of gap closed (binned FedDSM) | **43%** | **58%** |

- **Primary: partial.** 43% (ATE) and 58% (ATT): not ≥ 50% on both, not < 25% on either.
  Paired change vs quadratic: ATE −0.076 ± 0.017 (better in 64/77), ATT −0.103 ± 0.011
  (71/77). Still behind the forest score: +0.100 ± 0.033 (ATE), +0.075 ± 0.009 (ATT);
  better than it in 14/77 and 13/77 settings. Also behind centralized AIPW RF + RF (0.249,
  0.169; N10).
- **Which model it picks:** bins in 63% of ACIC datasets, squares 35%, on both arms. On the
  authors' DGPs squares always; on IHDP's control arm bins only 2%.
- **No-harm check: fails on IHDP ATT** (0.312 → 0.333, +0.021 > 0.01; paired |err|
  +0.004 ± 0.005), the same RMSE as N12's tuned score, and bins are chosen in only 2% of
  those datasets, so the search, not the bins, is the cause. IHDP ATE improves (0.156 →
  0.132). All 12 authors' DGP cells are within ±0.003.
- **Extrapolation: not supported as stated.** `FedDSM-clip` has 6/1,540 ACIC ATE datasets
  with |err| > 2 (binned FedDSM 7, rule ≤ 1), largest 7.2 (12.0 unclipped), all one-term
  overlap. Without bias adjustment there are none (largest 1.97). So the adjustment is
  still the source, but out-of-range predictions do not explain it fully. Cause not
  established.
- Secondary (not what the rule scored): clipping (ATE 55% of the gap) and dropping the
  adjustment (50%) do better than the primary on the ATE, because of these few datasets.

**Decision under the rule:** do not replace the default with score="binned". One round of
sums gets about halfway to the forest score; it is neither enough nor exhausted. Whether to
try an interactive model (step 3) is open. Costs of adopting bins: decile sharing, not audited.

### N14. IST semi-synthetic benchmark, federated and centralized methods (2026-11-13)

Design fixed before the run: docs/ist_design.md (real patients, 9 countries, real
6-month death as Y(0); simulated treatment and effect; n = 3,000 per rep). 100 reps per
scenario; runs `results/ist`, `results/ist_att`, `results/ist_single_arm`. **Accuracy
only** (no SE for FedDSM, no bootstrap). GenMatch: N16 (Narval, 30 reps). RMSE in percentage
points; "z" = paired difference in squared error vs FedDSM / its SE (> 2: FedDSM better).
FedDSM's PS follows the scenario: covariate-only (`x`), except site-aware in `obs_site`.

| RMSE (pp) | obs_good ATE | obs_poor ATE | obs_site ATE | obs_good ATT | obs_poor ATT | obs_site ATT | single_arm ATT |
|---|---|---|---|---|---|---|---|
| **FedDSM** | 1.60 | **1.95** | **1.76** | 1.42 | **1.76** | 1.61 | 2.61 |
| Fed-AIPW, FedAvg MW (paper) | 1.48 | 2.64 (z 3.0) | 2.31 (z 3.4) | 1.53 | 2.56 (z 4.1) | 1.60 | n/a |
| Fed-AIPW, NN MW (paper) | 1.48 | 2.81 (z 3.1) | 2.16 (z 2.8) | 1.54 | 2.49 (z 3.8) | **1.50** (z −0.8) | n/a |
| Meta-SW AIPW | 1.53 | 2.94 | 4.37 | 1.64 | 2.77 | 8.55 | n/a |
| Pooled PS AIPW (centralized) | 1.44 (z −2.3) | 2.56 | 2.32 | 1.52 | 2.62 | 2.24 | 2.97 |
| Pooled PS IPW-Hajek (centralized) | 1.59 | 2.99 | 2.55 | 1.59 | 2.71 | 2.11 | **2.28** (z −2.4) |
| DSM-RF (centralized, forest score) | 1.47 (z −2.4) | 1.94 | 1.76 | 1.51 | 1.77 | 1.66 | 2.62 |
| AIPW RF + RF (centralized) | 1.50 | 2.30 (z 3.0) | 2.52 | 1.48 | 2.13 (z 3.3) | 2.42 | 2.38 |
| FedDSM, covariate-only PS, in obs_site | | | 2.67 (z 5.9) | | | 2.61 (z 5.8) | |

- **Poor overlap: FedDSM is best, with z ≥ 2.5 against every other method's AIPW or IPW,**
  and equal to centralized double-score matching with forest scores (DSM-RF). Its bias is
  small (−0.6 / −0.4 pp); the PS-weighting methods are biased by 1.3–2.2 pp.
- **Site confounding (obs_site): the site-aware PS is needed.** With it, FedDSM is best on
  the ATE (1.76) and ties the paper's Fed-AIPW on the ATT (1.50–1.61, z −0.8 to 0.1). The
  covariate-only PS is biased (−2.1 pp), as expected. The paper's federated methods
  condition on the site through the membership weights.
- **Good overlap: all methods are near the noise floor (1.4–1.7 pp).** FedDSM on the ATE
  is slightly worse than AIPW-type estimators (1.60 vs 1.41–1.48, z −2 to −3), because
  matching with M = 4 uses the controls less efficiently than weighting when overlap is
  good.
- **Single arm (Bret's setting): FedDSM is not the best.** Pooled IPW-Hajek 2.28 vs
  FedDSM 2.61 (z −2.4). With 8% treated (~240) and abundant controls, 4 matches per treated
  use few of the controls; IPW uses all of them. Whether a larger M (or weighting on
  FedDSM's scores) closes this is open; any change would be post-hoc. The paper's
  estimators and Meta-SW cannot run (no site has both arms).
- **Machine dependence of the PS-weighting comparators (2026-11-15).** The same IST
  datasets rerun on Narval give identical FedDSM estimates (|diff| < 1e-10) but pooled /
  Meta-SW / Fed-IPW estimates that differ by up to 1.5 pp per dataset: the authors'
  sklearn logistic fit (`compute_gamma`) does not converge on IST's unscaled covariates
  (lbfgs warnings), and where it stops is machine-dependent. GenMatch matches on the
  pooled PS logit too, so its rebuilt match (genmatch.rematch) is exact only on the
  machine of the run. Their RMSEs above are Mac numbers; their noise is not resolved.

### N15. Fed-GenMatch (Bret Nestor's draft) normaliser ablation, IST single-arm (2026-11-16)

Design fixed before the run: `docs/fedgm_ablation.md`. Bret's design run centrally
(`src/estimators/fedgm.py`; the per-site protocol gives identical matches, tested), 1:1
optimal matching without replacement, GA over log10 w, ATT. 100 datasets each of
`single_arm` (~235 treated) and `single_arm_nt50` (50 treated). Accuracy only.
Results: `results/fedgm_ablation/paired.csv` (`experiments/checks/fedgm_ablation_summary.py`).

| Arm (FedGM) | RMSE nt≈235 | z vs FedDSM | RMSE nt=50 | z vs FedDSM |
|---|---|---|---|---|
| FedDSM (reference) | 2.61 | | 5.53 | |
| pooled IPW-Hajek | 2.28 | −2.4 | 5.20 | −1.4 |
| diag | 3.05 | +1.8 | 6.41 | +2.2 |
| treated_raw (draft) | 3.01 | +2.1 | 6.72 | +3.3 |
| treated_shrunk | 3.00 | +2.2 | 6.90 | +2.7 |
| pooled_within | 2.99 | +1.7 | 6.85 | +2.6 |
| FedMaha (W = I), 4 arms | 3.47–4.00 | +3.4 to +5.2 | 6.47–7.18 | +2.3 to +3.3 |

- **The normaliser does not matter for accuracy:** arms within 0.05 pp (nt≈235) and
  0.5 pp (nt=50) of diag, |z| ≤ 1.0. Raw S_t rank: median 29/31 (min 27) and 26 (min 22);
  Ledoit–Wolf shrinkage median 0.34 and 0.61.
- **The GA helps at nt≈235, not at nt=50:** max |SMD| (Bret's eq. 11) 0.4–0.5 → 0.09;
  RMSE −0.5 to −1.0 pp vs W = I (z −1.8 to −3.4); nt=50 |z| ≤ 0.9.
- **Fed-GenMatch ≈ R GenMatch** (reps 0–29): 3.23–3.29 vs 3.17 pp (|z| ≤ 1.5;
  treated_shrunk's 2.46 on these reps is chance: 3.00 over 100). ~1 min per dataset on the
  Mac (7 workers) vs ~46 min for R on Narval.
- **FedDSM beats every Fed-GenMatch arm** at nt=50 (z 2.2–3.3) and two of four at nt≈235
  (z 2.1, 2.2; the others 1.7, 1.8).
- **Federated cost:** median 5,000 (nt≈235) / 2,900 (nt=50) objective evaluations per
  dataset, each a round of per-site distance pieces; ≥ 10% hit the 100-generation cap.
- Run note: the first run used the wrong conda env (`pds`, no rpy2/statsmodels), so the
  FedDSM and pooled-PS rows failed; they were rerun in `fedgm` with `--configs` (seeds
  keyed by config name, identical to a full run; single_arm rows equal
  `results/ist_single_arm` exactly) and merged. The FedGM rows were kept: reps 0–2 of
  nt=50 rerun in `fedgm` are bit-identical.

### N16. Centralized R GenMatch vs FedDSM on IST and ACIC ATT (2026-11-16)

Narval runs: `results/ist_cc` (ATE), `ist_att_cc` (ATT), `ist_single_arm_cc` (ATT), 30 reps
per scenario, every method from the same run; `results/gm_acic_att`: rep 0 of each of the
77 ACIC settings, paired with `feddsm_acic_att` / `feddsm_acic_flex_att` (same data seeds
and truths). GenMatch = `gm_xps` (X + pooled PS logit; D&S settings on IST, reduced budget
on ACIC). Table: `results/checks/genmatch_compare.csv`
(`experiments/checks/genmatch_compare.py`). Accuracy only. All 30 reps everywhere (obs_site
ATE rep 0 added 2026-11-17). z = paired squared-error difference vs FedDSM / SE (> 2: FedDSM
better). Pooled-PS numbers here are Narval's (machine-dependent, N14).

"Best other" = lowest RMSE outside FedDSM's config, GenMatch's config and DSM-RF.

| RMSE (IST pp; ACIC outcome units) | FedDSM | GM | GM-BA | Maha | DSM-RF | best other |
|---|---|---|---|---|---|---|
| IST obs_good ATE | 1.45 | 1.45 (z 0.0) | 1.34 (−0.7) | 1.80 | 1.35 (−1.1) | Meta-SW AIPW 1.18 (−2.2) |
| IST obs_poor ATE | 2.01 | 2.88 (3.7) | 2.20 (0.8) | 4.23 | 1.66 (−1.9) | AIPW RF 2.18 (0.8) |
| IST obs_site ATE | 1.56 | 2.55 (2.4) | 1.82 (0.9) | 3.61 | 1.68 (0.7) | pooled AIPW 1.83 (1.2) |
| IST obs_good ATT | 1.30 | 1.81 (1.8) | 1.92 (2.0) | 1.38 | 1.39 (0.7) | Fed-IPW, FedAvg MW 1.33 (0.2) |
| IST obs_poor ATT | 1.69 | 1.89 (0.8) | 2.34 (2.0) | 2.93 | 1.74 (0.3) | AIPW RF 2.01 (1.4) |
| IST obs_site ATT | 1.60 | 1.91 (1.1) | 2.39 (2.4) | 2.64 | 1.84 (1.1) | Fed-AIPW, NN MW 1.57 (−0.2) |
| IST single_arm ATT | 2.33 | 3.17 (1.6) | 3.13 (1.5) | 2.50 | 2.27 (−0.2) | pooled IPW 2.05 (−1.0) |
| ACIC ATT (77 datasets) | 0.332 | 0.698 (5.3) | 0.528 (3.8) | 0.762 | 0.115 (−3.5) | AIPW RF, RF PS 0.151 (−3.2) |

- **GenMatch is never more accurate than FedDSM** (no z < −1 in any cell). FedDSM is
  better (z > 2) for GM in obs_poor/obs_site ATE and ACIC, for GM-BA in obs_poor/
  obs_site ATT (z 2.0, 2.4; obs_good ATT 1.98) and ACIC: 5 of 8 settings. Bias adjustment helps GenMatch on the ATE and hurts it
  on the IST ATT.
- **GenMatch never reaches its own balance target** (all balance p-values > 0.05) on IST
  obs_* (0/90 ATE, 0/90 ATT; median min p 7e-9 and 5e-6) or ACIC (0/77); single-arm 17/30.
  With n = 3,000 and 300+ balance columns, the p-value criterion is unattainable.
- **Cost:** median GenMatch runtime per dataset (one core) ≈ 14–16 h (IST ATE),
  5–8 h (IST ATT), 46 min (single-arm), 4.3 h (ACIC, reduced budget); FedDSM < 2 s
  (ACIC 8 s).
- R GenMatch ≠ Bret's Fed-GenMatch (with replacement, p-value fitness, pooled-SD scaling);
  on single-arm the two tie (N15).
- **Balance (bal_* columns; median max |SMD|, pooled SD, 31 patient covariates on IST from
  `results/checks/ist_balance_rows.csv`, X on ACIC from the runs' key).** FedDSM / GM / Maha /
  pooled IPW: obs_good ATE 0.068 / 0.058 / 0.143 / 0.103; obs_poor ATE 0.134 / 0.188 / 0.388
  / 0.186; obs_site ATE 0.115 / 0.120 / 0.289 / 0.151; obs_good ATT 0.050 / 0.086 / 0.168 /
  0.080; obs_poor ATT 0.178 / 0.190 / 0.456 / 0.324; obs_site ATT 0.122 / 0.145 / 0.318 /
  0.181; single_arm 0.106 / 0.128 / 0.317 / 0.173; ACIC 0.057 / 0.163 / 0.200 / 0.099.
  Covariate balance tracks accuracy only loosely: GenMatch's best balance (obs_good ATE)
  buys no accuracy, and in obs_site ATT FedDSM with the covariate-only PS balances the
  patient covariates better than the site-aware one (0.091 vs 0.122) but leaves the
  countries unbalanced (0.341 vs 0.081) and is far less accurate (2.76 vs 1.60 pp).
  Balance on all 30 datasets per scenario (rerun on Narval 2026-11-17, after the last
  GenMatch task; the rebuilt GenMatch matches reproduce the stored estimates to 1e-16).

### N17. Membership inference on shared statistics: sensitivity to n and d (E1, 2026-11-16)

Task from the Nov 4 meeting (evaluation, not protection). Design fixed before the run:
`docs/privacy_e1.md`. Code `src/privacy/` (tests `tests/test_privacy_mia.py`), sweep
`experiments/privacy/e1_mia.py`, figures `experiments/privacy/plot_e1.py` →
`results/privacy/e1_mia/` (`cells.csv`, `roc.csv`, `figs/`). Exact releases of group means of
φ(x): means and variances (D = 2d), means and covariance (D = d + d(d+1)/2), FedDSM's fold sums
for the quadratic basis (all moments to order 4: D = C(d+4,4) − 1 distinct numbers). Whitened
inner-product (tracing) attack; attacker knows the population and the target. 288 cells:
Gaussian, log-normal, real IST covariates × 3 releases × d × n ∈ {10, …, 2000}.

- **Prediction.** For Gaussian features the tracing attack gives AUROC = Φ(√(D/2n)) and
  TPR(α) = 1 − Φ(z₁₋α − √(D/n)): n and d enter only through D/n, the released numbers per
  patient. This reproduces the Nov 4 slide-17 pilot (whose code is not in the repo): D = 65,
  n = 35 gives 0.83 / 16.8% at 1% FPR vs the slide's 0.85 / 16.9%.
- **Reading rule (pre-registered): not met.** 25 of 88 Gaussian cells with D ≥ 10 are more
  than 0.03 from the prediction, all below it (the attack does worse): the covariance release
  at small n (up to −0.06) and the fourth-order release (up to −0.13). Means and variances
  stay within 0.027 everywhere. Where D/n ≤ 1 every release follows the prediction.
- **Post-hoc, did not fit:** keeping the member's own term (variance V = Var‖φ̃‖² from the
  reference) over-corrects (`experiments/privacy/e1_refined.py`): V/2D is 6–90 for Gaussian
  covariance and up to ~10,000 for log-normal, the member scores are then skewed, and a
  normal approximation of a rank metric fails. The cause of the shortfall is not established.
- **The answer to "how sensitive to n and d":** leakage is governed by D/n. At d = 10 and
  n = 35 (a small arm), covariance gives AUROC 0.80 and TPR 13% at 1% FPR (Gaussian; IST
  0.78 / 8.5%); at n = 650 0.58 / 2.4%. Doubling d multiplies D by ~2 for means and
  variances but by ~4 for the covariance (D ∝ d²) and ~16 for FedDSM's fold sums (∝ d⁴).
- **Bret's "mean and variance suffice":** at d = 10 means and variances leak about half as
  much as the covariance at the same n (TPR at 1% FPR: 5.7% vs 13.3% at n = 35; 2.9% vs 6.7%
  at n = 100, Gaussian; IST 4.0% vs 8.5%, 2.2% vs 5.4%).
- **Long tails (Bret's point):** for this attack, log-normal data leak less on average
  (AUROC up to 0.18 below the prediction), but the gap closes at low FPR at larger n,
  where outliers are what gets detected. The attack is not optimal for non-Gaussian data, so
  "less leakage" is a statement about this attack only.
- **Real patients (IST):** close to the Gaussian prediction for means and variances; below it
  for the covariance at small n (up to −0.11). Mostly binary covariates give fewer distinct
  numbers (D = 34 for 31 covariates; covariance 447, not 527).
- **Correction during the run:** the first run cut the attack's rank on the raw feature
  covariance, which dropped binary features next to blood pressure² (IST: 7 of 34 kept) and
  log-normal fourth-order moments; fixed (cutoff on the correlation scale, test added) and
  rerun before any result was used.

### N18. Reconstruction from Fed-GenMatch's messages (E2, 2026-11-16)

Design: `docs/privacy_e2.md` (three changes after a one-task pilot, recorded there). Code
`src/privacy/fedgm_attacks.py` (tests `tests/test_privacy_fedgm.py`), run
`experiments/privacy/e2_fedgm.py`, figures `experiments/privacy/plot_e2.py` →
`results/privacy/e2_fedgm/`. IST single-arm, datasets 0–9, n_t ∈ {10, 20, 31, 50, all ≈ 238},
the draft's normaliser S_t and the shrunk one; the coordinator sees exactly the draft's
messages along the actual GA search (1,100–10,100 evaluations, median 2,250). 31
covariates, 2,765 controls at 9 country sites (92–1,161 each).

| Mean over 10 datasets, 100 evaluations | n_t = 10 | 20 | 31 | 50 | all |
|---|---|---|---|---|---|
| Re-identified at their site, S_t | 27% | 80% | 92% | 94% | 98% |
| Re-identified, shrunk | 72% | 83% | 93% | 94% | 98% |
| Covariate values recovered exactly, S_t | 0% | 13% | 64% | 80% | 94% |
| Covariate values recovered exactly, shrunk | 63% | 72% | 84% | 85% | 95% |
| Binary covariates correct (guessing 82%), shrunk | 96% | 98% | 99.5% | 99.7% | 99.9% |
| All controls identified exactly from matched-set sums alone, shrunk | 19% | 31% | 43% | 57% | 92% |

Random re-identification: 0.3%.

- **Cross terms (draft's bullets 1–2): confirmed and quantified.** With the draft's S_t,
  everything the protocol exposes is exposed by the first evaluation (10/10 datasets, every
  n_t): the treated rows span exactly the range of S_t. With the shrunk (full-rank)
  normaliser the exposed part saturates within 5 evaluations but never reaches all 31
  covariates (0/10): covariates equal to 0 for every treated patient never enter
  B = (X̃ᵗW) x̃ᶜ, whatever W is (our pre-run prediction that full rank would be reached was
  wrong for this reason). Re-identification does not need full recovery: 72% of controls at
  n_t = 10, more than 90% from n_t = p = 31 up.
- **Matched-set sums (eq. 9): a leak the draft does not mention.** The coordinator knows
  which controls each evaluation matched, so the sums Σx over the matched sets form a linear
  system; 97–99% of the controls ever matched are identified exactly (all 31 covariates).
  With the whole cohort that is 91–92% of all 2,765 controls.
- **The draft's DP (eq. 14, ρ = the pool's diameter in raw units): no useful setting.** At
  ε = 0.1–1,000 per entry essentially no match survives the noise (≤ 0.6% of treated keep
  their match, first evaluation, W = I), while re-identification reappears at ε ≥ 100
  (5–7%) and reaches 75–98% at ε = 1,000 with 100 evaluations, because the noise averages
  out. Per-patient ε by basic composition (evaluations × n_t × ε) is far beyond any
  meaningful budget. Caveats: exact match agreement is a strict utility measure (a noisy
  match can be a near-equivalent control); ρ in standardized units would change the
  calibration; noise on C and on the moments was not added (favours the DP variant).

### N19. What FedDSM's messages reveal, IST single-arm (E2b, 2026-11-17)

Design fixed before the run: `docs/privacy_e2b.md` (a one-dataset pilot needed no changes).
Code `src/privacy/feddsm_attacks.py` (tests check that the reproduced internals give FedDSM's
own estimate and that the feature maps sum to the released sums), run
`experiments/privacy/e2b_feddsm.py` → `results/privacy/e2b_feddsm/`. Same 10 IST single-arm
datasets and seeds as the IST runs; non-members are IST patients outside each dataset (the
loader's draw reproduced and checked); attacker knows the population and the target record
(with its outcome for B′Y). FedDSM's basis on IST: 31 covariates, squares and products of the
3 continuous ones, intercept (38 columns), so a fold cell releases D_eff ≈ 679 numbers.

| Release (control sites) | Patients per release | AUROC (median) | TPR at 1% FPR (median) |
|---|---|---|---|
| Prognostic sums, per site and fold, ≤ 30 patients (64% of 450 cells) | 17–30 | 0.94 | 30% (max 67%) |
| same, 60–150 patients | 60–150 | 0.85 | 9% |
| same, 150–234 patients | 150–234 | 0.79 | 5% |
| Propensity Newton sums, per site, final iterate | 88–150 | 0.80 | 7% |
| same | 400–1,166 | 0.66 | 2% |

- **Scores sent to the matcher:** with the site's candidate records, the exact (logit ê, m̂₀)
  pair links 100% of controls to their record in all 10 datasets (two real numbers are a
  fingerprint). Without records they reveal little: binary covariates 84.0% correct vs 82.1%
  by guessing; standardized error 0.81 vs 0.87.
- **Against Fed-GenMatch (N18, same data, all treated):** Fed-GenMatch's messages
  reconstruct 94% of covariate values exactly, re-identify 98% of controls, and its
  matched-set sums identify 92% of all controls exactly. FedDSM v0 reconstructs no covariate
  values, but its small per-fold cells allow strong membership inference and its exact scores
  are linkable.
- **What the v1 proposal (`docs/feddsm_protocol.md`) addresses:** secure aggregation plus
  folds defined across sites turn 45 cells of 17–234 patients into 5 cells of about 550,
  D_eff/n ≈ 1.2 (E1: AUROC still about 0.7–0.8 for this attack); secure matching removes the
  linkable scores. Bringing the prognostic release near AUROC 0.55 needs D/n ≈ 0.05
  (E1), i.e. a reduced basis, far larger cells, or noise.
- E1's Gaussian prediction overstates these AUROCs (e.g. 1.00 vs 0.94 in small cells), as E1
  found for non-Gaussian features at large D/n. Newton's earlier iterates are not attacked, so
  the propensity rows are lower bounds.

### N20. Long-tailed covariates: Fed-GenMatch vs propensity weighting and FedDSM (2026-11-17)

Design fixed before the run: `docs/longtail_design.md` (one pre-run change: `gauss_observed`
dropped, identical to `gauss_latent`). DGP `src/dgps/longtail.py`, config
`experiments/configs/longtail.py`, summary `experiments/checks/longtail_summary.py` →
`results/longtail/paired.csv`. Single-arm ATT (truth ≈ 1.24), n = 3,000, 8% treated, p = 10;
covariates Gaussian, t₃ (kurtosis ≈ 59) or log-normal (≈ 133); selection on the latent normal
scale (logistic PS in X misspecified) or on the observed X (correct); outcome nonlinear in
the latent scale. 100 datasets per scenario. z > 2: Fed-GenMatch more accurate.

| RMSE (median abs. error) | FedGM (Bret) | pooled IPW | pooled AIPW | FedDSM | FedDSM no BA | DSM-RF (central) |
|---|---|---|---|---|---|---|
| gauss, latent | 0.265 (0.237) | 0.131 (0.076), z −8.4 | 0.114 | 0.088 | 0.106 (0.071) | 0.100 |
| t₃, latent | 0.253 (0.224) | 3.03 (0.171), z 1.5 | 3.09 | 0.181 | 0.134 (0.091) | 0.092 |
| t₃, observed | 0.286 (0.245) | 0.202 (0.124), z −2.9 | 0.104 | 0.408 | 0.129 (0.095) | 0.119 |
| log-normal, latent | 0.456 (0.443) | 1.85 (0.208), **z 2.7** | 2.30 | 0.183 | 0.156 (0.120) | 0.089 |
| log-normal, observed | 0.626 (0.594) | 0.424 (0.273), z −4.5 | 0.408 | 0.501 | 0.309 (0.274) | 0.174 |

- **Bret's claim under the rule: supported in 1 of 5 scenarios** (log-normal, latent
  selection: z 2.7). It is a statement about blow-ups: with heavy tails and a misspecified
  PS, pooled IPW's error exceeds 1 in 21/100 (log-normal) and 13/100 (t₃) datasets. Its
  typical error stays below Fed-GenMatch's in every scenario (median 0.08–0.27 vs 0.22–0.59),
  and with a correct PS (observed selection) IPW is more accurate outright (z −2.9, −4.5).
- **Fed-GenMatch never blows up but is biased everywhere** (bias 0.22–0.61 on an ATT of
  ≈ 1.24): 1:1 matching without bias adjustment on 10 continuous covariates and a nonlinear
  outcome. Its search helps a lot over W = I (FedMaha RMSE 0.75–1.18), and it reaches good
  balance (max |SMD| 0.04–0.16), but balance does not remove the matching bias.
- **FedDSM without bias adjustment beats Fed-GenMatch in every long-tailed scenario**
  (z ≤ −9) and never errs by more than 1. With its quadratic bias adjustment, FedDSM blows up
  in 5–6 datasets with observed selection (t₃ RMSE 0.408, worse than Fed-GenMatch, z 2.5),
  the same extrapolation failure as on the ACIC ATE (N10, N13); FedAIPW-quad (the same model
  in AIPW) blows up badly with latent selection (RMSE 9.7 and 35). Heavy tails are a real
  problem for polynomial outcome models.
- Centralized forest double-score matching (DSM-RF) is best or near-best everywhere.
- Accuracy only, no SEs. One DGP family; p = 10 continuous covariates.

---

### N21. IST real-treatment check (rct_osrct): FedDSM agrees with the trial; ATT-AIPW does not (2026-11-19)

Design and reading rule fixed before the run (docs/ist_design.md, "Real-treatment check"):
real aspirin arm and real 6-month death, confounded by OSRCT subsampling; reference = the
trial's own estimate on the 14,231 patients (ATE -1.35 pp, SE 0.71; ATT -1.74 pp, SE 0.62).
Per method: mean over 100 replications minus the reference, z = diff / sqrt(SE_ref^2 +
MCSE^2); |z| > 2 flags bias. No ranking. Results: results/ist_rct, results/ist_rct_att.

| Method | ATE mean (z) | ATT mean (z) |
|---|---|---|
| FedDSM, ps = x | -1.29 (0.08) | -1.66 (0.13) |
| FedDSM, ps = site | -1.32 (0.03) | -1.56 (0.28) |
| FedDSM-noBA, ps = x | -2.54 (-1.63) | -2.01 (-0.42) |
| FedAIPW-quad, ps = x | -0.90 (0.62) | -1.87 (-0.20) |
| Pooled PS IPW (Hajek) | -1.33 (0.03) | -2.93 (-1.87) |
| Pooled PS AIPW | -0.09 (1.73) | -0.01 (**2.73**) |
| Fed-AIPW, FedAvg (Khellaf) | -0.24 (1.51) | -0.13 (**2.54**) |
| Fed-AIPW, NN (Khellaf) | -0.24 (1.52) | -0.20 (**2.42**) |
| Meta-SW AIPW | -0.93 (0.57) | -0.13 (**2.51**) |
| Forest AIPW (central) | -2.33 (-1.34) | -2.29 (-0.87) |
| Forest DSM (central) | -1.78 (-0.59) | -1.74 (-0.01) |

- No method is flagged on the ATE. On the ATT, all four AIPW estimators with linear outcome
  models are flagged (about +1.6 pp, toward zero); FedDSM and the quadratic-score AIPW are
  within 0.2 pp. Why linear ATT-AIPW fails here is not established (binary outcome,
  linear model: a candidate, untested).
- The reference has SE 0.62-0.71 pp and is shared by every method: agreement is "not
  distinguishable from the trial", not "unbiased".
- SD over replications 1.2-2.2 pp; FedDSM 1.5 (ATT) and 1.9 (ATE). No SE/CI for FedDSM yet,
  so coverage is not reported.
- Fed-GenMatch's rows (config fedgm_treated_raw, ATT) were not run (stopped 2026-11-19).

## Compatibility notes (no effect on results)

- `MW_estimation_pooled` passes `multi_class="multinomial"`, removed in scikit-learn 1.8
  → `environment.yml` pins `scikit-learn<1.8` (`e53e2a5`).
- `generate_multivariate_mixtures_of_normals` (DGP B) uses `np.NaN` (l. 451, 453),
  removed in NumPy 2 → alias restored in `src/estimators/_authors.py` (`6de3c74`).
- `MW_estimation(..., scale=True)` fits Θ on unscaled X and predicts on scaled X; we
  never pass `scale=True`.

### N22. Prognostic score under privacy levels (shared; 2026-11-23)

Design and full table: `docs/prognostic_privacy.md` (fixed before the run, one amendment
after a 2-dataset pilot). Bret's single-arm setting: treated rows public; m̂0 fitted on
controls. Fresh data: ACIC reps 20–29 (770), IHDP 100, IST 100.
- **Best privacy-utility point found: `binned_t` at L1.** Ridge on main effects plus
  threshold indicators at the *treated* deciles (free under the assumption). Released
  per fold by secure aggregation, every bin ≥ 10 controls per fold. Treated R² on ACIC
  0.727, against 0.487 for FedDSM's default and 0.847 for a centralized forest (67% of
  the gap). No harm on IHDP or IST. No exact exposure. This fixes D8 at a cost of 0.056
  R² vs N13's leaky binned score.
- **Formal DP (ε ≤ 10) destroys every sums-based model at these sizes.** The exception
  is a 2-number calibration of a treated-arm forest (`tcal`, R² 0.34 on ACIC at any ε).
  A noise-aware penalty floor does not help (post-hoc, 10 datasets).
- **Ridge on FedDSM's own basis** (`quad_ridge`) gives 0.676 for one more number per
  fold.
- Many-round boosting is the most accurate on ACIC (0.905) but worse than the
  polynomial on IHDP and IST.
- **Phase 2, end to end (fast arms; fresh ACIC reps 30–49, IST, IHDP):** `binned_t`@L1
  is adopted for both FedDSM and Fed-GenMatch. It cuts ACIC RMSE by a quarter (FedDSM
  0.309 → 0.231, z −5.3; Fed-GenMatch w = 1 0.264 → 0.213, z −5.2), with no harm on IST
  or IHDP. `quad_ridge`'s R² gain does not reach the estimate. The safety fix costs
  FedDSM 0.027 RMSE against the leaky score (z +5.2). With the GA search, Fed-GenMatch-`bt`
  beats FedDSM-`bt` on ACIC (0.202 vs 0.231, z −3.7; G8) and ties elsewhere. The
  membership attack on the release and the DP redesign are open.
