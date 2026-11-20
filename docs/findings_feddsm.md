# Findings: FedDSM (side project)

Federated double-score matching (our method): match on (logit ê, cross-fitted prognostic
score) with every model fitted from per-site sums. Code: `src/estimators/feddsm.py`,
`src/estimators/flex_outcome.py` (its centralized forest references),
`src/privacy/feddsm_attacks.py`.

New entries: **D1, D2, …**, dated, newest last. Findings that concern both projects or
the shared datasets and baselines go in `docs/findings.md` (N21 onwards); Fed-GenMatch's
in `docs/findings_fedgm.md`.

## Earlier entries (in `docs/findings.md`, not moved)
- N4–N9: from equal-outcome-model matching to FedDSM; authors' DGPs, LaLonde, ACIC 2016
- N10–N13: ACIC 2016 against flexible centralized AIPW; forest, tuned and binned scores
- N16: centralized R GenMatch vs FedDSM on IST and ACIC ATT
- N19: what FedDSM's messages reveal (privacy E2b). Its "reconstructs no covariate
  values" covers the attacks run; solving the per-fold B'B for records is untested on IST.

Design and inference notes: `docs/feddsm_protocol.md`, `docs/feddsm_inference.md`.

## D1 (2026-11-19): coverage of the IF SE: nominal except on ACIC, where it is about half the spread

The SE: `docs/feddsm_inference.md` candidate A (plug-in influence function; matches and
both scores treated as fixed), in `feddsm.py` since commit a3191836. Run:
`experiments/feddsm_se_runs.sh` → `results/feddsm_se/<config>`. These are the original
configs and seeds: τ̂ is identical to the committed runs, and only the SE is new.
Summary: `experiments/checks/feddsm_se_summary.py` → `coverage.csv` (per scenario)
and `coverage_by_family.csv` (rows pooled per family). FedDSM (bias-adjusted), 95%
normal CI; MC SE of coverage in brackets.

| Family (reps) | Estimand | PS | Coverage | Median SE/SD | Reading |
|---|---|---|---|---|---|
| Khellaf DGPs A/B, 6 scenarios (100) | ATE | x / site / khellaf | 96.7 / 95.8 / 96.8% (0.7–1.0) | 1.06 | nominal |
| | ATT | x / site / khellaf | 95.5 / 95.7 / 96.0% (0.8) | 1.02 | nominal |
| IHDP (100) | ATE | site / khellaf | 97 / 98% (1.4–1.7) | 1.8–1.9 | conservative: fixed design, truth = sample ATE |
| | ATT | site / khellaf | 99 / 96% (1.0–2.0) | 1.1–1.6 | conservative |
| IST obs_good, obs_poor, obs_site (100 each) | ATE | site | 96.3% (1.1) | 1.07 | nominal |
| | | x | 92.0% (1.6) | 1.04 | obs_site 82%: bias/SD −1.4, the PS omits the site confounder |
| | ATT | site | 95.3% (1.2) | 1.06 | nominal |
| | | x | 86.7% (2.0) | 1.03 | obs_site 72%: the same bias |
| IST single_arm (100) | ATT | x | 91% (2.9) | 0.94 | slightly low, within 1.4 MC SE of 95% |
| Long-tailed, 5 scenarios (100) | ATT | x | 97.0% (0.8) | 0.96 (0.90–1.08) | nominal; t3_observed 99% with bias/SD −0.9, because its large negative errors come with large SEs (corr. −0.91) |
| IST real treatment (100) | ATE / ATT | x, site | 93 / 98% | 0.93–1.04 | noisy reference (SE 0.6–0.7 pp): not a check of the SE |
| **ACIC 2016, 77 settings (20)** | **ATT** | x | **68.2% (1.2)** | **0.53 (0.27–1.47)** | **undercovers** |
| **ACIC 2016** | **ATE** | x | **63.8% (1.2)** | **0.42 (0.05–1.43)** | **undercovers** |

- **Where the SE's spread matches, coverage is nominal**, including at poor local overlap,
  with no local overlap, at poor global overlap (IST obs_poor), and on long-tailed
  covariates. The only failures with a correct PS are on ACIC.
- **IST obs_site with ps = x** shows the SE does not hide a misspecified PS. The SE is
  right (SE/SD 1.0–1.1), but the estimate is biased, as N14 showed. ps = site restores
  nominal coverage.
- **ACIC: the SE is too small, not the estimate too biased.** A normal approximation
  with each setting's own bias and a correct SE would give 92% coverage (ATE and ATT);
  with its SE ratio and no bias, 60% (ATE) and 71% (ATT). Observed: 64% and 68%.
- **The missing variance comes with the bias adjustment.** FedDSM-noBA (same matches)
  has median SE/SD 0.99 (ATE) and 1.01 (ATT), but the bias-adjusted FedDSM has 0.42 and
  0.53. It is not the score's size: in the ATT, settings with 130 and with 1,355 quadratic
  basis terms fall short equally (SE/SD 0.51 and 0.55). The likely cause is treating the cross-fitted m̂ as fixed in the
  adjustment term (A's stated blind spot). That points to candidate D (Yang & Zhang's
  correction), or to a bootstrap check on a few ACIC settings first, to confirm a refitting
  SE reaches the observed SD.
- FedDSM-noBA's SE is not usable: from 1.0 to 13 times its SD (Khellaf 3.5, IHDP 11.5),
  because without the adjustment the plug-in residual is the outcome's full variation.
  Report the SE for FedDSM only.
- Scope: IF SE A only; candidate C (multiplier bootstrap) not run. ACIC: 20 reps per
  setting, so the per-setting numbers are noisy; the pooled 1,540 rows are not.
