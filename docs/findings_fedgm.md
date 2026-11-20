# Findings: Fed-GenMatch (grant-funded project)

Federated genetic matching, starting from Bret Nestor's draft protocol (single-arm
setting: treated patients' data shareable, control sites send aggregates).
Code: `src/estimators/fedgm.py`, `src/privacy/fedgm_attacks.py`; centralized R GenMatch
(`src/estimators/genmatch.py`) is a shared baseline.

New entries: **G1, G2, …**, dated, newest last. Findings that concern both projects or
the shared datasets and baselines go in `docs/findings.md` (N21 onwards); FedDSM's in
`docs/findings_feddsm.md`.

## Earlier entries (in `docs/findings.md`, not moved)
- N2, N3: centralized GenMatch pilot; matching discrepancy; balance on ATE vs ATT
- N15: Fed-GenMatch normaliser ablation, IST single-arm
- N16: centralized R GenMatch vs FedDSM on IST and ACIC ATT
- N18: reconstruction from Fed-GenMatch's messages (privacy E2)
- N20: long-tailed covariates, Fed-GenMatch vs propensity weighting and FedDSM

## Design notes
- `docs/fedgm_protocol_options.md` (2026-11-19): protocol options for the federated
  derivation (local matching, secure argmin, secure aggregation, per-patient DP).

## Open runs
Fed-GenMatch on the multi-site benchmarks, ATT (`experiments/configs/fedgm_*_att.py`),
stopped 2026-11-19 and resumable: IHDP 100/100; IST observational 32/90; Khellaf DGP A
29/90; ACIC rep 0 and DGP B not started; IST real-treatment check (`ist_rct_att.py`,
config `fedgm_treated_raw`) not started.

## G1 (2026-11-19): matching with replacement costs nothing in accuracy on IST single-arm

Question (`docs/fedgm_protocol_options.md`, experiment 1): option O1 (each site matches
locally, so a control can serve several treated units) needs matching **with
replacement**. Does that cost accuracy compared with the draft's 1:1 assignment
without replacement?

Run: `experiments/configs/fedgm_reuse.py` → `results/fedgm_reuse` (draft protocol,
treated-raw normaliser, ATT, 1 match per treated), with each control used at most 2 or
4 times, or without limit (= O1). The datasets and reference arms come from
`results/fedgm_ablation`, with reuse cap 1 = `fedgm_treated_raw`. 100 reps per scenario.
Summary: `experiments/checks/fedgm_reuse_summary.py` → `results/fedgm_reuse/paired.csv`.
z = paired squared-error difference against reuse cap 1 (> 2 = differs).

| Scenario | Reuse cap | RMSE (pp) | Bias (pp) | z vs cap 1 | Median max \|SMD\| | Distinct controls |
|---|---|---|---|---|---|---|
| single_arm (≈ 235 treated) | 1 (draft) | 3.00 | −0.11 | — | 0.093 | all |
| | 2 | 3.26 | 0.00 | 1.3 | 0.089 | 206 |
| | 4 | 3.03 | −0.12 | 0.1 | 0.088 | 202 |
| | none (O1) | 3.28 | +0.35 | 1.5 | 0.089 | 202 |
| single_arm_nt50 (50 treated) | 1 (draft) | 6.72 | −0.85 | — | 0.200 | all |
| | 2 | 7.05 | −0.79 | 0.7 | 0.200 | 48 |
| | 4 | 7.06 | −0.81 | 0.8 | 0.200 | 48 |
| | none (O1) | 6.99 | −0.95 | 0.6 | 0.200 | 48 |

FedDSM on the same datasets: RMSE 2.61 and 5.53 pp. Every Fed-GenMatch arm stays worse
than FedDSM (z 2.3–3.3), as in N15.

- **No reuse arm differs from the draft** (|z| ≤ 1.5); the RMSE differences (≤ 0.34 pp)
  are within noise. Balance on the GA's own criterion is the same or slightly better.
- Reuse is limited even without a cap: about 15% of the treated share a control with
  another treated unit at 235 treated, and 4% at 50 treated.
- The Mahalanobis arm (no GA search) gives the same answer: RMSE 3.98–4.02 against
  4.00 pp (single_arm).
- The search budgets were similar (median 3,300–3,900 evaluations at 235 treated). The
  runtimes are not comparable: the arms shared one 4-worker pool, and the uncapped arm
  uses a different code path in our simulator.
- Consequence for the protocol: the accuracy argument for keeping the draft's
  1:1 assignment without replacement does not hold here, so O1 (local matching, no
  global distance matrix) is not ruled out by accuracy. Its leak, the per-treated
  minimum distances, is still untested (experiment 2).
- Scope: one dataset family (IST single-arm), the treated-raw normaliser, 1 match per
  treated, and the ATT only. The cap-1 rows were produced by an earlier code version;
  the datasets (tau_true) match exactly, but the GA seeds differ by config name, so the
  pairing is by dataset, not by search path.
