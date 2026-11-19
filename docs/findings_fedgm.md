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
