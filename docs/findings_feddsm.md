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
