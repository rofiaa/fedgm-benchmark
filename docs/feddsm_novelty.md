# FedDSM: what is new (draft for the proposal slide, 2026-11-20)

Sources: `docs/evaluation_metrics.md` (each paper read from its own text; only entries
marked [V] there are used here). FedDSM's own results: findings D1 (inference), N14/N16
(accuracy), N19 and D2 (privacy).

## The gap

Double-score matching (DSM: match on the propensity score and a prognostic score) is
established **centrally**. Federated causal inference is established for **weighting**.
Federated **matching** exists only within sites, or by sending every patient's propensity
score to a sponsor. No method we found matches across sites on both scores, with the scores
fitted from aggregates, and comes with an SE.

| | Scores | Data setting | Matching across sites | What leaves a site | Inference |
|---|---|---|---|---|---|
| Leacy & Stuart 2014 | PS + prognostic | central | — | — | model-based and empirical SE, coverage |
| Antonelli et al. 2018 | PS + prognostic (DSM) | central | — | — | approximate SE that "underestimates the true standard error" |
| Yang & Zhang 2023 | multiply robust DSM | central | — | — | variance adjusted for estimated scores (Thm 2); weighted bootstrap |
| Li et al. 2019 (AJE) | PS or disease-risk score | distributed | no: within sites | aggregates | meta-analytic and risk-set CIs |
| Koga et al. 2023 | exact matching | multi-site, DP | no: within sites | DP-protected aggregates (Laplace + smooth sensitivity) | not verified ([S] in the log) |
| Liu, Wang & Ye 2026 (FPSM) | PS only (federated forest) | federated | yes, at a sponsor | **each patient's PS and treatment, in plaintext** | none |
| Khellaf, Bellet & Josse 2025 | PS (aggregated) | federated | no: weighting | model updates | asymptotic variance; no coverage reported |
| Xiong et al. 2023; Han et al. 2023 | PS / outcome models | federated | no: weighting / AIPW | summary statistics | sandwich / closed-form variance |
| **FedDSM (ours)** | **PS + cross-fitted prognostic** | **federated** | **yes** | **sums only for the models (exact pooled fit); the estimate sends no outcome, but v0's per-cell sums reveal them (D2)** | **IF SE from 3 sums per site; coverage 95–97% where the estimate is unbiased; ACIC undercovers from bias (D1)** |

## Three claims for the slide

1. **First federated double-score matching.** Both scores are fitted from per-site sums
   and equal the pooled fit exactly (distributed Newton for the PS; sufficient statistics for
   the cross-fitted prognostic model); matching uses all sites' controls.
2. **Outcome-local estimate.** τ̂ = Σ_k S_k / Σ_k N_k: each site sends two sums over its
   own patients, so the estimate sends no patient's outcome (`feddsm._local_tau`, tested
   equal to the pair-difference form). The prognostic fit is a separate release: in v0
   its per-cell sums do reveal outcomes (D2), so this claim holds only with v1's
   aggregation.
3. **Federated inference.** A plug-in influence-function SE from three sums per site;
   nominal coverage on Khellaf's DGPs, IST and long-tailed scenarios. ACIC undercovers
   because of per-dataset bias from the quadratic score, not because the SE is too small
   (D1, conditional check).

## What we must not claim

- **Privacy.** v0 releases per-(site, fold) prognostic sums and each patient's scores:
  membership inference (N19) works, and the per-cell sums give away every member and
  outcome of each cell up to 80 patients, which is 41% of the control patients (D2).
  The privacy claim belongs to the v1 protocol (secure aggregation, folds
  across sites, secure matching: `docs/feddsm_protocol.md`). Of v1, only pooling the
  prognostic folds is measured (D3): membership AUROC 0.94 → 0.69 for the smallest
  cells, which is reduced, not removed, so v1 can claim "much less disclosure", not
  "private".
- **"Doubly robust".** That is Antonelli's and Yang & Zhang's property under their
  conditions; we have not shown it for FedDSM.
- **Rows marked [S] in evaluation_metrics.md** (e.g. Antonelli's and Yang & Zhang's
  coverage tables) need checking against the papers before they are cited.
