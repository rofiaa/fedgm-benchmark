# Fed-GenMatch with FedDSM's matching step (design, fixed 2026-11-21 before the run)

Origin: G5. Matching on FedDSM's two scores comes closest to FedDSM. What remains
different is the matching step: FedDSM uses M = 4 with replacement and bias adjustment
(BA), Fed-GenMatch 1:1 without replacement and no BA. The user asked to add both.

- **4 per treated, with replacement**: `fedgm.assign(m=4, reuse=None)`, each treated
  unit's 4 nearest controls. FedDSM's R `Match(ties=TRUE)` also keeps tied controls with
  fractional weights; ours takes exactly 4.
- **BA** (`FedGM-BA`, `FedMaha-BA`, same matches): τ̂ = mean_t(Y − m̂0) − mean over the
  matched controls, with multiplicity, of (Y − m̂0). m̂0 = FedDSM's least-squares score
  (cross-fitted for the controls), as in FedDSM. Federated: one more aggregate after the
  search (each site's residual sum over its matched controls).

| Config | Matching variables | Normaliser / objective | Matches |
|---|---|---|---|
| `fpm_s_m1` | logit ê + m̂0 (FedDSM's) | pooled diag / pooled SD (G4) | 1:1 without replacement |
| `fpm_s_m4` | logit ê + m̂0 | pooled diag / pooled SD | 4, with replacement |
| `fpm_x_m1` | 31 X + logit ê + m̂0 (G5's centre) | pooled diag / pooled SD | 1:1 without replacement |
| `fpm_x_m4` | 31 X + logit ê + m̂0 | pooled diag / pooled SD | 4, with replacement |
| `fpm_draft_m1` | 31 X (Bret's draft) | S_t / eq. 11 | 1:1 without replacement |
| `fpm_draft_m4` | 31 X | S_t / eq. 11 | 4, with replacement |

Each arm gives FedGM, FedMaha (w = 1), FedGM-BA, FedMaha-BA. `fpm_s_m4`'s FedMaha-BA
is FedDSM up to the scaling (diagonal pooled SD vs Mahalanobis) and ties.

Data: IST single-arm, ≈ 235 and 50 treated, reps 100–299 (the datasets of G5).
References from `results/fedgm_ps_prog`: draft, FedDSM, and the G5 arms. The m1 arms
rerun with their own GA seed (config name), so they also show the search's noise
against G5's `fpp_s_quad_logit` / `fpp_x_quad_logit`.

Reading rule (paired squared-error z, |z| > 2; a choice needs both scenarios):
- primary: the effect of BA (X-BA vs X, same matches) and of m = 4 (m4 vs m1) in each
  variable set; the best FedGM arm vs FedDSM and vs the draft;
- secondary: FedGM vs FedMaha within each arm (does the search add anything once the
  matching step is FedDSM's?); bias; rounds.
- Expectations: BA helps most at 50 treated (fewer good matches); m = 4 lowers variance;
  `fpm_s_m4` FedMaha-BA ≈ FedDSM; the search adds little over w = 1.

## Result
`docs/findings_fedgm.md` G6: m = 4 with replacement closes the gap to FedDSM in every
variable set (both scenarios); BA does not matter once the matches are good.
