# Fed-GenMatch: options for the federated derivation (2026-11-19, draft for Bret)

Input: Bret_GM_derivation.tex, Sec. "Federated Genetic Matching" (local copy of
2026-11-16, the current version). Companion to `docs/meeting_questions.md` (10 open points on
the draft, still valid) and findings N15 (accuracy) and N18 (privacy E2).
Status markers: **[measured]** = our experiments; **[analysis]** = derived here, not yet
tested.

## 1. What the draft sends, and what it reveals

Per objective evaluation (one candidate W; the GA runs pop_size per generation, median
5,000 per dataset in N15: the draft's "per generation" undercounts by pop_size):

| Message (draft eq.) | Size per site | Who learns it | Reveals [measured, IST single-arm, ≈ 238 treated] |
|---|---|---|---|
| Cross terms B⁽ᵏ⁾ = T(W) x̃ᶜ (fed_dist) | n_t × n_{c,k} | coordinator | 98% of controls re-identified, 94% of values exact, from the first evaluation; 80% with only 20 treated |
| Control norms C⁽ᵏ⁾ (fed_dist) | n_{c,k} | coordinator | needed to rebuild D; quadratic in x |
| Matched-set moments n*, Σx, Σx² (fed_suffstat) | 2p + 1 | coordinator, per site | 92% of controls solved: the coordinator chose the matched sets, so the sums are equations in known unknowns |
| Laplace noise per entry (privacy remark) | | | at every ε tested, ≤ 0.6% of matches survive, yet 98.5% re-identified at ε = 1,000 (noise averages out over evaluations) |

Three root causes:
1. **The coordinator receives per-control numbers** (B, C) that are linear or quadratic in
   each record.
2. **The coordinator knows which controls are matched**, so every matched-set sum is a
   solvable linear equation.
3. **Thousands of releases.** Any per-release protection must be composed over
   pop_size × generations, per patient: one control enters n_t entries of B per
   evaluation, so ε per entry is not ε per patient (100 evaluations at ε = 0.1 per entry ≈ 2,380 per
   patient here).

## 2. What the coordinator actually needs

Only (a) **which treated unit goes with which site's control**, to define the matched sample,
and (b) **the global balance statistics** of that sample (2p + 1 numbers) to score W.
Neither needs the distances or the identities of the matched controls. Because the treated
data are shareable, every site can compute its own slice of D(W) locally, which the draft
already notes.

## 3. Options

| # | Change | Removes | Remaining leak | Accuracy cost (to measure) |
|---|---|---|---|---|
| O1 | **Local matching with replacement.** Each site matches every broadcast treated unit to its own nearest control and sends only that distance per treated (n_t numbers, not n_t × n_{c,k}); the coordinator assigns each treated unit to the site with the smallest. | cause 1 (B, C never leave) | the n_t minimum distances. **[measured, findings_fedgm G2]** δ²(W) is linear in w while the nearest control stays the same, so the coordinator recovers \|x̃ᵗ_ℓ − x̃ᶜ_ℓ\| per coordinate: after a full search, 20% of controls exposed, 8% rebuilt exactly, most of the rest re-identified (≈ 235 treated, IST) | with vs without replacement; reuse of controls |
| O2 | **Secure argmin across sites** (MPC comparison of the K minimum distances per treated): the coordinator learns only the winning site per treated, or nothing. | O1's remaining leak | which site wins, per treated and evaluation | none (exact); cost n_t (K − 1) secure comparisons per evaluation |
| O3 | **Balance by secure aggregation**: each site sums Σx, Σx², count over its own matched controls (weighted by reuse); the coordinator receives only the global sums. | cause 2 (indices unknown, per-site sums hidden) | the global matched-control mean and variance per evaluation; membership by differencing across evaluations | none (exact) |
| O4 | **DP on the global balance sums, accounted per patient**: Gaussian noise; sensitivity bounded by a reuse cap c (with replacement) or by the one-swap property (without; docs/privacy_math.tex); zCDP composition over evaluations. Cut evaluations (smaller GA budget) or choose W by a private selection rule (report-noisy-min), since only the ranking of candidates matters. | cause 3 | formal ε, δ per patient | noisy objective → worse W; smaller search |
| O5 | **Outcome step**: one securely aggregated Σ Y (and count) over matched controls. | | one release | none |

Without replacement (the draft's 1:m assignment) needs the global distance matrix in one
place; doing the assignment inside MPC is possible but expensive. If Prof. Li and Bret accept
matching with replacement (meeting_questions, Prof. Xiaoxiao Q2), O1–O5 avoid it.

**Proposed v1:** O1 + O2 + O3 + O5 (exact, no noise: same matches as centralized GenMatch
with replacement), then O4 as the private variant. Remaining leak without O4: global
matched-sample moments across evaluations, which a membership attack (as in E1) can
measure.

## 4. Experiments that would settle the costs (centrally simulable with `fedgm.py`)

All on the IST single-arm datasets (100, ≈ 235 and 50 treated) and the long-tailed
scenarios, paired with the draft's version:
1. **With vs without replacement**, and a reuse cap c ∈ {1, 2, 4}: RMSE, max |SMD|.
   **Done (G1): no accuracy cost.**
2. **O1's leak:** run the attack in §3 (fixed nearest control across evaluations) on the
   minimum distances; if it works, O2 is required, not optional. **Done (G2): it works;
   O2 is required.**
3. **O4's cost:** noisy objective at several per-patient budgets with a reduced search
   (e.g. pop 20 × 10 generations): RMSE vs ε.
4. **O3's residual leak:** membership AUROC on the sequence of global balance sums.

## 5. Corrections to the draft's text (in addition to meeting_questions 1–9)

- The expansion after eq. (fed_dist) has a spurious W′: it should read
  (xᵗ − xᶜ)′ (Σ^{-1/2})′ W Σ^{-1/2} (xᵗ − xᶜ).
- Algorithm 1 cites `eq:assignment` and `eq:global_pooling`; the labels are
  `eq:fed_assignment` and `eq:fed_pooling`.
- The privacy remark composes "across the R_max generations"; releases happen per
  evaluation (pop_size per generation).
- W is defined as diagonal in a box (eq. wbox) but called a positive-definite p × p matrix in the setup paragraph.
