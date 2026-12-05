# Fed-GenMatch: problem statement, evaluation and related work (draft for discussion, 2026-11-28)

Working draft after the meeting with Prof. Chen (2026-11-27). It answers five questions:
what problem we solve, for whom, how the method should be formulated, how performance should
be measured, and what the literature already offers. Facts from our runs are marked as
results. Literature entries say how far each was checked (**read**: full text read;
**abstract**: abstract or index record only; **memory**: not checked here, verify before
citing).

---

## 0. Short answers

1. **Problem.** Estimate the effect of a treatment given to one single-arm cohort (a
   precision-oncology programme or a single-arm trial) by building an external control
   group from patients held at several institutions that cannot share patient-level data.
2. **Target population and estimand.** The treated cohort itself: the average treatment
   effect on the treated (ATT), for these treated patients (sample ATT), on the risk- or
   mean-difference scale. Survival estimands are not yet covered (a gap; Section 2.4).
3. **Is RMSE wrong?** Not in our simulated benchmarks.
   - There the "true value" is not an estimate. It is the exact ATT of that dataset's
     treated patients, computed from the simulation's noiseless outcome means.
   - RMSE against it is what ACIC 2016 used.
   - But it is a *sample-specific* target, and we must name it.
   - Prof. Chen's point applies fully where the reference is itself an estimate (our IST
     real-treatment check). There we did not use RMSE; we used a difference with a combined
     standard error.
   - One metric needs no truth at all and should be added: the gap between the federated
     and the centralized estimate (Section 4).
4. **Has anyone selected variables before GenMatch?** Not that we found: no paper runs a
   LASSO and then GenMatch. Two closely related lines exist:
   - learn the matching distance from an outcome model: Model-to-Match with LASSO (Lanners
     et al. 2023), MALTS (Parikh et al. 2022);
   - drop covariates by their outcome-predictive value: FLAME (Wang et al. 2021).

   MALTS reports beating GenMatch in its simulations. Theory on confounder selection
   (De Luna et al. 2011) says unnecessary covariates cost efficiency.
5. **Is the weight search meaningful?** In our results it buys about 5% RMSE on ACIC and
   nothing detectable on IST or IHDP, at thousands of cross-site evaluations. Theory for
   bias-corrected nearest-neighbour matching (Lin, Ding & Han 2023) needs no tuned weights.
6. **Other ways to balance distributions:**
   - entropy balancing / matching-adjusted indirect comparison (MAIC);
   - stable balancing weights;
   - cardinality matching;
   - covariate-balancing propensity scores;
   - energy balancing;
   - learned distances (MALTS, Model-to-Match).

   For the single-arm design the most natural candidate is **entropy balancing of the
   controls to the treated means**. Its target moments come from the treated data, which
   are shareable, and it needs a few Newton rounds instead of thousands of evaluations.
   Untested (Section 6).

---

## 1. Where the project comes from: Weymann et al. (2021) [read]

Weymann et al., *Matching methods in precision oncology: an introduction and illustrative
example*, Mol Genet Genomic Med 9:e1554.

**What they did:**
- **Setting:** BC Cancer's Personalized OncoGenomics (POG) programme, a **single-group**
  study: whole-genome and transcriptome analysis guides treatment for advanced cancers.
- **Treated:** 230 POG patients (2014–2015).
- **Controls:** 5,224 eligible POG-naive patients from the provincial cancer registry, one
  data holder.
- **Matching:**
  - 1:1 propensity-score matching, and 1:1 genetic matching on the PS plus covariates;
  - covariates chosen a priori as related to both POG participation and mortality, with
    specifications by AIC;
  - stratified by breast cancer vs other cancers.
- **Balance:** standardized differences, variance ratios, QQ plots, bootstrapped KS tests
  and paired t-tests. Genetic matching left 4 of 54 covariates imbalanced against 8 of 54
  for PS matching.
- **Outcomes:** overall survival (Kaplan–Meier, Weibull hazard ratio), 1-year survival, and
  1-year mean survival time (inverse-probability-of-censoring weighting).
- **Results:**
  - **Overall:** genetic matching gave HR 0.97 (0.68–1.39).
  - **Subgroup whose treatment changed (n = 35):** HR 0.34 (0.14–0.86).

**What it leaves open, which defines our project:**
1. **All controls sat in one registry.** Evaluations that need controls from several
   provinces, countries or hospital networks cannot pool them. That is the federated
   problem.
2. **The treated groups are small** (230, and 35 in the key subgroup). Our 50-treated IST
   scenario is in this range.
3. **Genetic matching was chosen for better balance, not shown to give a more accurate
   effect estimate.** Diamond & Sekhon (2013) say GenMatch "may or may not decrease the
   bias" [read].
4. **The paper notes that the bootstrap is invalid for matching with replacement** and that
   "additional methods development is required" for standard errors.
5. **The outcome is time-to-event.**

---

## 1b. The grant's case study (PRISm, Activity R1, aim ii) and the POG data

**What the grant asks for** (text supplied 2026-11-28): "a case study of
privacy-preserving federated analytics … for targeted treatment evaluation in rare
cancers".
- It will "simulate a privacy-constrained distributed learning environment, transmitting
  privacy-preserving information using PHSA data alongside entrectinib trial data and US
  EMR-derived Flatiron data".
- It will run "real-world validations of methods for distributed causal inference … to
  address heterogeneity, reduce bias, and improve efficiency compared to standard
  meta-analysis".
- Privacy of synthetic data is to be assessed with membership inference attacks.

**What this fixes for us:**
1. **The design is a single-arm trial with external controls.** The treated are entrectinib
   trial patients (a rare-cancer targeted therapy); the controls are BC (PHSA / BC Cancer)
   and US (Flatiron) real-world patients. That is our ATT-for-the-treated-cohort framing.
2. **There are few, heterogeneous control sites:** K = 2 (BC, US Flatiron), in different
   countries and care systems. Site differences in Y(0) given X are a real threat to
   assumption 2.3(2), and the site may have to be treated as a confounder.
3. **The treated cohort is small.** A published entrectinib-vs-Flatiron comparison in ROS1+
   NSCLC had 53 entrectinib and 69 real-world crizotinib patients, with weighted HR for
   time to treatment discontinuation 0.72 (0.51–1.02) [search summary of Doebele et al.,
   ASCO 2019 / Comp Eff Res 2021; verify]. Our 50-treated scenario is the relevant one.
4. **The outcomes are probably time-to-event, but the grant text does not say so.** This is
   an inference (corrected 2026-12-01), from:
   - Weymann et al.: overall survival;
   - the published entrectinib–Flatiron comparison: time to treatment discontinuation and
     real-world PFS;
   - FedECA: time-to-event;
   - POG570's public treatment and survival table.

   Confirm the endpoint with Bret. Our estimators handle binary and continuous outcomes
   only.
5. **The comparator named by the grant is "standard meta-analysis".** Our benchmark must
   include a per-site analysis combined by meta-analysis (inverse variance), not only the
   pooled centralized one.
6. **The treated data may not be shareable.** The grant lists the trial data as one of the
   silos. Bret's single-arm assumption (treated rows shareable) must be confirmed with the
   data owner; if it fails, every "free" treated-side computation (selection on the treated,
   cut points, ranges, target moments) needs protection too.
7. **Real-data validation has no ground truth.**
   - On the real data, accuracy can only be judged by (a) agreement with the centralized
     pooled analysis run inside the secure environment, and (b) agreement with published
     analyses.
   - This is where Prof. Chen's objection to RMSE bites. Simulated or semi-synthetic
     benchmarks remain necessary for accuracy against a known truth.

**The EGA study EGAS00001001159** ("The BC Cancer Agency's Personalized Onco-Genomics
Project"):
- **What it holds:** about 1,483 single-patient datasets of genome (or exome) and
  transcriptome sequence data, controlled access (policy EGAP00001000045). It is the same
  POG programme as Weymann et al.
- **What its metadata lists:** no treatment, survival or demographic variables (checked
  from the study page and the metadata API). The clinical data would come from the
  PHSA / BC Cancer records, as the grant says.
- **Design consequence:** matching covariates must be measured at every site. Genomic
  features exist for POG / trial patients but, in general, not for registry or EHR
  controls. So they can define the treated cohort and subgroups, but cannot be matching
  covariates unless the control sites have them too. Check what genomic testing variables
  Flatiron and the BC registry hold.

**Data we could test time-to-event methods on (checked 2026-12-01):**

| Data | Survival information | Controls? | Access |
|---|---|---|---|
| IST (local) | real days to death or censoring (`TD`) for all 14,231 patients; 23.6% dead by 6 months (median 22 days to death); survivors censored at a median of 182 days, only 0.8% before day 150 | built by our design (semi-synthetic, as today) | have it |
| POG570 (Pleasance et al. 2020, Nat Cancer), bcgsc.ca/downloads/POG570 | `Table_S2_Treatment.xlsx`, described as "Treatment and survival data"; `Table_S1_Demographics.xlsx`; mutations, expression, copy number | POG patients only (no POG-naive controls) | public download; research use, "treated as controlled datasets", no redistribution; contents of the tables not yet seen |
| EGA EGAS00001001159 (POG) | none in the metadata | — | controlled access (DAC application) |
| Entrectinib trial, Flatiron, PHSA EMR | the grant's real data | Flatiron, PHSA | through the grant partners only |

On IST, follow-up is complete to day 150 for 99% of patients, so a semi-synthetic
time-to-event benchmark is possible with an exact truth:
- Y(0) = the real survival time, truncated at day 150;
- Y(1) simulated by a known effect;
- censoring simulated;
- truth = the treated patients' restricted mean survival time difference, or the
  difference in survival at day 150.

---

## 2. Problem statement (draft)

### 2.1 Setting
- **One treated cohort** (single-arm trial or programme, n_t patients) at a sponsor site
  T.
- **K control institutions**, site k holding n_k potential controls, with covariates X,
  treatment W ∈ {0, 1} and outcome Y.
- **Data governance.** Control records never leave their institution; only aggregates or
  protocol messages do. Treated records may be shared with the network, under Bret's
  single-arm assumption: the trial's patients consented to the analysis.
  - **This is an assumption to justify in the paper, not a given.** If it fails, the
    treated side needs protection too.

### 2.2 Target population and estimand
- **Target population:** the treated cohort, i.e. patients like those who received the
  programme.
- **Estimand:** ATT = E[Y(1) − Y(0) | W = 1].
  - **Sample version (proposed primary):** the average over *these* n_t treated patients,
    conditional on their covariates. This is the question a single-arm evaluation asks:
    "what did the programme do for the people who got it?"
  - **Population version:** over the population that would enrol. It needs the treated
    cohort to be a sample from that population, and its variance includes the sampling of
    the treated.
  - The choice matters for coverage (Section 4.2). **Decide this with Prof. Chen.**
- **Scale:** risk difference (binary outcome) or mean difference.

### 2.3 Assumptions
1. **Consistency.**
2. **No unmeasured confounding across the whole network:** Y(0) ⊥ W | X, with controls
   pooled over sites. If outcomes differ between sites given X (site effects), the site
   must be in X or the estimate is biased.
3. **Overlap for the treated:** every treated patient has comparable controls *somewhere*
   in the network. Federation helps here, because no single site needs to cover the
   treated.
4. **Covariates measured the same way at every site.**

### 2.4 The problem we solve
Estimate the sample ATT **as well as the centralized matched analysis would**, while:
- (a) disclosing as little as possible about control patients;
- (b) using as few communication rounds as possible.

This is a three-way trade-off: utility, privacy and communication.

### 2.5 Research questions
- **RQ1 (fidelity and cost).** Can a federated matching protocol reproduce the
  centralized estimate exactly, and with how many rounds and releases?
- **RQ2 (what matters for accuracy).** Once bias correction is used, which components of
  genetic matching affect accuracy?
  - the weight search;
  - covariate selection;
  - the number of matches;
  - the normaliser.
- **RQ3 (what each component discloses).** Under a stated threat model, what does each
  message reveal about control patients (membership, reconstruction), and what
  protection makes it acceptable?
- **RQ4 (frontier).** Which designs are on the utility–privacy–communication frontier?

### 2.6 Out of scope for now (gaps to state)
- **Survival estimands** (hazard ratio, restricted mean survival time, time to treatment
  discontinuation), the outcome type of Weymann et al., FedECA and the grant's entrectinib
  case. **First priority after the problem statement is agreed** (Section 1b).
- **Unmeasured confounding and sensitivity analysis.**
- **Protection of the treated data.**

---

## 3. Method formulation (modular)

Every candidate is the same four steps; each step has a federated protocol and a release.

| Step | Centralized version | What leaves control sites | Our current choice |
|---|---|---|---|
| A. Covariate selection | outcome LASSO among controls, 1-SE rule | per-fold sums of cross-products and outcome (if federated) | controls' LASSO |
| B. Distance and weights | weighted, standardized Euclidean distance; weights equal or searched | per weight vector: nearest-control identification and matched controls' sums | equal or genetic search |
| C. Matching | m = 4 nearest controls, with replacement | (part of B) | m = 4 |
| D. Bias correction | cross-fitted prognostic score from all covariates | per-fold sums (or coefficients only) | binned-step ridge |

The mathematical statement of each step is in `docs/fedgm_selection_summary.tex`. The
point for the paper: **the method is a pipeline whose federated cost is the sum of its
steps**, so each step is justified by its accuracy gain against its disclosure and rounds.

---

## 4. Evaluation metrics

### 4.1 What our "true values" are (checked in the code)

| Benchmark | Reference value | Exact or estimated? |
|---|---|---|
| ACIC 2016 (77 settings) | mean over the dataset's treated of μ₁(x) − μ₀(x), the simulator's noiseless outcome means | **exact**, sample-specific (conditional ATT) |
| IHDP (100 replications) | the same, from the simulated μ₁, μ₀ | **exact**, sample-specific |
| IST semi-synthetic | mean over the treated of E[Y(1) − Y(0) \| x, real Y(0)], from the known effect probabilities | **exact** given the sample |
| IST real-treatment check | the trial's own estimate on 14,231 patients (ATT −1.74 pp, SE 0.62) | **estimated** |

**In the simulated benchmarks the target is known exactly, but it changes with every
dataset.** The error τ̂ − τ_sample is the estimation error for the sample ATT. RMSE is the
square root of the mean squared estimation error over datasets, a standard summary.
ACIC 2016 reported bias, RMSE and coverage for its SATT target (Dorie et al. 2019)
[abstract; motivation read earlier].

### 4.2 Where Prof. Chen's concern applies
1. **When the reference is an estimate** (real data with an RCT or a pooled analysis as
   benchmark), τ̂ − τ_ref contains the benchmark's own sampling error, so RMSE overstates
   our error. We handled the IST real-treatment check this way: mean difference, with
   z = difference / √(SE_ref² + MCSE²), and no RMSE. Within-study comparisons (LaLonde-type)
   are read the same way.
2. **Coverage depends on the estimand.** Abadie & Imbens give different variances for the
   sample, conditional and population estimands [memory: Abadie & Imbens 2006,
   Econometrica; verify]. Coverage must be scored against the estimand whose variance we
   estimate. A CI built for the population ATT is conservative for the sample ATT.
3. **ACIC settings differ in scale,** so the mean RMSE over settings is dominated by a few
   settings. That is why we also report per-setting log RMSE ratios.

### 4.3 Proposed metric set (structured as ADEMP: Morris, White & Crowther 2019, Stat Med [abstract])
- **Estimand stated per benchmark** (Section 4.1).
- **Accuracy:**
  - bias ± Monte Carlo SE;
  - empirical SE;
  - RMSE against the dataset's own estimand;
  - on ACIC, the per-setting log RMSE ratio between methods.
- **Inference:** 95% CI coverage and width, against the estimand the SE targets.
- **Fidelity to centralization (new):** federated − centralized estimate on the same data.
  It needs no truth. It is exactly 0 for exact protocols, so for a noisy (DP) protocol it
  isolates the cost of privacy. Li et al. (2019) and Koga et al. (2023) report agreement
  with the pooled or non-private analysis [read / summary].
- **Balance:** max |SMD| and KS on all covariates, not only the selected ones.
- **Cost:** communication rounds, number of released values, runtime.
- **Privacy:** membership-attack AUROC and TPR at 1% FPR; DP budget (ε, δ) where used.

**To confirm with Prof. Chen:** whether his objection is (1), (2), or a preference for
another accuracy measure (e.g. absolute error or bias plus variance separately). Ask him
directly.

---

## 5. Related work

### 5.1 Federated or privacy-preserving external controls and multi-site ATT

| Work | What it does | Relation to us | Checked |
|---|---|---|---|
| Ogier du Terrail et al., **FedECA**, arXiv 2311.16984 / Nat Commun 2025 | federated IPTW for time-to-event outcomes; the treated arm in one centre, external controls split across centres | **closest setting to ours**; weighting, not matching; compared with MAIC | abstract |
| Khellaf, Bellet & Josse 2025 (arXiv 2505.17961) | federated propensity-score aggregation, ATE | our benchmark baseline | read |
| Liu, Wang & Ye 2026, Ann Oper Res (FPSM) | federated PS matching; patient-level PS sent to a sponsor in plaintext | matching, weak privacy | read |
| Koga et al. 2023 (arXiv 2310.06237) | DP multi-site ATE with exact matching within sites | DP + matching | summary |
| Li et al. 2019, AJE | PS / disease-risk-score matching within sites of distributed networks | within-site matching only | read |
| Han, Shen & Zubizarreta 2023 (arXiv 2309.12600) | multiply robust federated estimation of a target ATE | weighting | read |
| Saha & Trippa 2026 (arXiv 2611.05016) | single-arm trial plus only *published summaries* of external controls; interval of effects compatible with the data | the extreme privacy end: summaries only, partial identification | abstract |
| Wang, Wu & Chen 2025, NEJSDS (arXiv 2408.07193) | simulation comparison of ATT methods for externally controlled trials (PS matching, Mahalanobis, CEM, IPW, AIPW, TMLE); bias, SD, MSE, type I error | the centralized evaluation template for our setting | abstract |

### 5.2 Variable selection before matching, and outcome-informed distances

**No paper found that runs a LASSO and then GenMatch.** The closest:

| Work | Idea | Evidence | Checked |
|---|---|---|---|
| Lanners, Parikh, Volfovsky, Rudin & Page 2023, UAI (**Model-to-Match**) | learn the distance from an outcome model, operationalized with LASSO; then match | guarantees when the LASSO finds all confounders, without needing the linear model to be correct | abstract |
| Parikh, Rudin & Volfovsky 2022, JMLR (**MALTS**) | learn a "stretch" metric from outcome prediction on a training split | in their simulations it outperformed GenMatch, PS and prognostic-score matching | abstract |
| Wang et al. 2021, JMLR (**FLAME**) | match exactly on as many covariates as possible, dropping the least outcome-predictive first | bias depends on the importance of the dropped covariates | abstract |
| De Luna, Waernbaum & Richardson 2011, Biometrika | minimal confounder sets for nonparametric ATE estimation | covariates not needed for unconfoundedness lose efficiency | abstract |
| Brookhart et al. 2006, AJE | which variables to put in a PS model | outcome predictors help; treatment-only predictors add variance | memory |
| Shortreed & Ertefaie 2017, Biometrics | outcome-adaptive LASSO for the PS | (we tested it: ties our LASSO on ACIC) | memory |
| Belloni, Chernozhukov & Hansen 2014, REStud | double selection | (we tested it on IST: no gain) | memory |
| Hansen 2008, Biometrika; Leacy & Stuart 2014, Stat Med | prognostic score; joint PS + prognostic matching | outcome information in the match improves RMSE | memory / read |

**What this supports:**
- Selecting or weighting covariates by their outcome relevance has theoretical grounds
  (efficiency) and published simulation support.
- Our own result agrees: selection lowers ACIC RMSE by 12% at equal weights.
- **Contribution claim to make carefully:** Model-to-Match already sets distance weights
  from LASSO coefficients, with no search. If we add selection, we must show what the GA
  adds over Model-to-Match's LASSO-coefficient weights, or adopt those weights.

### 5.3 Is the weight search meaningful?
- **Diamond & Sekhon (2013)** [read]:
  - GenMatch's advantage was shown only against PS matching;
  - "no claim that it is generally the best";
  - "unclear how to best measure the degree of covariate balance".
- **Lin, Ding & Han (2023, Econometrica)** [read]:
  - nearest-neighbour matching with Abadie–Imbens bias correction and a diverging number of
    matches M is doubly robust and semiparametrically efficient;
  - this holds for a **fixed Euclidean distance**, with no tuned weights;
  - they assume continuous covariates, while ours are mostly binary.
  - This suggests, but does not prove, that weights matter mainly in finite samples once
    bias correction is used.
- **Our results:**
  - with selection and bias correction, the search lowers ACIC RMSE by about 5%
    (0.213 → 0.202), at a median of about 5,200 evaluations;
  - no detectable gain on IST or IHDP;
  - every cap of 1–20 generations ties the full search on IST and IHDP (the ACIC cap run
    is pending).
- **Framing:** "genetic matching" stays the method family. The open question is whether
  its weights should be searched for or set from the outcome model (Model-to-Match), the
  latter at no communication cost.

### 5.4 Other ways to balance distributions

| Method | What it balances | Federated cost in our design | Checked |
|---|---|---|---|
| **Entropy balancing** (Hainmueller 2012) / **MAIC** (Signorovitch et al. 2010) | exact means (and chosen moments) of controls = treated, max-entropy weights | target = treated moments (shareable); the dual needs Σ e^{λᵀx}·(1, x, xxᵀ) per site per Newton round, about 10–20 rounds; one more for Σ wY | memory (FedECA compares with MAIC: abstract) |
| Stable balancing weights (Zubizarreta 2015) | moment balance within tolerances, minimum-variance weights | a quadratic programme; federated solver needed | memory |
| Cardinality matching (Zubizarreta, Paredes & Rosenbaum 2014) | the largest matched sample meeting balance constraints | integer programme over all controls: hard to federate | memory |
| Covariate-balancing PS (Imai & Ratkovic 2014) | a PS fitted so it balances moments | like a federated GLM: few rounds | memory |
| **Energy balancing weights** (Huling & Mak 2024, J Causal Inference) | the whole joint distribution (energy distance), no tuning | needs pairwise distances between treated and controls, as matching does; privacy similar to matching | abstract |
| MALTS / Model-to-Match | outcome-relevant distance | one outcome fit (sums), then local matching | abstract |

**Why entropy balancing fits our design:**
1. **For the ATT, the balance target is the treated means, which are shareable.**
2. **There is no nearest-neighbour step,** so no cross-site secure comparison is needed.
   That is the step whose distances exposed controls.
3. **It needs a few rounds, not thousands.**
4. **It is the method behind MAIC,** which health-technology assessment uses for
   single-arm trials against external data. Reviewers will know it.

**Risks:**
- **Each Newton round releases weighted covariate sums over the controls.** Their
  disclosure must be measured, as we did for the prognostic sums.
- **Balance is only on the chosen moments;** combined with bias correction it becomes an
  augmented weighting estimator.
- **Extreme weights under poor overlap.**

No federated entropy balancing was found in our search (FedECA is federated IPTW).

---

## 6. Proposed next steps (for discussion, nothing run)
1. **Agree the problem statement and estimand with Prof. Chen and Bret** (Sections 2, 4.2).
2. **Write the benchmark's ADEMP description** and add the federated − centralized
   fidelity metric.
3. **Add two comparators that need no weight search,** on the same pipeline:
   - (a) Model-to-Match weights (distance weights = |LASSO coefficient|);
   - (b) entropy balancing of the controls to the treated means, with and without the
     same bias correction.
4. **Read in full:** FedECA, Model-to-Match, MALTS, Wang–Wu–Chen 2025, Saha & Trippa 2026.
   Add them to `docs/evaluation_metrics.md` with [V] marks.
5. **Keep the pending ACIC capped-search run:** it settles how much of the 5% a short search
   recovers.
6. **Grant alignment (Section 1b):**
   - add a time-to-event estimand (e.g. restricted mean survival time difference, or HR);
   - add a per-site + meta-analysis comparator;
   - add a two-site heterogeneous scenario (K = 2, site effects in Y(0));
   - confirm whether the trial (treated) data are shareable.
