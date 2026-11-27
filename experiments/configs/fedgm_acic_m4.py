"""Fed-GenMatch with 4 matches with replacement on ACIC 2016, ATT (findings_fedgm G6 ->
G7). All 77 settings x reps 0-19, the datasets of results/feddsm_acic_att (FedDSM) and,
for rep 0, results/gm_acic_att (R GenMatch); rows pair by (scenario, rep).

Bret Nestor's hypothesis: GenMatch's covariate search wins with many / long-tailed
covariates. ACIC has 79 covariates (58 + dummies), n = 4,802. Every arm gives FedGM,
FedMaha (w = 1) and their bias-adjusted versions (FedDSM's least-squares m̂0).
fam_draft_m1 is infeasible where the treated outnumber the controls (error row).

Narval: experiments/slurm/array.sh, one (setting, rep) per task.
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm, fedgm_select

EST = list(fedgm.ESTIMANDS) + list(fedgm.BA_ESTIMANDS)
FIX = dict(sigma="pooled_diag", smd_den="pooled")
DRAFT = dict(sigma="treated_raw", smd_den="matched")
M4 = dict(m=4, reuse=None)

ARMS = {  # config_id: (select, rule, match_x, scores, design, matching)
    "fam_draft_m1": ("none", "min", True, False, DRAFT, {}),   # Bret's draft as is
    "fam_draft_m4": ("none", "min", True, False, DRAFT, M4),   # G6's smallest change
    "fam_fix_m4": ("none", "min", True, False, FIX, M4),       # all X, G4's corrections
    "fam_x_m4": ("none", "min", True, True, FIX, M4),          # all X + FedDSM's two scores
    "fam_s_m4": ("none", "min", False, True, FIX, M4),         # FedDSM's two scores only
    # covariate selection with m = 4 (added 2026-11-21 before submission; compare with
    # fam_fix_m4): outcome-adaptive LASSO, and the one-SE outcome LASSO among controls
    "fam_oal_m4": ("oal", "min", True, False, FIX, M4),
    "fam_out1se_m4": ("outcome", "1se", True, False, FIX, M4),
}

CONFIGS = [multi(name, fedgm_select.estimate_multi, EST, select=sel, rule=rule,
                 match_x=mx, prognostic=sc, ps="logistic" if sc else "none",
                 prog_model="quad", target="ATT", **design, **matching)
           for name, (sel, rule, mx, sc, design, matching) in ARMS.items()]
