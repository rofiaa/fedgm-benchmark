"""Fed-GenMatch with FedDSM's matching step: 4 matches per treated with replacement, and
bias adjustment by FedDSM's least-squares m̂0 (docs/fedgm_match_step.md, fixed
2026-11-21 before the run). Same datasets as results/fedgm_ps_prog (reps 100-299), whose
draft, FedDSM and centre rows are the references (paired by scenario, rep).

    python experiments/run.py experiments/configs/fedgm_match_step.py --reps 100-299 \
        --jobs 6 --out results/fedgm_match_step
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS, TARGET  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm, fedgm_select

EST = list(fedgm.ESTIMANDS) + list(fedgm.BA_ESTIMANDS)
FIX = dict(sigma="pooled_diag", smd_den="pooled")
DRAFT = dict(sigma="treated_raw", smd_den="matched")
M4 = dict(m=4, reuse=None)          # 4 nearest controls per treated, with replacement

ARMS = {  # config_id: (match_x, scores, design, matching)
    "fpm_s_m1": (False, True, FIX, {}),       # the two scores only, 1:1 without replacement
    "fpm_s_m4": (False, True, FIX, M4),       # the two scores only, FedDSM's matching step
    "fpm_x_m1": (True, True, FIX, {}),        # 31 X + the two scores (G5's centre)
    "fpm_x_m4": (True, True, FIX, M4),
    "fpm_draft_m1": (True, False, DRAFT, {}),  # Bret's draft (31 X, S_t, eq. 11) + BA
    "fpm_draft_m4": (True, False, DRAFT, M4),
}

CONFIGS = [multi(name, fedgm_select.estimate_multi, EST, select="none", match_x=mx,
                 prognostic=sc, ps="logistic" if sc else "none", prog_model="quad",
                 target=TARGET, **design, **matching)
           for name, (mx, sc, design, matching) in ARMS.items()]
