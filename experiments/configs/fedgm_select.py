"""Fed-GenMatch with covariate selection and a prognostic score (docs/fedgm_selection.md).

Same datasets as results/fedgm_ablation (IST single_arm, all treated and 50 treated);
its fedgm_treated_raw arm is the baseline, rows pair by (scenario, rep).

    python experiments/run.py experiments/configs/fedgm_select.py --reps 0-99 --jobs 6 \
        --out results/fedgm_select
Part 2 (the corrected objective and normaliser; added after Part 1 started) goes to its
own folder, because a --configs run rewrites each (scenario, rep) file:
    python experiments/run.py experiments/configs/fedgm_select.py --reps 0-99 --jobs 6 \
        --out results/fedgm_select_fix --configs <the PART2 ids>
"""

from experiments.configs.fedgm_ablation import BASE_SEED, SCENARIOS, TARGET  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm, fedgm_select

ARMS = {  # config_id: (select, rule, prognostic)
    "fgs_all_prog": ("none", "min", True),
    "fgs_double_min": ("double", "min", False),
    "fgs_double_min_prog": ("double", "min", True),
    "fgs_double_1se_prog": ("double", "1se", True),
    "fgs_outcome_1se_prog": ("outcome", "1se", True),
}

FIX = dict(sigma="pooled_diag", smd_den="pooled")   # Part 2 (fedgm_selection.md, G4)

CONFIGS = [multi(name, fedgm_select.estimate_multi, list(fedgm.ESTIMANDS), select=s,
                 rule=r, prognostic=p, target=TARGET)
           for name, (s, r, p) in ARMS.items()]
PART2 = [multi(f"{name}_fix", fedgm_select.estimate_multi, list(fedgm.ESTIMANDS), select=s,
               rule=r, prognostic=p, target=TARGET, **FIX)
         for name, (s, r, p) in ARMS.items()] + [
    multi("fgs_fix_all", fedgm.estimate_multi, list(fedgm.ESTIMANDS), target=TARGET, **FIX),
    multi("fgs_den_all", fedgm.estimate_multi, list(fedgm.ESTIMANDS), target=TARGET,
          sigma="treated_raw", smd_den="pooled"),
]
CONFIGS += PART2
PART2_IDS = [c.config_id for c in PART2]
