"""Fewer rounds and other balance objectives on the 2x2 tail data (docs/fedgm_tail2x2.md, follow-up 2; design
fixed 2026-12-06, before the run). Narval (pairs with the rows of tail2x2.py and tail2x2_cap.py).

Same datasets and dataset seeds as tail2x2.py. Arms (outcome LASSO, 4 matches with replacement, binned_t
correction, ATT):
  rd_cold  the cold full search with max |SMD| (must reproduce tx_cold's FedGM), and from the same logged search
           the best weights after G = 1, 2, 5, 10, 20 generations (capped searches, G14; "Gen01" ... "Gen20")
  rd_site  site-local searches: each control site runs the cold search on all treated vs its own controls, the
           proposals are scored globally in one round, the best kept (FedSite, G17)
  rd_w1    the cold full search with binned Wasserstein-1 as the balance objective (G15)
  rd_mmd   the cold full search with MMD (random Fourier features) as the balance objective (G15)
Reading rule, per cell, paired squared errors: z against the max |SMD| full search and against no search (FedLW,
tail2x2.py). A fewer-round arm "keeps the gain" in a cell if it is not worse than the full search (z < 2) and
recovers >= 75% of the FedLW-to-full-search RMSE gap; report the smallest G that does so per cell. An objective
is better if z < -2 against max |SMD| in a Pareto cell without z > 2 in any cell. Rounds reported with each arm.
"""

from experiments.configs.prog_e2e_common import FIX, same_seed
from experiments.configs.tail2x2 import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm_select

GENS = {f"Gen{g:02d}": ("gen", g, None) for g in (1, 2, 5, 10, 20)}
SEL = dict(select="outcome", rule="1se", prognostic=False, empty="all", ba_models=("binned_t",), target="ATT",
           **FIX)
f = same_seed(fedgm_select.estimate_multi)
CONFIGS = [multi("rd_cold", f, ["FedGM", *GENS], stop_rules=GENS, **SEL),
           multi("rd_site", f, ["FedSite"], site_search=True, **SEL),
           multi("rd_w1", f, ["FedGM"], objective="w1_binned", **SEL),
           multi("rd_mmd", f, ["FedGM"], objective="mmd_rff", **SEL)]
