"""IST real-treatment check, ATT: ist_rct.py with every method switched to the ATT (same
data per rep), plus Bret's Fed-GenMatch (ATT only). Truth: the trial's p(x)-weighted
difference in means (SE 0.6 pp).

    python experiments/run.py experiments/configs/ist_rct_att.py --reps 0-99 --jobs 1 \
        --out results/ist_rct_att --configs feddsm_x feddsm_site fed_fedavg fed_nn \
        meta_logistic pooled_logistic flex_ref fedgm_treated_raw
GenMatch (gm_xps) runs on Narval.
"""

from experiments.configs.ist import configs
from experiments.configs.ist_rct import BASE_SEED, scenarios  # noqa: F401
from experiments.harness import multi
from src.estimators import fedgm

TARGET = "ATT"
SCENARIOS = scenarios(TARGET)
CONFIGS = configs(TARGET) + [multi("fedgm_treated_raw", fedgm.estimate_multi,
                                   list(fedgm.ESTIMANDS), sigma="treated_raw", target="ATT")]
