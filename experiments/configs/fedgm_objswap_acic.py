"""docs/fedgm_objective_swap.md (acic): the search objective swapped (max |SMD|, mean
|SMD|, outcome-weighted SMD, binned W1, RFF MMD) and no-search LASSO weights; reps 30-49.
Narval (every arm runs a search):

    sbatch --array=... experiments/slurm/array.sh experiments/configs/fedgm_objswap_acic.py \
        results/fedgm_objswap_acic <rep offset> <scenarios>
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import objswap_configs

CONFIGS = objswap_configs()
