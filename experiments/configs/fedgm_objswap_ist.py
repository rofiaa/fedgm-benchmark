"""docs/fedgm_objective_swap.md (ist): the search objective swapped (max |SMD|, mean
|SMD|, outcome-weighted SMD, binned W1, RFF MMD) and no-search LASSO weights; reps 350-449.
Narval (every arm runs a search):

    sbatch --array=... experiments/slurm/array.sh experiments/configs/fedgm_objswap_ist.py \
        results/fedgm_objswap_ist <rep offset> <scenarios>
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import objswap_configs

CONFIGS = objswap_configs()
