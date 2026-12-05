"""docs/fedgm_fewer_rounds.md (ist): the search replaced by a warm-started GA, a one-round
γ grid, or local searches per control site; single_arm, single_arm_nt50, reps 350-449. Narval:

    sbatch --array=... experiments/slurm/array.sh experiments/configs/fedgm_fewer_rounds_ist.py \
        results/fedgm_fewer_rounds_ist <rep offset> <scenarios>
"""

from experiments.configs.fedgm_ps_prog import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import fewer_rounds_configs

CONFIGS = fewer_rounds_configs()
