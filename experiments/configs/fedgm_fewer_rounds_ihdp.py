"""docs/fedgm_fewer_rounds.md (ihdp): the search replaced by a warm-started GA, a one-round
γ grid, or local searches per control site; reps 0-99. Narval:

    sbatch --array=... experiments/slurm/array.sh experiments/configs/fedgm_fewer_rounds_ihdp.py \
        results/fedgm_fewer_rounds_ihdp <rep offset> <scenarios>
"""

from experiments.configs.ihdp_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import fewer_rounds_configs

CONFIGS = fewer_rounds_configs()
