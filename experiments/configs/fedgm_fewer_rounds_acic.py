"""docs/fedgm_fewer_rounds.md (acic): the search replaced by a warm-started GA, a one-round
γ grid, or local searches per control site; reps 30-49. Narval:

    sbatch --array=... experiments/slurm/array.sh experiments/configs/fedgm_fewer_rounds_acic.py \
        results/fedgm_fewer_rounds_acic <rep offset> <scenarios>
"""

from experiments.configs.feddsm_acic_att import BASE_SEED, SCENARIOS  # noqa: F401
from experiments.configs.prog_e2e_common import fewer_rounds_configs

CONFIGS = fewer_rounds_configs()
