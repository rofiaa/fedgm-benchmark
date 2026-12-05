#!/bin/bash
# One rep of every scenario per array task, for configs that take seconds per dataset:
#   sbatch --job-name=NAME --time=HH:MM:SS --array=0-N experiments/slurm/rep_array.sh \
#       CONFIG OUT REP_OFFSET
#SBATCH --account=def-jhchen
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module load StdEnv/2023 python/3.11 r/4.5.0
source ~/venvs/fedgm/bin/activate
export R_LIBS_USER=~/R/library/4.5

cd ~/fedgm-benchmark
python experiments/run.py "$1" --reps "$(($3 + SLURM_ARRAY_TASK_ID))" --jobs 1 --out "$2"
