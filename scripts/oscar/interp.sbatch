#!/bin/bash
#SBATCH --job-name=twin-interp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.11-5e66
source "$HOME/scratch/venvs/interp/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

python "$@"