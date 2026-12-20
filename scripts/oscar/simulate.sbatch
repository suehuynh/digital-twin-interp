#!/bin/bash
#SBATCH --job-name=twin-sim
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a5000|l40s|a6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Usage (from the repo root):
#   mkdir -p logs
#   sbatch scripts/oscar/simulate.sbatch configs/models/llama-3.1-8b.yaml configs/replication_summary.yaml
#
# Smoke test first: set n_participants: 5 in the run config and use
#   --partition=gpu-debug --time=00:30:00

set -euo pipefail

MODEL_CFG=${1:?model config path required}
RUN_CFG=${2:?run config path required}

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

# Load HF_TOKEN (and anything else) from .env without echoing it
set -a; source .env; set +a
# Keep the model cache in your data space, not your small home quota
export HF_HOME="${HF_HOME:-$HOME/data/hf_cache}"

nvidia-smi
python -m twin_interp.simulate --model "$MODEL_CFG" --run "$RUN_CFG"
