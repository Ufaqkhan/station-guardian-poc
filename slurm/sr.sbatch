#!/bin/bash
# SeedVR2-7B 720p -> 1080p for a finished v3 composite (TAG, default full1), as its own 1-GPU job with enough host
# RAM (SeedVR2 keeps all upscaled frames in memory when it writes them).  Submit: TAG=full1 slurm/submit.sh sr
#SBATCH --job-name=sg_sr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh so SG_REPO is passed to the job}"
source "$SG_REPO/config/load_env.sh"
cd "$SG_REPO"
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$SG_PY" "$SG_REPO/scripts/vace_compose.py" sr --direct --tag "${TAG:-full1}"
echo "end $(date -Is)"
