#!/bin/bash
# Persistent Wan2.1-VACE-14B worker (v3): serves $SG_ROOT/work/queue_vace until idle or work/queue_vace/STOP exists.
# Submit with:  slurm/submit.sh vace [extra sbatch args]
#SBATCH --job-name=sg_vace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh so SG_REPO is passed to the job}"
source "$SG_REPO/config/load_env.sh"
cd "$SG_ROOT"
mkdir -p work/queue_vace
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$SG_PY" "$SG_REPO/scripts/vace_worker.py" --queue "$SG_ROOT/work/queue_vace" --idle_min "${IDLE_MIN:-25}" \
  --max_hours "${MAX_HOURS:-3.75}"
echo "end $(date -Is)"
