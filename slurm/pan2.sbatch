#!/bin/bash
# PAN 2 (IFM/PAN2, 29B, Diffusers modular pipeline) comparison: image-to-video from v5 frames, 1 GPU.
# Diffusers 0.43 overlay in $SG_ROOT/work/pan2/pydeps on the $SG_PAN2_PY python (torch 2.9.1 cu128; the PAN 2 repo's own
# environment needs CUDA 13.2, the cluster driver has 13.0). Guardrail off for this research test (user, 2026-11-19).
#   ONLY="grab bench walkin" STEPS=50 SEED=1 slurm/submit.sh pan2
#SBATCH --job-name=sg_pan2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh}"
source "$SG_REPO/config/load_env.sh"
PY="${SG_PAN2_PY:?set SG_PAN2_PY in config/env.sh (python with torch 2.9 + CUDA 12.8; see docs/V6_PAN2.md)}"
export PYTHONPATH="$SG_ROOT/work/pan2/pydeps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import diffusers, torch; print('diffusers', diffusers.__version__, diffusers.__file__, 'torch', torch.__version__)"
"$PY" "$SG_REPO/scripts/pan2_run.py" --only ${ONLY:-grab bench walkin} --steps "${STEPS:-50}" --seed "${SEED:-1}"
echo "end $(date -Is)"
