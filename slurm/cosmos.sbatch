#!/bin/bash
# Cosmos-Predict2.5-14B video2world on the comparison samples (scripts/cosmos_compare.py prep), 1 GPU.
# Runs a clean clone of cosmos-predict2.5 (work/cosmos/cosmos-predict2.5-clean, upstream v1.4.0) with the "cosmos" conda
# env (read-only; torch 2.9.1 + flash-attn 2.8.3: the research repo .venv has torch 2.9 with torch-2.7 extension
# builds and fails to import flash_attn). The clone comes first on PYTHONPATH, so no research-checkout edits are used.
# Guardrails are off for this research test (decided by the user, 2026-11-06).  Submit: slurm/submit.sh cosmos
#SBATCH --job-name=sg_cosmos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh so SG_REPO is passed to the job}"
source "$SG_REPO/config/load_env.sh"
C="$SG_ROOT/work/cosmos/cosmos-predict2.5-clean"
COSMOS_PY="${COSMOS_PY:-${SG_COSMOS_PY:?set SG_COSMOS_PY in config/env.sh}}"
export PYTHONPATH="$C:$C/packages/cosmos-oss:$C/packages/cosmos-cuda:$C/packages/cosmos-gradio"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # job 8102 OOMed on sample 4: 76 GB reserved-but-free
export TORCHINDUCTOR_CACHE_DIR="$SG_ROOT/work/cosmos/cache/inductor" TRITON_CACHE_DIR="$SG_ROOT/work/cosmos/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SG_ROOT/work/cosmos/out"
cd "$C"
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$COSMOS_PY" -c "import cosmos_predict2; print('cosmos_predict2 from', cosmos_predict2.__file__)"
SAMPLES="${COSMOS_SAMPLES:-$SG_ROOT/work/cosmos/in/samples.jsonl}"      # COSMOS_SAMPLES=... slurm/submit.sh cosmos
"$COSMOS_PY" examples/inference.py -i "$SAMPLES" -o "$SG_ROOT/work/cosmos/out" \
  --model 14B/post-trained --disable-guardrails
echo "end $(date -Is)"
