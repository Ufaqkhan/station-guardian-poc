#!/bin/bash
# Submit a GPU job with the account / partition / QOS from config/env.sh and logs in $SG_ROOT/logs.
#   slurm/submit.sh wan                      # Wan2.2 worker (default 4 h)
#   slurm/submit.sh wan --time=12:00:00      # extra sbatch arguments are passed through
#   slurm/submit.sh vace                     # Wan2.1-VACE-14B worker (v3 strategy)
#   PLATE_TAG=r1 slurm/submit.sh plate
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config/load_env.sh"
JOB="${1:-wan}"; shift || true
case "$JOB" in
  wan) SCRIPT="$SG_REPO/slurm/wan_worker.sbatch" ;;
  plate) SCRIPT="$SG_REPO/slurm/plate.sbatch" ;;
  vace) SCRIPT="$SG_REPO/slurm/vace_worker.sbatch" ;;
  sr) SCRIPT="$SG_REPO/slurm/sr.sbatch" ;;
  cosmos) SCRIPT="$SG_REPO/slurm/cosmos.sbatch" ;;
  animate) SCRIPT="$SG_REPO/slurm/animate.sbatch" ;;
  pan2) SCRIPT="$SG_REPO/slurm/pan2.sbatch" ;;
  hybrid) SCRIPT="$SG_REPO/slurm/hybrid.sbatch" ;;
  *) echo "unknown job '$JOB' (wan | vace | sr | plate | cosmos | animate | pan2 | hybrid)" >&2; exit 2 ;;
esac
mkdir -p "$SG_ROOT/logs" "$SG_ROOT/work/queue"
ARGS=(--output="$SG_ROOT/logs/%x_%j.out" --export=ALL,SG_REPO="$SG_REPO")
[ -n "${SG_SLURM_ACCOUNT:-}" ] && ARGS+=(--account="$SG_SLURM_ACCOUNT")
[ -n "${SG_SLURM_PARTITION:-}" ] && ARGS+=(--partition="$SG_SLURM_PARTITION")
[ -n "${SG_SLURM_QOS:-}" ] && ARGS+=(--qos="$SG_SLURM_QOS")
# One GPU for this project at a time (SG_ONE_GPU=1, the default; the other GPUs of the original server are for other
# work). Every new sg_* job waits for all of ours already running or queued, so two never run together even when the
# QOS would allow it. SG_ONE_GPU=0 submits without the dependency (jobs may then run in parallel).
if [ "${SG_ONE_GPU:-1}" = 1 ]; then
  PREV=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk '$2 ~ /^sg_/ {print $1}' | paste -sd: -)
  [ -n "$PREV" ] && ARGS+=(--dependency="afterany:$PREV") && echo "waits for sg job(s) $PREV (one GPU at a time)" >&2
fi
sbatch "${ARGS[@]}" "$@" "$SCRIPT"
