#!/bin/bash
# Hybrid (scripts/pan2_hybrid.py): r3 up to frame T0, then the chained PAN 2 clips, composited on the plate, PAN 2 part
# upscaled by SeedVR2, then the clean / CCTV / annotated videos. One GPU (SAM3, then SeedVR2); 250 GB host RAM.
#   v5h (2026-11-19): TAG=hybrid1 CLIPS="grab18b_s2 after18_s1" PREFIX=StoryA_GP02_v5h slurm/submit.sh hybrid
#   v6  (2026-11-20): TAG=hybrid2 T0=288 CLIPS="seat18b_s1 seat2b_s1 grabE_s2 afterG_s1" PREFIX=StoryA_GP02_v6 \
#                     slurm/submit.sh hybrid --time=04:00:00
#SBATCH --job-name=sg_hybrid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh so SG_REPO is passed to the job}"
source "$SG_REPO/config/load_env.sh"
cd "$SG_REPO"
export SG_STORY=v5
TAG="${TAG:-hybrid1}"; PREFIX="${PREFIX:-StoryA_GP02_v5h}"; O="$SG_ROOT/work/v3/$TAG"; S="$SG_REPO/scripts"
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is) tag $TAG clips ${CLIPS:-default}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
H() { "$SG_PY" "$S/pan2_hybrid.py" "$@" --tag "$TAG" 2>&1 | { grep -v -i warn || true; }; }
H frames --clips ${CLIPS:-grab18b_s2 after18_s1} --t0 ${T0:-864}
H sam3
H compose
H sr
H relock
mkdir -p "$O/output"
"$SG_PY" "$S/assemble.py" --master "$O/story_1080.mkv" --chain "${SG_POC_V2:-$SG_ROOT}/chain/chain.json" --out "$O/output" \
  --prefix "$PREFIX" --stills 2.5 12.5 22.5 32.5 42.5 52.5 57.5 62.5 67.5 72.5 77.5 82.5 87.5 2>&1 | grep -v -i warn | tail -2
"$SG_PY" "$S/beatsheet.py" --master "$O/story_1080.mkv" --out "$O/output/${PREFIX}_beat_sheet.jpg" | tail -1
echo "HYBRID_DONE $(date -Is)"
