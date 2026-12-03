#!/bin/bash
# Wan2.2-Animate-14B "identity lock" test: re-render both people of a v5 segment from their reference images,
# keeping v5's motion and staging. Replacement mode with the relighting LoRA, one person per pass (man, then the
# woman on top of the man pass), inputs from scripts/animate_prep.py. 1 GPU.
#   RUN=grab T0=864 N=160 SEED=1 [PROTECT=1] slurm/submit.sh animate   (input clip: work/animate/runs/$RUN_in.mp4;
#   PROTECT=1 keeps the other person out of the repaint mask, for contact)
#SBATCH --job-name=sg_animate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SG_REPO:?submit with slurm/submit.sh}" "${RUN:?}" "${T0:?}" "${N:?}"
source "$SG_REPO/config/load_env.sh"
A="$SG_ROOT/work/animate"; R="$A/runs/$RUN"; SEED="${SEED:-1}"; REFERT="${REFERT:-5}"
PY="${SG_COSMOS_PY:?set SG_COSMOS_PY in config/env.sh}"
CK=$HF_HOME/hub/models--Wan-AI--Wan2.2-Animate-14B/snapshots/cb93a225fbaf1ca100f54e79da8f994995b689b3
export PYTHONPATH="$A/pydeps:$A/sam2src:$A/wan22" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$R"
echo "host $(hostname) job ${SLURM_JOB_ID:-local} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
IN="$A/runs/${RUN}_in.mp4"
for ROLE in ${ROLES:-man woman}; do
  REF="$SG_ROOT/work/characters/$([ $ROLE = man ] && echo man2 || echo woman).png"
  "$PY" "$SG_REPO/scripts/animate_prep.py" --video "$IN" --t0 "$T0" --n "$N" --role $ROLE --ref "$REF" \
     --out "$R/${ROLE}_prep" ${PROTECT:+--protect-other} 2>&1 | grep -v -i warn
  cd "$A/wan22"
  "$PY" generate.py --task animate-14B --ckpt_dir "$CK" --src_root_path "$R/${ROLE}_prep" --refert_num "$REFERT" \
     --replace_flag --use_relighting_lora --base_seed "$SEED" --offload_model False --save_file "$R/${ROLE}_out_s$SEED.mp4"
  echo "$ROLE pass done $(date -Is)"
  IN="$R/${ROLE}_out_s$SEED.mp4"
done
echo "end $(date -Is)"
