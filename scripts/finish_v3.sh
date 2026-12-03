#!/bin/bash
# v3/v4 finishing of a VACE chain: waits for the chain to complete, then
#   SAM3 person mattes (on the VACE worker) -> composite on the real plate with cast shadows (720p, CPU)
#   -> stop the VACE worker -> SeedVR2-7B 1080p as its own 1-GPU job (slurm/sr.sbatch, 250 GB host RAM: inside the
#   120 GB VACE worker it was OOM-killed) -> background re-lock -> clean / CCTV / annotated videos, stills, beat sheet
#   in work/v3/<tag>/output/ (file prefix = 2nd argument).
#   setsid nohup scripts/finish_v3.sh full2 StoryA_GP02_v4 > logs/finish_full2.log 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config/load_env.sh"
TAG="${1:-full1}"; PREFIX="${2:-StoryA_GP02_v3}"
S="$SG_REPO/scripts"; O="$SG_REPO/work/v3/$TAG"; ST="$SG_REPO/work/vace/chains/$TAG/state.json"; Q="$SG_REPO/work/queue_vace"
cd "$SG_REPO"
echo "waiting for chain $TAG ($(date))"
until "$SG_PY" -c "import json,sys; w=json.load(open('$ST'))['windows']; sys.exit(0 if all(x.get('pick',{}).get('mkv_cc') for x in w) else 1)" 2>/dev/null; do
  sleep 60
done
echo "chain complete ($(date))"
"$SG_PY" "$S/vace_compose.py" sam3 --tag "$TAG"
"$SG_PY" "$S/vace_compose.py" compose --tag "$TAG" 2>&1 | grep -v -i warn
echo "720p master done ($(date))"
touch "$Q/STOP"                                   # free the GPU: the VACE worker exits at its next queue check
while squeue -u "$USER" -h -n sg_vace 2>/dev/null | grep -q .; do sleep 10; done
rm -f "$Q/STOP"
JOB=$(TAG="$TAG" "$SG_REPO/slurm/submit.sh" sr --partition=gpu --qos=normal | awk '{print $NF}')
echo "SeedVR2 job $JOB ($(date))"
sleep 30
while squeue -j "$JOB" -h 2>/dev/null | grep -q .; do sleep 30; done
n=$(find "$O/sr" -name "*.png" | wc -l); echo "SR frames: $n ($(date))"
[ "$n" -eq "$("$SG_PY" -c "import json; print(json.load(open('$O/story_720.mkv.json'))['frames'])")" ] || { echo "SR incomplete"; exit 1; }
"$SG_PY" "$S/vace_compose.py" relock --tag "$TAG"
mkdir -p "$O/output"
"$SG_PY" "$S/assemble.py" --master "$O/story_1080.mkv" --chain "${SG_POC_V2:-$SG_ROOT}/chain/chain.json" --out "$O/output" \
  --prefix "$PREFIX" --stills 2.5 12.5 22.5 32.5 42.5 52.5 62.5 67.5 72.5 77.5 82.5 87.5 2>&1 | grep -v -i warn | tail -2
"$SG_PY" "$S/beatsheet.py" --master "$O/story_1080.mkv" --out "$O/output/${PREFIX}_beat_sheet.jpg" | tail -1
echo "FINISH_DONE ($(date))"
