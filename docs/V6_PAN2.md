# v6: PAN 2 for 18–90 s (how to run it on another machine)

The v6 video (2026-11-20, `StoryA_GP02_v6_{clean,cctv,annotated}.mp4`) keeps the first 18 s of the v5 r3 video and
replaces 18–90 s with four chained 18 s clips from **PAN 2** (`IFM/PAN2`, 29B, image-to-video). Each clip starts from
the last frame of the one before it. The people are then cut out with SAM3 and placed on the real GP02 plate with the
same cast shadows as r3. The PAN 2 part is upscaled to 1080p by SeedVR2, and the background is re-locked to the plate.

| Story time | Clip | Start frame | What happens |
|---|---|---|---|
| 0–18 s | r3 (v5) | | she waits, he walks in |
| 18–36 s | `seat18b_s1` | r3 frame 288 | he sits beside her; she is wary |
| 36–54 s | `seat2b_s1` | last frame of `seat18b_s1` | he leans in and gestures; she moves her bag |
| 54–72 s | `grabE_s2` | last frame of `seat2b_s1` | he grabs her arm; she pulls away, shoves him off with a flat palm |
| 72–90 s | `afterG_s1` | last frame of `grabE_s2` | he backs off to the bench; she holds her spot, palm out, phones for help |

`records/v6/pan2_clips.json` holds the exact caption (positive and negative), seed and settings of each clip.

## 1. What the other machine needs

Everything in [NEW_SERVER.md](NEW_SERVER.md) steps 1–4 (code, the main and SAM3 environments, SeedVR2, settings),
plus:

| | |
|---|---|
| GPU | one GPU with ~80 GB or more (an H200 was used: ~47 min per 18 s clip at 50 steps, ~47 min for the merge) |
| Host RAM | 250 GB for the merge job (`slurm/hybrid.sbatch`); 200 GB for a PAN 2 job |
| PAN 2 python | set `SG_PAN2_PY` in `config/env.sh`. The v6 clips were made with torch 2.9.1+cu128, transformers 5.12.1, accelerate 1.13.0, imageio 2.37.3 + imageio-ffmpeg 0.6.0, opencv 4.11. The main `sg` environment has the same torch and newer transformers/accelerate; it should work but was not tested with PAN 2 (add `imageio imageio-ffmpeg` if missing) |
| Diffusers 0.43 | an overlay in `$SG_ROOT/work/pan2/pydeps`, put on `PYTHONPATH` by `slurm/pan2.sbatch` only, so the other steps keep their own diffusers |
| PAN 2 weights | `IFM/PAN2` from Hugging Face, ~86 GB, Apache 2.0, not gated |
| Disk | ~5 GB for the v6 data, ~10 GB of temporary files during the merge |

PAN 2's own repository asks for CUDA 13.2. The Diffusers pipeline above runs on CUDA 12.8 and does not need it.

```bash
source config/load_env.sh
# Diffusers 0.43 overlay (skip if the v6 data bundle below already brought work/pan2/pydeps)
"$SG_PAN2_PY" -m pip install --no-deps --target "$SG_ROOT/work/pan2/pydeps" diffusers==0.43.0
# PAN 2 weights into $HF_HOME/hub
"$(dirname "$SG_PAN2_PY")/hf" download IFM/PAN2
# if the weights are elsewhere:  export SG_PAN2_SNAPSHOT=/path/to/models--IFM--PAN2/snapshots/<hash>
```

The PAN 2 safety checker is turned off in `scripts/pan2_run.py` with the pipeline's `disable_safety_checker()`, as
for the Cosmos test. This was a research-test decision on 2026-11-19. The content stays within the project limits:
adults only, nothing sexual, no weapons, no strikes.

## 2. Data from the old server

On the **old** server, from this repository with its `config/env.sh` (it sets `SG_POC_V2`, the folder of the
delivered v2 data, which holds the plate and `chain/chain.json`):

```bash
setup/data_bundle.sh list v6            # what goes in
setup/data_bundle.sh tar  v6 sg_v6.tar  # ~5 GB
```

It contains:

- the base files: plate, SeedVR2 plate, bench mask, opening frame, colour reference, `chain/chain.json`;
- the r3 masters that v6 reuses for 0–18 s: `work/v3/full5/story_720.mkv`, `story_1080.mkv`, `mattes.npz`;
- `work/pan2`:
  - start frames and captions (`in/`);
  - PAN 2's prompt tools (`docs/`);
  - the Diffusers overlay (`pydeps/`);
  - every PAN 2 render with its settings (`out/`);
- the delivered v6 videos (`work/v3/hybrid2/output/`).

On the **new** server:

```bash
source config/load_env.sh
mkdir -p "$SG_ROOT" && tar -xf sg_v6.tar -C "$SG_ROOT"
$SG_PY setup/check_setup.py
```

Leave `SG_POC_V2` unset on the new server: the scripts then read the plate and `chain.json` from `$SG_ROOT`.

## 3. Re-run the v6 merge (no new PAN 2 renders)

With the four picked clips in `work/pan2/out/`, one 1-GPU job rebuilds the three videos:

```bash
TAG=hybrid2 T0=288 CLIPS="seat18b_s1 seat2b_s1 grabE_s2 afterG_s1" PREFIX=StoryA_GP02_v6 \
  slurm/submit.sh hybrid --time=04:00:00
# -> $SG_ROOT/work/v3/hybrid2/output/StoryA_GP02_v6_{clean,cctv,annotated}.mp4 + beat sheet + stills
```

The job runs `scripts/pan2_hybrid.py`:

1. `frames`: resamples 24 to 16 fps with optical-flow midpoints and resizes to 1280x720;
2. `sam3`: person instances;
3. `compose`: mattes, hand rescue and shadows on the plate;
4. `sr`: SeedVR2 1080p;
5. `relock`: re-locks the background to the plate.

It then runs `assemble.py` and `beatsheet.py`.

After checking the result, delete the large temporary files: `work/v3/hybrid2/{sr,pan2_16.mkv,story_720.mkv,story_720_sr_in.mp4}`.
Keep `story_1080.mkv`, `mattes.npz` and `output/`.

## 4. Render PAN 2 clips again (or new ones)

Captions are written by hand in `scripts/pan2_prompts.py` (the `CLIPS` list, one entry per clip, in PAN 2's 7-key
JSON caption format). PAN 2's prompt tools then turn them into `work/pan2/in/candidate.json`, adding the fixed
negative prompt and checking the format:

```bash
source config/load_env.sh; D="$SG_ROOT/work/pan2/in"
[ -e "$D/candidate.json" ] && mv "$D/candidate.json" "$D/candidate_prev.json"   # assemble refuses to overwrite
$SG_PY scripts/pan2_prompts.py
$SG_PY "$SG_ROOT/work/pan2/docs/scripts/prompt_tools.py" assemble \
  --request "$D/request.json" --positive "$D/positive.json" --output "$D/candidate.json"
```

Keep each caption under 1480 tokens (PAN 2's soft limit). Count them with the tokenizer in the PAN 2 snapshot
(`<snapshot>/tokenizer`).

The start frame of a clip is `work/pan2/in/<name>_start.png` (1248x704):

```bash
$SG_PY scripts/pan2_start.py work/pan2/out/grabE_s2.mp4 work/pan2/in/afterG_start.png               # last frame
$SG_PY scripts/pan2_start.py work/v3/full5/story_1080.mkv work/pan2/in/seat18b_start.png --frame 288
```

Render (one clip, one seed per job; output `work/pan2/out/<name>_s<seed>.mp4` + `.json`; an existing output is skipped):

```bash
ONLY=grabE SEED=2 slurm/submit.sh pan2
```

`slurm/submit.sh` runs one `sg_*` job at a time: each new job waits for the earlier ones. Set `SG_ONE_GPU=0` in
`config/env.sh` to let jobs run in parallel on a machine where that is allowed.

### What we learned about PAN 2 captions

- **End each clip calm.** Both people should stand still for the last ~2 s. PAN 2 continues whatever motion the start
  frame shows, so a clip that ends mid-move makes the next one start with a lunge.
- **Use positive wording.** Write "frowning, annoyed" and "empty hands, palms open", never "unsmiling" or "no phone".
  A negation names the thing and makes it appear. For example, the man held up a phone until his hands were
  described as empty.
- **Use positions the camera can see.** Name a landmark ("beside the nearer bench", "lower left beside the yellow
  line") rather than a direction. In GP02, "up the platform" walks a person towards the benches.
- **Keep people apart in the wording.** Write "beside her at arm's length, clear gap", not "from behind", which puts
  him pressed against her.
- **The caption's colour words win over the start frame.** From `seat2b` on, the woman's sweater is "mid-blue"
  (`subj_mid()` in `pan2_prompts.py`) to match the frames.
- **Review every seed.** Make contact sheets and zooms of hands and faces before picking. Seeds differ a lot: for
  example, `grabD_s3` pinned her against the bench, while `grabE_s2` was clean.
