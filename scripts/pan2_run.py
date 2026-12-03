"""Run PAN 2 (IFM/PAN2, Diffusers modular pipeline) on the comparison captions (scripts/pan2_prompts.py, assembled
by PAN 2's prompt_tools.py into work/pan2/in/candidate.json): image-to-video from each v5 start frame.

PAN 2's guardrail (Qwen3Guard prompt screen + Q16 frame classifier) is a separate package; this research test runs
without it via the pipeline's documented `disable_safety_checker()` (user's decision, 2026-11-19), the same as the
Cosmos test (--disable-guardrails). Content stays within the project limits: adults, nothing sexual, no weapons.

  python scripts/pan2_run.py [--only grab] [--steps 50] [--seed 1]   (1 GPU; see slurm/pan2.sbatch)
-> work/pan2/out/{name}_s{seed}.mp4 (1248x704, 24 fps) + .json (prompt, settings, timing)
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository
D = os.path.join(ROOT, "work", "pan2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from diffusers import ModularPipeline
    from diffusers.utils import export_to_video

    t0 = time.time()
    import glob                    # load from the local snapshot folder (job 8768: the offline shard lookup by repo id
    from sg_paths import HF_HUB     # failed; the snapshot omits demo assets, so snapshot_download(local_files_only)
    snap = os.environ.get("SG_PAN2_SNAPSHOT") or sorted(glob.glob(       # refuses). SG_PAN2_SNAPSHOT overrides.
        os.path.join(HF_HUB, "models--IFM--PAN2", "snapshots", "*")))[-1]
    print("PAN 2 weights:", snap, flush=True)
    pipe = ModularPipeline.from_pretrained(snap)
    names = [n for n in pipe._component_specs if n != "safety_checker"]
    pipe.load_components(names=names, torch_dtype=torch.bfloat16, pretrained_model_name_or_path=snap)
    missing = [n for n in names if getattr(pipe, n, None) is None]
    assert not missing, f"components not loaded: {missing}"
    pipe.disable_safety_checker()
    pipe.to("cuda")
    print(f"pipeline ready in {time.time() - t0:.0f}s; components {names}", flush=True)

    os.makedirs(os.path.join(D, "out"), exist_ok=True)
    for rec in json.load(open(os.path.join(D, "in", "candidate.json"))):
        name = rec["relative_path"][:-4]
        if a.only and name not in a.only:
            continue
        out = os.path.join(D, "out", f"{name}_s{a.seed}.mp4")
        if os.path.exists(out):
            print("exists", out, flush=True)
            continue
        n = int(round(rec["duration_sec"] * 24)) + 1                  # 4n+1: 5 s -> 121, 10 s -> 241
        n = (n - 1) // 4 * 4 + 1
        ip = rec["image_path"]
        if not os.path.exists(ip):                                   # candidate.json made on another server
            ip = os.path.join(D, "in", os.path.basename(ip))
        img = Image.open(ip).convert("RGB")
        t1 = time.time()
        videos = pipe(prompt=rec["refined_prompt"], negative_prompt=rec["negative_prompt"], image=img,
                      num_frames=n, height=704, width=1248, num_inference_steps=a.steps,
                      generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np", output="videos")
        export_to_video(videos[0], out, fps=24)
        dt = time.time() - t1
        json.dump(dict(name=name, seed=a.seed, steps=a.steps, frames=n, seconds=round(dt), image=ip,
                       guardrail="disabled (disable_safety_checker)", prompt=rec["refined_prompt"]),
                  open(out[:-4] + ".json", "w"), indent=1)
        print(f"wrote {out}: {n} frames in {dt / 60:.1f} min", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
