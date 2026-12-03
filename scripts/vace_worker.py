"""Persistent Wan2.1-VACE-14B worker (v3 strategy): reference characters + pose control + fixed background.

Same queue protocol as wan_worker.py (atomic claim into running/, then done/ or failed/; STOP file; "cmd" requests run
on this GPU), but its own queue folder (default work/queue_vace) so the two workers never take each other's requests.

Request (one JSON in the queue):
  {"name": "A15_p1_g5_c10_s1", "out_dir": ".../work/vace/runs/p1",
   "inputs": ".../work/vace/inputs/A15_w0.npz",   # control (N,H,W,3) uint8 + mask (N,H,W) uint8, from vace_inputs.py
   "refs": [".../work/characters/man.png", ".../work/characters/woman.png"],
   "prompt": "...", "negative_prompt": "... (optional)", "seed": 1,
   "steps": 30, "guidance": 5.0, "conditioning_scale": 1.0, "shift": 5.0,
   "width": 1280, "height": 720,
   "lora": null | "lightx2v" | "rcm" | path, "lora_scale": 1.0,   # step-distill adapter merged in place (wan_lora.py)
   "sampler": "unipc" | "euler",                                   # euler = flow-match Euler (usual for distilled runs)
   "prev": ".../earlier_clip.mkv", "overlap": 9}   # optional: its last 9 frames become this clip's first 9 (kept, mask 0)
Outputs in out_dir: <name>.mkv (lossless), <name>.mp4, <name>_sheet.jpg, <name>.json (request + timing).
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import time
import traceback

import numpy as np
import torch
from PIL import Image

from sg_paths import REPO
from wan_lora import LoraSwitch
from wan_worker import BASE, contact_sheet, snap, write_video

VACE_DIR = os.path.join(REPO, "weights", "wan2.1-vace-14b")
DEFAULT_NEG = (
    "camera movement, zoom, pan, cut, scene change, text, subtitles, watermark, logo, blurry, deformed hands, extra "
    "fingers, extra limbs, extra people, duplicated people, distorted body, morphing, flicker, cartoon, illustration, "
    "CGI, painting, oversaturated, overexposed, low quality, static frozen people"
)


def load_pipe():
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
    from transformers import AutoTokenizer, UMT5EncoderModel

    t0 = time.time()
    tr = WanVACETransformer3DModel.from_pretrained(os.path.join(VACE_DIR, "transformer"), torch_dtype=torch.bfloat16)
    # text encoder, tokenizer and VAE are identical to Wan2.2-I2V-A14B's (UMT5-XXL, Wan2.1 VAE)
    te = UMT5EncoderModel.from_pretrained(snap(BASE, "text_encoder"), torch_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(snap(BASE, "tokenizer"))
    vae = AutoencoderKLWan.from_pretrained(snap(BASE, "vae"), torch_dtype=torch.float32)
    sch = UniPCMultistepScheduler.from_pretrained(os.path.join(VACE_DIR, "scheduler"))
    pipe = WanVACEPipeline(tokenizer=tok, text_encoder=te, vae=vae, scheduler=sch, transformer=tr).to("cuda")
    pipe._sg_lora = LoraSwitch(pipe.transformer)
    pipe._sg_sched_cfg = dict(sch.config)
    print(f"VACE pipeline ready in {time.time() - t0:.0f}s", flush=True)
    return pipe


def white_bg(path, W, H):
    """Reference image as RGB PIL; RGBA cut-outs are flattened onto white (VACE pads references with white)."""
    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    return im.convert("RGB")


def run_request(pipe, req):
    from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler

    out = req["out_dir"]
    os.makedirs(out, exist_ok=True)
    name = req["name"]
    W, H = req.get("width", 1280), req.get("height", 720)
    d = np.load(req["inputs"])
    ctrl, mask = d["control"], d["mask"]
    n = int(req.get("num_frames", len(ctrl)))
    ctrl, mask = ctrl[:n].copy(), mask[:n].copy()
    k = int(req.get("overlap") or 0)
    if req.get("prev") and k:
        from assemble import read_frames
        prev = read_frames(req["prev"])
        assert len(prev) >= k and prev.shape[1:3] == ctrl.shape[1:3], (prev.shape, ctrl.shape)
        ctrl[:k] = prev[-k:]
        mask[:k] = 0
    video = [Image.fromarray(f).resize((W, H), Image.LANCZOS) for f in ctrl]
    masks = [Image.fromarray(m).resize((W, H), Image.NEAREST) for m in mask]
    refs = [white_bg(p, W, H) for p in req.get("refs", [])] or None
    t_l = time.time()
    merged = pipe._sg_lora.set(req.get("lora"), req.get("lora_scale", 1.0))
    if merged:
        print(f"merged {merged} adapter tensors of {req['lora']} in {time.time() - t_l:.0f}s", flush=True)
    shift = float(req.get("shift", 5.0))
    if req.get("sampler", "unipc") == "euler":
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
    else:
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe._sg_sched_cfg, flow_shift=shift)
    g = torch.Generator("cuda").manual_seed(int(req["seed"]))
    t0 = time.time()
    frames = pipe(video=video, mask=masks, reference_images=refs, prompt=req["prompt"],
                  negative_prompt=req.get("negative_prompt", DEFAULT_NEG),
                  conditioning_scale=float(req.get("conditioning_scale", 1.0)), height=H, width=W, num_frames=n,
                  num_inference_steps=int(req.get("steps", 30)), guidance_scale=float(req.get("guidance", 5.0)),
                  generator=g, output_type="np").frames[0]
    gen_s = time.time() - t0
    u8 = (np.clip(frames, 0, 1) * 255 + 0.5).astype(np.uint8)
    write_video(u8, os.path.join(out, name + ".mkv"), os.path.join(out, name + ".mp4"))
    contact_sheet(u8, os.path.join(out, name + "_sheet.jpg"), idx=tuple(range(0, len(u8), max(1, len(u8) // 8)))[:9])
    req.update(gen_seconds=round(gen_s, 1), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
               frames=int(len(u8)), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    json.dump(req, open(os.path.join(out, name + ".json"), "w"), indent=1)
    print(f"done {name} in {gen_s:.0f}s (peak {req['peak_gpu_gb']} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--idle_min", type=float, default=25)
    ap.add_argument("--max_hours", type=float, default=3.8)
    args = ap.parse_args()
    for sub in ("running", "done", "failed"):
        os.makedirs(os.path.join(args.queue, sub), exist_ok=True)
    pipe = load_pipe()
    tag = f"{socket.gethostname()}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    t_start, t_idle = time.time(), time.time()
    while True:
        if os.path.exists(os.path.join(args.queue, "STOP")):
            print("STOP file found", flush=True)
            break
        if time.time() - t_start > args.max_hours * 3600:
            print("time budget reached", flush=True)
            break
        reqs = sorted(glob.glob(os.path.join(args.queue, "*.json")),
                      key=lambda p: (json.load(open(p)).get("priority", 5), os.path.getmtime(p)))
        claimed = None
        for p in reqs:
            dst = os.path.join(args.queue, "running", f"{tag}__{os.path.basename(p)}")
            try:
                os.rename(p, dst)
                claimed = dst
                break
            except OSError:
                continue
        if claimed is None:
            if time.time() - t_idle > args.idle_min * 60:
                print("idle timeout", flush=True)
                break
            time.sleep(5)
            continue
        req = json.load(open(claimed))
        try:
            if req.get("cmd"):
                t0 = time.time()
                r = subprocess.run(req["cmd"], shell=True, capture_output=True, text=True)
                req.update(returncode=r.returncode, stdout=r.stdout[-3000:], stderr=r.stderr[-3000:],
                           seconds=round(time.time() - t0, 1))
                json.dump(req, open(claimed, "w"), indent=1)
                print(f"cmd {req['name']} rc={r.returncode} in {time.time() - t0:.0f}s", flush=True)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr[-1500:])
            else:
                run_request(pipe, req)
            os.rename(claimed, os.path.join(args.queue, "done", os.path.basename(claimed)))
        except Exception:
            traceback.print_exc()
            req["error"] = traceback.format_exc()[-2000:]
            json.dump(req, open(claimed, "w"), indent=1)
            os.rename(claimed, os.path.join(args.queue, "failed", os.path.basename(claimed)))
        torch.cuda.reset_peak_memory_stats()
        t_idle = time.time()


if __name__ == "__main__":
    main()
