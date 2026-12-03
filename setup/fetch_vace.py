"""Download the Wan2.1-VACE-14B transformer and store it in bf16, one shard at a time (disk-friendly).

The diffusers repo ships the 14B transformer in fp32 (63 GB). Each shard is downloaded to a temporary folder,
converted to bf16, written to weights/wan2.1-vace-14b/transformer/ and the fp32 file deleted, so the peak extra disk
use is one shard. Text encoder, tokenizer and VAE are the same as Wan2.2-I2V-A14B's and are taken from that snapshot.

  $SG_PY setup/fetch_vace.py [--out weights/wan2.1-vace-14b]
"""
import argparse
import json
import os
import shutil
import sys

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import sg_paths  # noqa: E402

REPO = "Wan-AI/Wan2.1-VACE-14B-diffusers"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(sg_paths.REPO, "weights", "wan2.1-vace-14b"))
    a = ap.parse_args()
    files = [s.rfilename for s in HfApi().model_info(REPO).siblings]
    tdir = os.path.join(a.out, "transformer")
    tmp = os.path.join(a.out, "_tmp")
    os.makedirs(tdir, exist_ok=True)
    for f in files:   # small files: configs, index, scheduler, model_index
        if f.endswith((".json", ".txt")) and (f.startswith(("transformer/", "scheduler/")) or "/" not in f):
            p = hf_hub_download(REPO, f, local_dir=a.out)
            print("got", f, flush=True)
    shards = sorted(f for f in files if f.startswith("transformer/") and f.endswith(".safetensors"))
    for f in shards:
        dst = os.path.join(a.out, f)
        if os.path.exists(dst):
            print("have", f, flush=True)
            continue
        p = hf_hub_download(REPO, f, local_dir=tmp)
        sd = load_file(p)
        sd = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in sd.items()}
        save_file(sd, dst + ".part", metadata={"format": "pt"})
        os.replace(dst + ".part", dst)
        os.remove(p)
        print(f"converted {f}: {os.path.getsize(dst) / 1e9:.1f} GB", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    idx = os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.exists(idx):
        j = json.load(open(idx))
        j.setdefault("metadata", {})["total_size"] = sum(
            os.path.getsize(os.path.join(tdir, s)) for s in set(j["weight_map"].values()))
        json.dump(j, open(idx, "w"), indent=1)
    print("done", a.out)


if __name__ == "__main__":
    main()
