"""Merge Wan2.1-14B T2V adapters (LightX2V / rCM step-distill, ComfyUI key format) into a loaded diffusers Wan or
Wan-VACE transformer, in place, and undo them again (the original tensors are kept on the CPU).

diffusers' LoRA loader drops the adapters' `diff` / `diff_b` tensors (norm, bias and patch-embedding offsets), so the
merge is done by hand, like merged_transformer() in wan_worker.py:
  X.lora_down/up -> X.weight += (alpha / rank) * up @ down     (no alpha key -> scale 1)
  X.diff_b       -> X.bias   += ;   X.diff -> X.weight +=
Original Wan key names are mapped to diffusers names with diffusers' own converter. The VACE blocks (vace_blocks.*)
are not in a T2V adapter and stay untouched.

  python scripts/wan_lora.py lightx2v      # dry run: check every adapter tensor maps onto the VACE transformer
"""
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from sg_paths import REPO  # noqa: E402

LORAS = {
    "lightx2v": os.path.join(REPO, "weights", "loras", "Lightx2v",
                             "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors"),
    "rcm": os.path.join(REPO, "weights", "loras", "LoRAs", "rCM",
                        "Wan_2_1_T2V_14B_720p_rCM_lora_average_rank_94_bf16.safetensors"),
}


def resolve(name):
    return LORAS.get(name, name)


def _to_diffusers(key):
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    return next(iter(convert_wan_transformer_to_diffusers({key: 0})))


def adapter_targets(path):
    """[(diffusers param name, kind, adapter keys)] for every tensor group in the adapter file."""
    with safe_open(path, "pt") as f:
        keys = [k for k in f.keys()]
    strip = lambda k: k.replace("diffusion_model.", "", 1)  # noqa: E731
    out = []
    for k in keys:
        s = strip(k)
        if s.endswith(".lora_down.weight"):
            base = k[: -len(".lora_down.weight")]
            out.append((_to_diffusers(s[: -len(".lora_down.weight")] + ".weight"), "lora",
                        (k, base + ".lora_up.weight", base + ".alpha")))
        elif s.endswith(".diff_b"):
            out.append((_to_diffusers(s[: -len(".diff_b")] + ".bias"), "add", (k,)))
        elif s.endswith(".diff"):
            out.append((_to_diffusers(s[: -len(".diff")] + ".weight"), "add", (k,)))
        elif s.endswith(".lora_up.weight") or s.endswith(".alpha"):
            continue
        else:
            raise KeyError(f"unhandled adapter key {k}")
    return out


class LoraSwitch:
    """Keeps one transformer and switches it between base weights and base + one adapter."""

    def __init__(self, model):
        self.model = model
        self.params = dict(model.named_parameters())
        self.saved = {}          # param name -> original tensor (CPU)
        self.current = None      # (path, scale) or None

    def restore(self):
        with torch.no_grad():
            for n, t in self.saved.items():
                self.params[n].data.copy_(t.to(self.params[n].device))
        self.current = None

    def set(self, name, scale=1.0):
        path = resolve(name) if name else None
        want = (path, float(scale)) if path else None
        if want == self.current:
            return 0
        if self.current is not None:
            self.restore()
        if want is None:
            return 0
        n = 0
        with safe_open(path, "pt") as f, torch.no_grad():
            have = set(f.keys())
            for tgt, kind, ks in adapter_targets(path):
                p = self.params.get(tgt)
                if p is None:
                    raise KeyError(f"adapter target {tgt} not in the model")
                if tgt not in self.saved:
                    self.saved[tgt] = p.detach().to("cpu", copy=True)
                dev = p.device
                if kind == "lora":
                    down = f.get_tensor(ks[0]).to(dev, torch.float32)
                    up = f.get_tensor(ks[1]).to(dev, torch.float32)
                    alpha = f.get_tensor(ks[2]).item() if ks[2] in have else down.shape[0]
                    d = (up @ down) * (alpha / down.shape[0])
                else:
                    d = f.get_tensor(ks[0]).to(dev, torch.float32)
                p.data.copy_((p.data.float() + scale * d.reshape(p.shape)).to(p.dtype))
                n += 1
        self.current = want
        return n


def dry_run(name):
    """Check names and shapes against the VACE transformer files without loading the model."""
    path = resolve(name)
    tdir = os.path.join(REPO, "weights", "wan2.1-vace-14b", "transformer")
    idx = json.load(open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    shapes = {}
    for shard in set(idx.values()):
        with safe_open(os.path.join(tdir, shard), "pt") as f:
            for k in f.keys():
                shapes[k] = tuple(f.get_slice(k).get_shape())
    bad = 0
    with safe_open(path, "pt") as f:
        for tgt, kind, ks in adapter_targets(path):
            if tgt not in shapes:
                print("MISSING", tgt, ks[0])
                bad += 1
                continue
            if kind == "lora":
                r, i = f.get_slice(ks[0]).get_shape()
                o = f.get_slice(ks[1]).get_shape()[0]
                got = (o, i)
            else:
                got = tuple(f.get_slice(ks[0]).get_shape())
            want = shapes[tgt]
            if int(torch.tensor(got).prod()) != int(torch.tensor(want).prod()):
                print("SHAPE", tgt, got, want)
                bad += 1
    n = len(adapter_targets(path))
    print(f"{os.path.basename(path)}: {n} targets, {bad} problems")
    return bad


if __name__ == "__main__":
    sys.exit(dry_run(sys.argv[1] if len(sys.argv) > 1 else "lightx2v") > 0)
