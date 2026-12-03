"""Two-person 3D motion from text with InterGen (IJCV 2024; weights CC BY-NC-SA 4.0 = research use only).

  python scripts/intergen_gen.py --prompt "..." --frames 210 --seeds 1 2 3 --out work/motion/grab
-> {out}_s{seed}.npz: joints (frames, 2, 22, 3) in metres, y up, 30 fps (InterHuman / HumanML3D joint order),
   plus {out}_s{seed}.jpg: top and side views of both people every 15 frames, for a first check.
Runs on CPU (about a minute per sample) or GPU. Needs work/motion/InterGen (official code) and
work/motion/pydeps (yacs, openai CLIP) on the path.
"""
import argparse
import os
import sys
from collections import OrderedDict

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository
IG = os.path.join(ROOT, "work", "motion", "InterGen")
sys.path[:0] = [IG, os.path.join(ROOT, "work", "motion", "pydeps")]
CHAIN = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]


def load(device):
    os.chdir(IG)                                           # InterGen reads ./data and ./checkpoints relative paths
    from configs import get_config
    from models import InterGen
    from utils.utils import MotionNormalizer
    cfg = get_config("configs/model.yaml")
    model = InterGen(cfg)
    sd = torch.load(cfg.CHECKPOINT, map_location="cpu")["state_dict"]
    sd = {(k.replace("model.", "", 1) if k.startswith("model.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("loaded; missing", len(missing), "unexpected", len(unexpected), flush=True)
    norm = MotionNormalizer()                              # cwd stays in IG: sampling also reads ./data
    return model.to(device).eval(), norm


@torch.no_grad()
def generate(model, norm, prompt, frames, seed, device):
    from scipy.ndimage import gaussian_filter1d
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch = OrderedDict(motion_lens=torch.full((1, 1), frames, dtype=torch.long, device=device), prompt=prompt,
                        text=[prompt])
    out = model.forward_test(batch)["output"][0]
    both = norm.backward(out.reshape(out.shape[0], 2, -1).cpu().numpy())
    j = both[:, :, :66].reshape(-1, 2, 22, 3)
    return gaussian_filter1d(j, 1, axis=0, mode="nearest")


def sheet(j, path):
    import cv2
    tiles = []
    for t in range(0, len(j), 15):
        for view in ((0, 2), (0, 1)):                      # top view (x, z) and side view (x, y)
            c = np.full((240, 240, 3), 255, np.uint8)
            for p, col in ((0, (200, 120, 0)), (1, (0, 160, 230))):
                q = j[t, p][:, view].copy()
                q[:, 1] *= -1 if view[1] == 1 else 1
                q = (q - j[:, :, 0][:, :, view].mean((0, 1)) * (1, -1 if view[1] == 1 else 1)) * 50 + 120
                for ch in CHAIN:
                    for a, b in zip(ch[:-1], ch[1:]):
                        cv2.line(c, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), col, 2)
            cv2.putText(c, f"{t}{'top' if view[1] == 2 else 'side'}", (4, 16), 0, 0.5, (0, 0, 0), 1)
            tiles.append(c)
    rows = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles) - 7, 8)]
    cv2.imwrite(path, np.concatenate(rows, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--frames", type=int, default=210)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, norm = load(device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for s in a.seeds:
        j = generate(model, norm, a.prompt, a.frames, s, device)
        np.savez(f"{a.out}_s{s}.npz", joints=j.astype(np.float32), prompt=a.prompt, fps=30)
        sheet(j, f"{a.out}_s{s}.jpg")
        print("wrote", f"{a.out}_s{s}.npz", j.shape, flush=True)


if __name__ == "__main__":
    main()
