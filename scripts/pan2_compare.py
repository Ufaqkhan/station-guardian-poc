"""Side-by-side of PAN 2 outputs (work/pan2/out, 24 fps) and the v5 r3 video (16 fps) over the same seconds.

  python scripts/pan2_compare.py [--seed 1]
-> work/pan2/compare/{name}_side.mp4 (16 fps, v5 left, PAN 2 right) and sheet.jpg (6 moments per clip)
"""
import argparse
import json
import os
import sys
import subprocess

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository
D = os.path.join(ROOT, "work", "pan2")
V5 = os.path.join(ROOT, "work", "v3", "full5", "output", "StoryA_GP02_v5_clean.mp4")
CLIPS = [("walkin", 144), ("bench", 648), ("grab", 864)]


def read_all(path, size=(960, 540)):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))


def read_range(path, a, n, size=(960, 540)):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    return out


def label(f, t):
    f = f.copy()
    cv2.rectangle(f, (0, 0), (f.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(f, t, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.join(D, "compare"), exist_ok=True)
    rows = []
    for name, t0 in CLIPS:
        p = os.path.join(D, "out", f"{name}_s{a.seed}.mp4")
        if not os.path.exists(p):
            print("missing", p)
            continue
        pan = read_all(p)
        dur = (len(pan) - 1) / 24.0
        n16 = int(dur * 16) + 1
        v5 = read_range(V5, t0, n16)
        side = []
        for k in range(min(n16, len(v5))):
            t = k / 16.0
            j = min(int(round(t * 24)), len(pan) - 1)
            side.append(np.concatenate([label(v5[k], f"v5 r3 (VACE + pose)  {(t0 / 16 + t):.1f}s"),
                                        label(pan[j], f"PAN 2 (29B, image + text)  +{t:.1f}s")], 1))
        out = os.path.join(D, "compare", f"{name}_side.mp4")
        pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                               "1920x540", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                               out], stdin=subprocess.PIPE)
        for f in side:
            pr.stdin.write(f.tobytes())
        pr.stdin.close()
        pr.wait()
        picks = np.linspace(0, len(side) - 1, 6).astype(int)
        rows.append(np.concatenate([cv2.resize(side[i], (960, 270)) for i in picks], 1))
        meta = json.load(open(p[:-4] + ".json"))
        print(f"{name}: {len(side)} frames side by side; PAN 2 took {meta['seconds'] / 60:.1f} min for {meta['frames']}")
    if rows:
        cv2.imwrite(os.path.join(D, "compare", "sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
