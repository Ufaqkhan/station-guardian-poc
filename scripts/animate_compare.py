"""Side-by-side of a v5 segment and its Wan2.2-Animate re-render (slurm/animate.sbatch output).

  python scripts/animate_compare.py --run grab [--seed 1]
-> work/animate/runs/{run}/compare_s{seed}.mp4 (v5 | man pass | both passes, 16 fps) and close_s{seed}.jpg (people
   close-ups at 8 moments; rows = v5, Animate).
"""
import argparse
import os
import sys
import subprocess

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository


def frames(path, n=None, size=(1280, 720)):
    cap, out = cv2.VideoCapture(path), []
    while n is None or len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    return out


def label(f, t):
    f = f.copy()
    cv2.rectangle(f, (0, 0), (f.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(f, t, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    d = os.path.join(ROOT, "work", "animate", "runs", a.run)
    v5 = frames(os.path.join(ROOT, "work", "animate", "runs", f"{a.run}_in.mp4"))
    cols = [("v5 (Wan2.1-VACE)", v5)]
    for name, t in (("man", "Animate: man re-rendered"), ("woman", "Animate: both re-rendered")):
        p = os.path.join(d, f"{name}_out_s{a.seed}.mp4")
        if os.path.exists(p):
            cols.append((t, frames(p)))
    n = min(len(c[1]) for c in cols)
    out = os.path.join(d, f"compare_s{a.seed}.mp4")
    w = 640 * len(cols)
    pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x360",
                           "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out],
                          stdin=subprocess.PIPE)
    for i in range(n):
        row = np.concatenate([label(cv2.resize(c[1][i], (640, 360)), c[0]) for c in cols], 1)
        pr.stdin.write(row.tobytes())
    pr.stdin.close()
    pr.wait()
    # close-ups: a fixed box around both people (from the v5 frame difference to the first-frame-free plate area)
    last = cols[-1][1]
    box = (560, 40, 1040, 520)                              # x0, y0, x1, y1 at 1280x720 (bench area)
    picks = np.linspace(0, n - 1, 8).astype(int)
    rows = []
    for c in (v5, last):
        rows.append(np.concatenate([cv2.resize(c[i][box[1]:box[3], box[0]:box[2]], (300, 300)) for i in picks], 1))
    sheet = np.concatenate(rows, 0)
    for k, i in enumerate(picks):
        cv2.putText(sheet, f"{i / 16:.1f}s", (k * 300 + 6, 22), 0, 0.6, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(d, f"close_s{a.seed}.jpg"), sheet)
    print("wrote", out, "and close-ups;", n, "frames,", len(cols), "columns")


if __name__ == "__main__":
    main()
