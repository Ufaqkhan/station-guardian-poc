"""Cosmos-Predict2.5-14B vs the v5 (Wan2.1-VACE) video on three beats, same start frames, same beat text.

Cosmos video2world continues a clip from its last 5 frames and returns 77 frames (those 5 included), with no pose
control and no character reference images. Each test starts 4 frames before a v5 window and covers the same 77
frames as the v5 video, so the two can be compared side by side.

  python scripts/cosmos_compare.py prep    # -> work/cosmos/in/{clip}_cond.mp4, {clip}_v5.mp4, samples.jsonl
  python scripts/cosmos_compare.py page    # -> work/cosmos/compare/{clip}_s{seed}_side.mp4 + sheet.jpg
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "v5"))
import story  # noqa: E402
import story_v5  # noqa: E402

story.BEATS = story_v5.BEATS
import vace_chain  # noqa: E402
from sg_paths import ROOT  # noqa: E402

SRC = os.path.join(ROOT, "work", "v3", "full5", "output_r1", "StoryA_GP02_v5_clean.mp4")   # v5 as reviewed
BASE = os.path.join(ROOT, "work", "cosmos")
CLIPS = [  # name, v5 window start T (Cosmos is conditioned on T-4..T), beats for the prompt, what it tests
    ("walkin", 144, ["A02", "A03"], "no contact: he walks down the platform towards her"),
    ("bench", 648, ["A09"], "seated overlap: he leans right in, she leans away (VACE swapped them here)"),
    ("grab", 880, ["A12"], "standing contact: he steps after her and grabs her forearm"),
]
SEEDS = (1, 2)
N_OUT, N_COND, W, H, FPS = 77, 5, 1280, 720, 16


def read_range(path, a, b):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    out = []
    for _ in range(a, b):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    return out


def write_mp4(frames, path, crf=12):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0, path


def prep():
    d = os.path.join(BASE, "in")
    os.makedirs(d, exist_ok=True)
    lines = []
    for name, t0, beats, _ in CLIPS:
        a = t0 - (N_COND - 1)
        ref = read_range(SRC, a, a + N_OUT)
        assert len(ref) == N_OUT, (name, len(ref))
        write_mp4(ref[:N_COND], os.path.join(d, f"{name}_cond.mp4"))
        write_mp4(ref, os.path.join(d, f"{name}_v5.mp4"))
        prompt, _ = vace_chain.prompt_for(beats, "man2")
        for s in SEEDS:
            lines.append(dict(name=f"{name}_s{s}", inference_type="video2world", input_path=os.path.join(d, f"{name}_cond.mp4"),
                              prompt=prompt, seed=s, num_output_frames=N_OUT))
        print(name, f"T{a}-T{a + N_OUT - 1}", beats)
    lines.sort(key=lambda x: (x["seed"], x["name"]))          # every clip once before any second seed
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    print("wrote", os.path.join(d, "samples.jsonl"), len(lines), "samples")


def find_output(name):
    out = os.path.join(BASE, "out")
    for root, _, files in os.walk(out):
        for fn in files:
            if fn.endswith(".mp4") and fn.startswith(name):
                return os.path.join(root, fn)
    return None


def label(f, text):
    f = f.copy()
    cv2.rectangle(f, (0, 0), (f.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(f, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return f


def page():
    d = os.path.join(BASE, "compare")
    os.makedirs(d, exist_ok=True)
    rows = []
    for name, t0, beats, what in CLIPS:
        a = t0 - (N_COND - 1)
        v5 = read_range(os.path.join(BASE, "in", f"{name}_v5.mp4"), 0, N_OUT)
        for s in SEEDS:
            p = find_output(f"{name}_s{s}")
            if p is None:
                print("missing", name, s)
                continue
            co = read_range(p, 0, N_OUT)
            n = min(len(v5), len(co))
            side = [np.concatenate([label(v5[i], f"v5 (Wan2.1-VACE + pose)  T{a + i}  {(a + i) / FPS:.1f}s"),
                                    label(co[i], f"Cosmos-Predict2.5-14B seed {s}  ({' + '.join(beats)})")], 1)
                    for i in range(n)]
            write_mp4([cv2.resize(x, (1920, 540)) for x in side], os.path.join(d, f"{name}_s{s}_side.mp4"), crf=18)
            picks = [8, 30, 52, n - 1]
            rows.append(np.concatenate([cv2.resize(side[i], (960, 270)) for i in picks], 1))
            print("side by side:", name, s, n, "frames")
    if rows:
        cv2.imwrite(os.path.join(d, "sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", os.path.join(d, "sheet.jpg"))


if __name__ == "__main__":
    {"prep": prep, "page": page}[sys.argv[1]]()
