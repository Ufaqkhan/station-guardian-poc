"""Repair single-frame matte drop-outs after finish_v3.sh: frames where SAM3 lost a person (the compose step reports them
as "frames losing generated content"), so the plate shows through for one frame.

For each frame t given, the search region is the union of the person matte in frames t-1 and t+1 (dilated); inside it,
pixels where the generated frame t differs from the plate become the new matte. The generated pixels are then pasted
into story_720.mkv and story_1080.mkv (upscaled), and mattes.npz is updated. Originals are kept as *_pre_patch.
Afterwards re-run assemble.py and beatsheet.py (the last two steps of finish_v3.sh).

  python scripts/patch_dropout.py --tag full5 --frames 120
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

from sg_paths import ROOT

POC = os.environ.get("SG_POC_V2", ROOT)                  # where work/plates/plate.png lives (as in vace_compose.py)

H0, W0, H1, W1 = 720, 1280, 1080, 1920


def read_frames(path, idx, w, h):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"select='{sel}'", "-vsync", "0",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return dict(zip(idx, np.frombuffer(r, np.uint8).reshape(-1, h, w, 3)))


def rewrite(path, w, h, patches):
    """Copy an ffv1 video frame by frame, replacing the frames in `patches`; the original is kept as *_pre_patch.mkv."""
    old = path[:-4] + "_pre_patch.mkv"
    if not os.path.exists(old):
        os.replace(path, old)
    rd = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", old, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          stdout=subprocess.PIPE)
    wr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", "16", "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", path + ".tmp.mkv"],
                          stdin=subprocess.PIPE)
    n, size = 0, w * h * 3
    while True:
        buf = rd.stdout.read(size)
        if len(buf) < size:
            break
        wr.stdin.write(patches[n].tobytes() if n in patches else buf)
        n += 1
    wr.stdin.close()
    assert wr.wait() == 0 and rd.wait() == 0, path
    os.replace(path + ".tmp.mkv", path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    a = ap.parse_args()
    od = os.path.join(ROOT, "work", "v3", a.tag)
    gen_path = os.path.join(ROOT, "work", "vace", "chains", a.tag, "stitched", f"{a.tag}_stitched.mkv")
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")),
                         cv2.COLOR_BGR2RGB).astype(np.int16)
    m = dict(np.load(os.path.join(od, "mattes.npz")))
    al = m["alpha"]
    gen = read_frames(gen_path, a.frames, W0, H0)
    c720 = read_frames(os.path.join(od, "story_720.mkv"), a.frames, W0, H0)
    c1080 = read_frames(os.path.join(od, "story_1080.mkv"), a.frames, W1, H1)
    p720, p1080, log = {}, {}, {}
    for t in a.frames:
        region = cv2.dilate(((al[t - 1] > 127) | (al[t + 1] > 127)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        diff = np.abs(gen[t].astype(np.int16) - plate).max(-1) > 35
        new = (region & diff & ~(al[t] > 127)).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        soft = np.clip(cv2.GaussianBlur(new.astype(np.float32), (0, 0), 1.0), 0, 1)
        log[t] = int(new.sum())
        print(f"frame {t}: matte had {(al[t] > 127).sum()} px, neighbours {(al[t - 1] > 127).sum()}/{(al[t + 1] > 127).sum()},"
              f" added {log[t]} px", flush=True)
        a0 = soft[..., None]
        p720[t] = (a0 * gen[t] + (1 - a0) * c720[t]).round().clip(0, 255).astype(np.uint8)
        a1 = cv2.resize(soft, (W1, H1), interpolation=cv2.INTER_LINEAR)[..., None]
        g1 = cv2.resize(gen[t], (W1, H1), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        p1080[t] = (a1 * g1 + (1 - a1) * c1080[t]).round().clip(0, 255).astype(np.uint8)
        al[t] = np.maximum(al[t], (soft * 255 + 0.5).astype(np.uint8))
    np.savez_compressed(os.path.join(od, "mattes.npz"), **m)
    print("720p frames:", rewrite(os.path.join(od, "story_720.mkv"), W0, H0, p720), flush=True)
    print("1080p frames:", rewrite(os.path.join(od, "story_1080.mkv"), W1, H1, p1080), flush=True)
    meta_p = os.path.join(od, "story_1080.mkv.json")
    meta = json.load(open(meta_p))
    meta.setdefault("patched_frames", {}).update({str(k): v for k, v in log.items()})
    json.dump(meta, open(meta_p, "w"))
    for t in a.frames:
        cv2.imwrite(os.path.join(od, f"patch_f{t}.jpg"), cv2.cvtColor(np.concatenate(
            [c720[t], p720[t]], 1)[:240], cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
