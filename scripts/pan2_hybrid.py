"""Hybrid v5: the v5 r3 video for 0-54 s, PAN 2 for 54-90 s (grab18b then after18, the second started from the first's
last frame), finished exactly like r3: people cut out with SAM3 and put on the real plate with the same geometric
cast shadows, 1080p by SeedVR2, background re-locked to the one upscaled plate.

Frames 0-863 are copied from r3's PATCHED masters (story_720 / story_1080 / mattes, frame-120 drop-out fixed), so only
the PAN 2 part is new work. PAN 2 renders 1248x704 at 24 fps; it is resized to the plate's 1280x720 (measured
registration to the plate after the resize: within 0.3 px over the whole clip) and resampled to 16 fps: every other
16 fps frame falls half-way between two PAN 2 frames and is interpolated with bidirectional DIS optical flow.

  python scripts/pan2_hybrid.py frames  --tag hybrid1 --clips grab18b_s2 after18_s1   # CPU
  python scripts/pan2_hybrid.py sam3    --tag hybrid1                                  # GPU (sam3 env)
  python scripts/pan2_hybrid.py compose --tag hybrid1                                  # CPU, 250 GB job
  python scripts/pan2_hybrid.py sr      --tag hybrid1                                  # GPU (SeedVR2)
  python scripts/pan2_hybrid.py relock  --tag hybrid1
then assemble.py / beatsheet.py with SG_STORY=v5 (slurm/hybrid.sbatch runs sam3 -> assemble in one 1-GPU job).
Outputs in work/v3/<tag>/ (the r3 folder work/v3/full5 is only read).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from assemble import read_frames  # noqa: E402
from compose import RATIO, lit_map, person_alpha, shadows_for_frame, write_ffv1  # noqa: E402
from sg_paths import ROOT, SAM3_PY, SCRIPTS  # noqa: E402
from vace_compose import rescue_matte  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POC = os.environ.get("SG_POC_V2", ROOT)
R3 = os.path.join(ROOT, "work", "v3", "full5")
PAN = os.path.join(ROOT, "work", "pan2", "out")
T0 = 864                      # default first PAN 2 frame on the 16 fps timeline (54 s); --t0 at `frames`, then
                              # read back from pan2_16.json by the later steps
N = 1440
W, H, W1, H1 = 1280, 720, 1920, 1080
SR_PAD = 16                   # SeedVR2 input starts this many r3 frames early (temporal context), dropped after


def od(tag):
    d = os.path.join(ROOT, "work", "v3", tag)
    os.makedirs(d, exist_ok=True)
    return d


def t0_of(d):
    return json.load(open(os.path.join(d, "pan2_16.json")))["t0"]


def read_bgr(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def midpoint(a, b, dis):
    """Frame half-way between a and b (BGR uint8): both warped half a step along DIS flow, then averaged."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    fab, fba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    wa = cv2.remap(a, xx - 0.5 * fab[..., 0], yy - 0.5 * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, xx - 0.5 * fba[..., 0], yy - 0.5 * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return ((wa.astype(np.float32) + wb) * 0.5).round().astype(np.uint8)


def do_frames(a):
    """PAN 2 clips (24 fps, 18 s each, the 2nd starting from the 1st's last frame) -> 576 frames at 16 fps, 1280x720."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out, src = [], []
    for c in a.clips:
        fr = [cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in read_bgr(os.path.join(PAN, c + ".mp4"))]
        n16 = (len(fr) - 1) * 2 // 3                     # 433 frames (18 s) -> 288 (the 289th is the next clip's 1st)
        for k in range(n16):
            t = 1.5 * k
            i = int(t)
            out.append(fr[i] if t == i else midpoint(fr[i], fr[i + 1], dis))
            src.append([c, t])
    assert a.t0 + len(out) == N, (len(out), N - a.t0)
    d = od(a.tag)
    write_ffv1(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in out]), os.path.join(d, "pan2_16.mkv"))
    json.dump(dict(clips=a.clips, t0=a.t0, frames=len(out), source_24fps=src), open(os.path.join(d, "pan2_16.json"), "w"))
    print(f"wrote pan2_16.mkv: {len(out)} frames ({a.clips})", flush=True)


def do_sam3(a):
    d = od(a.tag)
    mkv, out = os.path.join(d, "pan2_16.mkv"), os.path.join(d, "pan2_16_inst.npz")
    if os.path.exists(out):
        print("exists", out)
        return
    subprocess.run(f"cd {SCRIPTS} && {SAM3_PY} {SCRIPTS}/sam3_instances.py --video {mkv} --out {out}", shell=True,
                   check=True)


def plate_yellow(plate_lab):
    """The plate's painted yellow line (and a margin: PAN 2 redraws it a few px off)."""
    m = ((plate_lab[..., 2] > 160) & (plate_lab[..., 0] > 110)).astype(np.uint8)
    return cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0


def rescue_hands(gen, plate_lab, yellow, near, alpha, inst, max_area=2500):
    """Limb pieces SAM3 dropped (hybrid1 run 2: her swinging forearm and fist cut diagonally at 70.5-71.4 s), found
    with a colour model instead of a difference to the plate (PAN 2 redraws the ground - railing shadows a few px off,
    a shifted yellow line - so 'differs from the plate' also catches ground). Per frame: LAB histograms of the matte
    (person) and of a ring of PAN 2's own ground around it; a pixel within 15 px of the matte is kept when its colour
    is 3x more likely under the person model, and only in hand-sized pieces touching the matte, away from the feet."""
    gl = cv2.cvtColor(gen, cv2.COLOR_RGB2LAB)
    q = ((gl[..., 0] >> 4).astype(np.int32) << 8) | ((gl[..., 1] >> 4).astype(np.int32) << 4) | (gl[..., 2] >> 4)
    person = alpha > 0.5
    pu = person.astype(np.uint8)
    cand = (cv2.dilate(pu, np.ones((31, 31), np.uint8)) > 0) & ~person
    ring = (cv2.dilate(pu, np.ones((91, 91), np.uint8)) > 0) & ~(cv2.dilate(pu, np.ones((31, 31), np.uint8)) > 0)
    hp = np.bincount(q[person], minlength=4096).astype(np.float32)
    hb = np.bincount(q[ring], minlength=4096).astype(np.float32)
    hp, hb = hp / max(1.0, hp.sum()) + 1e-4, hb / max(1.0, hb.sum()) + 1e-4
    cand &= (hp[q] / hb[q]) > 3.0
    dl = gl[..., 0].astype(np.float32) - plate_lab[..., 0]
    cand &= dl > -8                                          # never darker than the plate: PAN 2's own cast shadows
    cand &= ~(yellow & (gl[..., 2] > 150))                    # (82 s: bench shadow read as denim); PAN 2's yellow line
    Hh, Ww = alpha.shape
    for k in range(1, int(inst.max()) + 1):
        ys, xs = np.nonzero(inst == k)
        if len(ys) < 400:
            continue
        y0, y1 = ys.min(), ys.max()
        band = int(0.14 * (y1 - y0)) + 6
        cand[max(0, y1 - band):min(Hh, y1 + 25), max(0, xs.min() - 40):min(Ww, xs.max() + 40)] = False
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    touch = cv2.dilate(pu, np.ones((5, 5), np.uint8)) > 0
    keep = np.zeros((Hh, Ww), np.float32)
    for c in range(1, n):
        if 20 <= st[c, cv2.CC_STAT_AREA] <= max_area:
            comp = cc == c
            if (comp & touch).any():
                keep[comp] = 1.0
    if not keep.any():
        return keep
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return np.clip(cv2.GaussianBlur(keep, (0, 0), 1.0), 0, 1)


def do_compose(a):
    d = od(a.tag)
    T0 = t0_of(d)
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    gen = read_frames(os.path.join(d, "pan2_16.mkv"))
    lab = np.load(os.path.join(d, "pan2_16_inst.npz"))["labels"]
    n = len(gen)
    people = lab > 0
    alpha = person_alpha(gen, people)
    plate_lab = cv2.cvtColor(plate, cv2.COLOR_RGB2LAB).astype(np.float32)
    near = np.stack([cv2.dilate(p.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0 for p in people])
    rescued = [0] * n
    yellow = plate_yellow(plate_lab)
    for t in range(n):
        if a.rescue:     # VACE-style rescue: PAN 2 draws the WHOLE frame, so next to the feet it grabbed PAN 2's own
            r = rescue_matte(gen[t], plate_lab, near[t], alpha[t])   # re-drawn ground (hybrid1 run 1) -> off by default
        else:            # hand-sized rescue (SAM3 misses motion-blurred hands: hybrid1 run 2, 71.2 s)
            r = rescue_hands(gen[t], plate_lab, yellow, near[t], alpha[t], lab[t])
        rescued[t] = int((r > 0.5).sum())
        alpha[t] = np.maximum(alpha[t], r)
    lit = lit_map(plate)
    pf = plate.astype(np.float32)
    comp = np.empty_like(gen)
    shadow = np.zeros((n, H, W), np.uint8)
    lost = []
    for t in range(n):
        ims = [lab[t] == k for k in range(1, int(lab[t].max()) + 1) if (lab[t] == k).sum() > 400]
        S, ao = shadows_for_frame(ims, H, W)
        s = np.clip(S * 0.92 + ao * 0.35, 0, 1) * lit
        shadow[t] = (s * 255 + 0.5).astype(np.uint8)
        gain = 1.0 - s[..., None] * (1.0 - RATIO[None, None, :])
        al = alpha[t][..., None]
        comp[t] = (al * gen[t] + (1 - al) * pf * gain).round().clip(0, 255).astype(np.uint8)
        # generated person content the matte drops: near the people, different in COLOUR from the plate or much
        # brighter (PAN 2's own cast shadows only darken and are dropped on purpose), not covered by the matte
        ring = cv2.dilate(people[t].astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        gl = cv2.cvtColor(gen[t], cv2.COLOR_RGB2LAB).astype(np.float32)
        diff = ((np.sqrt(((gl[..., 1:] - plate_lab[..., 1:]) ** 2).sum(-1)) > 15)
                | (gl[..., 0] - plate_lab[..., 0] > 40))
        far = cv2.dilate((alpha[t] > 0.5).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
        lost.append(int((ring & diff & far).sum()))
    # timeline: r3's patched 720p master for 0-863, then the PAN 2 composite
    r3 = read_frames(os.path.join(R3, "story_720.mkv"))
    assert len(r3) == N
    write_ffv1(np.concatenate([r3[:T0], comp]), os.path.join(d, "story_720.mkv"))
    m3 = np.load(os.path.join(R3, "mattes.npz"))
    np.savez_compressed(os.path.join(d, "mattes.npz"),
                        alpha=np.concatenate([m3["alpha"][:T0], (alpha * 255 + 0.5).astype(np.uint8)]),
                        shadow=np.concatenate([m3["shadow"][:T0], shadow]))
    meta = json.load(open(os.path.join(R3, "story_720.mkv.json")))
    meta.update(tag=a.tag, frames=N, pan2=json.load(open(os.path.join(d, "pan2_16.json")))["clips"], pan2_t0=T0,
                lost_px=meta.get("lost_px", [0] * T0)[:T0] + lost, rescued_px=meta.get("rescued_px", [0] * T0)[:T0]
                + rescued)
    meta.pop("source_24fps", None)
    json.dump(meta, open(os.path.join(d, "story_720.mkv.json"), "w"))
    bad = [T0 + i for i in np.nonzero(np.array(lost) > 400)[0].tolist()]
    nper = [int(lab[t].max()) for t in range(n)]
    print(f"{'VACE rescue' if a.rescue else 'hand rescue'}: added in {sum(r > 0 for r in rescued)} frames; people per frame "
          f"min {min(nper)} max {max(nper)}; frames not 2: {[T0 + i for i, k in enumerate(nper) if k != 2][:30]}")
    print(f"wrote story_720.mkv: {N} frames; PAN 2 frames losing generated content (>400 px): {len(bad)}"
          + (f" at {bad[:30]}" if bad else ""), flush=True)
    rows = []
    for t in range(0, n, 48):
        t2 = min(t + 24, n - 1)
        rows.append(np.concatenate([cv2.resize(comp[t2], (640, 360)), cv2.resize(gen[t2], (640, 360))], 1))
    while len(rows) % 3:
        rows.append(np.zeros_like(rows[0]))
    sheet = np.concatenate([np.concatenate(rows[i:i + 3], 1) for i in range(0, len(rows), 3)], 0)
    cv2.imwrite(os.path.join(d, "qa_compose.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def do_sr(a):
    from sr_stage import sr_cmd
    d = od(a.tag)
    T0 = t0_of(d)
    mp4 = os.path.join(d, "story_720_sr_in.mp4")             # frames T0-SR_PAD .. N-1 only
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(d, "story_720.mkv"), "-vf",
                    f"select=gte(n\\,{T0 - SR_PAD})", "-vsync", "0", "-c:v", "libx264", "-crf", "2", "-preset", "slow",
                    "-pix_fmt", "yuv444p", mp4], check=True)
    t0 = time.time()
    subprocess.run(sr_cmd(mp4, os.path.join(d, "sr")), shell=True, check=True)
    print(f"SeedVR2 done in {time.time() - t0:.0f}s", flush=True)


def do_relock(a):
    """1080p: r3's patched story_1080 for 0-863; the PAN 2 part re-locked like vace_compose.relock."""
    d = od(a.tag)
    T0 = t0_of(d)
    srs = sorted(glob.glob(os.path.join(d, "sr", "**", "*.png"), recursive=True))
    assert len(srs) == N - T0 + SR_PAD, (len(srs), N - T0 + SR_PAD)
    srs = srs[SR_PAD:]
    pf = sorted(glob.glob(os.path.join(POC, "work", "plates", "plate_sr", "**", "*.png"), recursive=True))[0]
    plate = cv2.cvtColor(cv2.imread(pf), cv2.COLOR_BGR2RGB)
    if plate.shape[:2] != (H1, W1):
        plate = cv2.resize(plate, (W1, H1), interpolation=cv2.INTER_LANCZOS4)
    plate = plate.astype(np.float32)
    m = np.load(os.path.join(d, "mattes.npz"))
    al, sh = m["alpha"], m["shadow"]
    path = os.path.join(d, "story_1080.mkv")
    wr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W1}x{H1}",
                           "-r", "16", "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", path],
                          stdin=subprocess.PIPE)
    rd = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", os.path.join(R3, "story_1080.mkv"), "-frames:v",
                           str(T0), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    sz = W1 * H1 * 3
    for _ in range(T0):
        buf = rd.stdout.read(sz)
        assert len(buf) == sz
        wr.stdin.write(buf)
    rd.wait()
    for j, k in enumerate(range(T0, N)):
        fr = cv2.cvtColor(cv2.imread(srs[j]), cv2.COLOR_BGR2RGB)
        if fr.shape[:2] != (H1, W1):
            fr = cv2.resize(fr, (W1, H1), interpolation=cv2.INTER_LANCZOS4)
        a0 = cv2.resize(al[k].astype(np.float32) / 255.0, (W1, H1), interpolation=cv2.INTER_LINEAR)
        a1 = np.clip(cv2.GaussianBlur((a0 > 0.5).astype(np.float32), (0, 0), 1.3), 0, 1)
        s = cv2.resize(sh[k].astype(np.float32) / 255.0, (W1, H1), interpolation=cv2.INTER_LINEAR)
        gain = 1.0 - s[..., None] * (1.0 - RATIO[None, None, :])
        o = a1[..., None] * fr.astype(np.float32) + (1 - a1[..., None]) * plate * gain
        wr.stdin.write(o.round().clip(0, 255).astype(np.uint8).tobytes())
    wr.stdin.close()
    wr.wait()
    json.dump(json.load(open(os.path.join(d, "story_720.mkv.json"))), open(path + ".json", "w"))
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["frames", "sam3", "compose", "sr", "relock"])
    ap.add_argument("--tag", default="hybrid1")
    ap.add_argument("--clips", nargs="+", default=["grab18b_s2", "after18_s1"])
    ap.add_argument("--t0", type=int, default=T0, help="frames: first PAN 2 frame on the 16 fps timeline")
    ap.add_argument("--rescue", action="store_true", help="compose: add the VACE-style rescue matte (default off)")
    a = ap.parse_args()
    dict(frames=do_frames, sam3=do_sam3, compose=do_compose, sr=do_sr, relock=do_relock)[a.cmd](a)


if __name__ == "__main__":
    main()
