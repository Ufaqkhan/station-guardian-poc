"""v3 finishing: the chain's picked VACE windows -> people over the real plate with cast shadows -> 1080p.

  python scripts/vace_compose.py sam3    --tag full1   # SAM3 person instances (+ handbag) per picked window (VACE GPU)
  python scripts/vace_compose.py compose --tag full1   # 720p master + per-frame mattes, QA sheet
  python scripts/vace_compose.py sr      --tag full1   # SeedVR2-7B 720p -> 1080p on the VACE worker
  python scripts/vace_compose.py relock  --tag full1   # 1080p master: upscaled people over ONE upscaled plate
Outputs in work/v3/<tag>/: story_720.mkv (+.json), mattes.npz, story_1080.mkv (+.json), qa_*.jpg.

Composite (same model as compose.py, which made the delivered PoC): every pixel that is not a person is the real
plate, so the platform is pixel-exact and static; each person casts a geometric shadow along the sun direction
measured on the plate; VACE's own background and shadows inside its mask are dropped. The timeline is window 0 in
full, then every next window crossfaded in over the overlap frames it shares with the previous one (vace_join.py). Frames where the matte loses generated
content (a person SAM3 missed) are listed in the QA output.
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
from compose import RATIO, lit_map, person_alpha, shadows_for_frame  # noqa: E402
from sg_paths import ROOT, SAM3_PY, SCRIPTS  # noqa: E402

POC = os.environ.get("SG_POC_V2", ROOT)
QUEUE = os.path.join(ROOT, "work", "queue_vace")
W1, H1 = 1920, 1080


def chain_state(tag, partial=False):
    """Chain state; with partial=True only the leading windows that already have a pick (for early tests)."""
    st = json.load(open(os.path.join(ROOT, "work", "vace", "chains", tag, "state.json")))
    if partial:
        n = next((i for i, w in enumerate(st["windows"]) if not w.get("pick")), len(st["windows"]))
        st["windows"] = st["windows"][:n]
    else:
        assert all(w.get("pick") for w in st["windows"]), "chain not finished (use --partial for a test)"
    return st


def out_dir(tag):
    d = os.path.join(ROOT, "work", "v3", tag)
    os.makedirs(d, exist_ok=True)
    return d


def queue_cmd(name, cmd, priority=0):
    n = f"{name}_{int(time.time())}"
    p = os.path.join(QUEUE, n + ".json")
    json.dump(dict(name=n, cmd=cmd, priority=priority), open(p + ".tmp", "w"))
    os.rename(p + ".tmp", p)
    return n


def wait(names):
    left = set(names)
    while left:
        for sub in ("done", "failed"):
            for p in os.listdir(os.path.join(QUEUE, sub)):
                for n in list(left):
                    if p.endswith(f"__{n}.json"):
                        d = json.load(open(os.path.join(QUEUE, sub, p)))
                        if sub == "failed" or d.get("returncode"):
                            raise RuntimeError(f"{n}: " + d.get("stderr", d.get("error", ""))[-1500:])
                        left.discard(n)
                        print("done", n, flush=True)
        time.sleep(10)


def do_sam3(a):
    jobs = []
    for w in chain_state(a.tag, a.partial)["windows"]:
        mkv = w["pick"].get("mkv_cc", w["pick"]["mkv"])
        out = mkv[:-4] + "_inst.npz"
        if os.path.exists(out):
            continue
        cmd = f"cd {SCRIPTS} && {SAM3_PY} {SCRIPTS}/sam3_instances.py --video {mkv} --out {out}"
        jobs.append(queue_cmd(f"sam3_{a.tag}_w{w['i']:02d}", cmd))
    print("queued", len(jobs), "SAM3 jobs", flush=True)
    wait(jobs)


def timeline(tag, partial=False):
    """[(window, frame index in its pick)] for the 1440 timeline frames."""
    seq = []
    for w in chain_state(tag, partial)["windows"]:
        k = 0 if w["i"] == 0 else w["overlap"]
        seq += [(w["i"], f) for f in range(k, 81)]
    return seq


def rescue_matte(gen, plate_lab, vmask, alpha, min_area=30):
    """Generated person pixels SAM3 missed (legs or an arm at the frame edge): inside VACE's mask, different in COLOUR
    from the plate (shadows only darken, so they stay out) or much brighter, in regions that touch the frame border or
    the SAM3 matte. Returns a soft matte (float32)."""
    lab = cv2.cvtColor(gen, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.sqrt(((lab[..., 1:] - plate_lab[..., 1:]) ** 2).sum(-1))
    bright = lab[..., 0] - plate_lab[..., 0]
    core = cv2.erode(vmask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    cand = (core & ((chroma > 12) | (bright > 25))).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, cc, stt, _ = cv2.connectedComponentsWithStats(cand, 8)
    near = cv2.dilate((alpha > 0.5).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    H, W = cand.shape
    edge = np.zeros((H, W), bool)
    edge[:3], edge[-3:], edge[:, :3], edge[:, -3:] = True, True, True, True
    keep = np.zeros((H, W), np.float32)
    for k in range(1, n):
        if stt[k, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = cc == k
        if (comp & edge).any() or (comp & near).any():
            keep[comp & ~(alpha > 0.5)] = 1.0
    if not keep.any():
        return keep
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    return np.clip(cv2.GaussianBlur(keep, (0, 0), 1.0), 0, 1)


def do_compose(a):
    st = chain_state(a.tag, a.partial)
    st["windows"] = [w for w in st["windows"] if os.path.exists(w["pick"].get("mkv_cc", w["pick"]["mkv"])[:-4] + "_inst.npz")]
    od = out_dir(a.tag + ("_partial" if a.partial else ""))
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    H, W = plate.shape[:2]
    from vace_join import render, stitch_map
    ws = st["windows"]
    smap = stitch_map([0] + [w["overlap"] for w in ws[1:]])     # crossfade over each overlap (see vace_join.py)
    gens, labs, vmask = {}, {}, {}
    for w in st["windows"]:
        mkv = w["pick"].get("mkv_cc", w["pick"]["mkv"])
        gens[w["i"]] = read_frames(mkv)
        labs[w["i"]] = np.load(mkv[:-4] + "_inst.npz")["labels"]
        req = json.load(open(mkv[:-4] + ".json"))
        vmask[w["i"]] = np.load(req["inputs"])["mask"] > 127
    n = len(smap)
    gen = render(smap, [gens[w["i"]] for w in ws])
    dom = [max(src, key=lambda x: x[2]) for src in smap]          # instance ids (shadows) from the dominant source
    lab = np.stack([labs[c][f] for c, f, _ in dom])
    vm = np.stack([np.any([vmask[c][f] for c, f, _ in src], 0) for src in smap])
    people = np.stack([np.any([labs[c][f] > 0 for c, f, _ in src], 0) for src in smap])
    alpha = person_alpha(gen, people)
    plate_lab = cv2.cvtColor(plate, cv2.COLOR_RGB2LAB).astype(np.float32)
    rescued = []
    for t in range(n):
        r = rescue_matte(gen[t], plate_lab, vm[t], alpha[t])
        rescued.append(int((r > 0.5).sum()))
        alpha[t] = np.maximum(alpha[t], r)
    lit = lit_map(plate)
    pf = plate.astype(np.float32)
    out = np.empty_like(gen)
    shadow = np.zeros((n, H, W), np.uint8)
    lost = []
    for t in range(n):
        ims = [lab[t] == k for k in range(1, int(lab[t].max()) + 1) if (lab[t] == k).sum() > 400]
        S, ao = shadows_for_frame(ims, H, W)
        s = np.clip(S * 0.92 + ao * 0.35, 0, 1) * lit
        shadow[t] = (s * 255 + 0.5).astype(np.uint8)
        gain = 1.0 - s[..., None] * (1.0 - RATIO[None, None, :])
        al = alpha[t][..., None]
        out[t] = (al * gen[t] + (1 - al) * pf * gain).round().clip(0, 255).astype(np.uint8)
        # generated content the matte drops: inside VACE's mask, far from the plate, not covered by a person
        core = cv2.erode(vm[t].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        diff = np.abs(gen[t].astype(np.int16) - plate.astype(np.int16)).max(-1) > 60
        far = cv2.dilate((alpha[t] > 0.5).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
        lost.append(int((core & diff & far).sum()))
    master = os.path.join(od, "story_720.mkv")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", "16", "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", master],
                   input=np.ascontiguousarray(out).tobytes(), check=True)
    np.savez_compressed(os.path.join(od, "mattes.npz"), alpha=(alpha * 255 + 0.5).astype(np.uint8), shadow=shadow)
    beats = [b["id"] for b in __import__("story").BEATS]
    json.dump(dict(beats=beats, frames=n, tag=a.tag, lost_px=lost, rescued_px=rescued), open(master + ".json", "w"))
    lost = np.array(lost)
    bad = np.nonzero(lost > 400)[0]
    print(f"rescue matte added in {sum(r > 0 for r in rescued)} frames (max {max(rescued)} px)", flush=True)
    print(f"wrote {master}: {n} frames; frames losing generated content (>400 px): {len(bad)}"
          + (f" at {bad[:20].tolist()}" if len(bad) else ""), flush=True)
    # QA sheet: one frame per beat, composite | generated
    rows = []
    for b in range(0, n, 80):
        t = min(b + 40, n - 1)
        rows.append(np.concatenate([cv2.resize(out[t], (640, 360)), cv2.resize(gen[t], (640, 360))], 1))
    while len(rows) % 3:
        rows.append(np.zeros_like(rows[0]))
    sheet = np.concatenate([np.concatenate(rows[i:i + 3], 1) for i in range(0, len(rows), 3)], 0)
    cv2.imwrite(os.path.join(od, "qa_compose.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def do_sr(a):
    """SeedVR2-7B 720p -> 1080p. --direct runs it in this process (inside a GPU job with enough host RAM: SeedVR2
    holds all 1440 upscaled frames at the end and was OOM-killed inside the 120 GB VACE worker); otherwise it is
    queued as a command on the VACE worker."""
    from sr_stage import sr_cmd
    od = out_dir(a.tag)
    mp4 = os.path.join(od, "story_720_sr_in.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(od, "story_720.mkv"), "-c:v", "libx264",
                    "-crf", "2", "-preset", "slow", "-pix_fmt", "yuv444p", mp4], check=True)
    if a.direct:
        t0 = time.time()
        subprocess.run(sr_cmd(mp4, os.path.join(od, "sr")), shell=True, check=True)
        print(f"SeedVR2 done in {time.time() - t0:.0f}s", flush=True)
    else:
        wait([queue_cmd(f"sr_{a.tag}", sr_cmd(mp4, os.path.join(od, "sr")), priority=0)])


def do_relock(a):
    od = out_dir(a.tag)
    meta = json.load(open(os.path.join(od, "story_720.mkv.json")))
    n = meta["frames"]
    srs = sorted(glob.glob(os.path.join(od, "sr", "**", "*.png"), recursive=True))
    assert len(srs) == n, (len(srs), n)
    pf = sorted(glob.glob(os.path.join(POC, "work", "plates", "plate_sr", "**", "*.png"), recursive=True))[0]
    plate = cv2.cvtColor(cv2.imread(pf), cv2.COLOR_BGR2RGB)
    if plate.shape[:2] != (H1, W1):
        plate = cv2.resize(plate, (W1, H1), interpolation=cv2.INTER_LANCZOS4)
    plate = plate.astype(np.float32)
    m = np.load(os.path.join(od, "mattes.npz"))
    al, sh = m["alpha"], m["shadow"]
    path = os.path.join(od, "story_1080.mkv")
    wr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W1}x{H1}",
                           "-r", "16", "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", path],
                          stdin=subprocess.PIPE)
    for k in range(n):
        fr = cv2.cvtColor(cv2.imread(srs[k]), cv2.COLOR_BGR2RGB)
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
    json.dump(meta, open(path + ".json", "w"))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sam3", "compose", "sr", "relock"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--partial", action="store_true", help="only the windows finished so far (test run)")
    ap.add_argument("--direct", action="store_true", help="sr: run SeedVR2 in this process (GPU job), not via the queue")
    a = ap.parse_args()
    dict(sam3=do_sam3, compose=do_compose, sr=do_sr, relock=do_relock)[a.cmd](a)


if __name__ == "__main__":
    main()
