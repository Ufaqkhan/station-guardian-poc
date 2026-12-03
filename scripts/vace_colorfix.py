"""Keep the characters' clothing colours stable along the VACE chain (v3 version of colorfix.py).

Chained windows drift: every window starts from the previous window's last frames, and each pass pushes colour a
little (his mustard sweater turns lemon, her pale-blue sweater turns sky blue). Fix, as in the PoC: SAM3 segments
each garment in every frame of a picked window (sam3_garments.py, VACE worker GPU); each garment's median Lab is
compared with its reference from the early windows; 75 % of the a*/b* difference (and a little of L) is added back
inside that garment's own soft mask, smoothed over time. The corrected window (<pick>_cc.mkv) seeds the next
window, so drift cannot compound, and is what the final composite uses.

  python scripts/vace_colorfix.py trend  --tag full1           # garment colours per window (3 frames each)
  python scripts/vace_colorfix.py window --tag full1 --i 7     # correct one window -> <pick>_cc.mkv (+ .json)
"""
import argparse
import json
import os
import shlex
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from assemble import read_frames  # noqa: E402
from sg_paths import ROOT, SAM3_PY, SCRIPTS  # noqa: E402
from wan_worker import write_video  # noqa: E402

GARMENTS = ["yellow sweater", "light blue sweater", "black skirt", "jeans"]
# reference windows/frames per garment (before any drift): her clothes while seated alone, his from the walk-in
# beside the bench (window 3) and the first seated window (5)
REF = {"light blue sweater": [(1, [20, 40, 60]), (2, [20, 40, 60]), (3, [20, 40, 60])],
       "black skirt": [(1, [20, 40, 60]), (2, [20, 40, 60]), (3, [20, 40, 60])],
       "yellow sweater": [(3, [30, 50, 70]), (5, [20, 40, 60])],
       "jeans": [(3, [30, 50, 70]), (5, [20, 40, 60])]}
# per garment: strength and max |offset| for (L, a*, b*), 8-bit Lab units. Measured drift (windows 0-10): his
# sweater a* +11 -> +1 (mustard -> lemon); her sweater L 97 -> 147 and b* -19 -> -33 while she sits in the same light;
# jeans b* -14 -> -33; her skirt L 8 -> 20. L is corrected only for her clothes while she is seated (same light as
# the reference); his L changes legitimately (walking in sun, seated under the railing shadows).
STRENGTH = {"yellow sweater": [0.0, 1.0, 0.75], "light blue sweater": [0.6, 0.75, 0.75],
            "black skirt": [0.75, 0.75, 0.75], "jeans": [0.0, 0.75, 0.75]}
CLIP = {"yellow sweater": [0, 18, 18], "light blue sweater": [30, 18, 18], "black skirt": [15, 6, 6],
        "jeans": [0, 18, 18]}
SEATED_BEATS = {f"A{k:02d}" for k in range(1, 16)}     # she is on the bench in A01-A15
MIN_PX = 300
QUEUE = os.path.join(ROOT, "work", "queue_vace")


def cdir(tag):
    d = os.path.join(ROOT, "work", "vace", "chains", tag, "colorfix")
    os.makedirs(d, exist_ok=True)
    return d


def state(tag):
    return json.load(open(os.path.join(ROOT, "work", "vace", "chains", tag, "state.json")))


def sam3_garments(frames, idx, out_json, labels=None, tag="g"):
    """Queue sam3_garments.py on the VACE worker for frames[idx]; returns stats (and label maps)."""
    npy = out_json[:-5] + "_frames.npy"
    np.save(npy, frames)
    cmd = (f"cd {SCRIPTS} && {SAM3_PY} {SCRIPTS}/sam3_garments.py --frames {npy} --out {out_json} --idx "
           + " ".join(map(str, idx)) + " --prompts " + " ".join(shlex.quote(g) for g in GARMENTS)
           + (f" --labels {labels}" if labels else ""))
    name = f"garm_{tag}_{int(time.time())}"
    p = os.path.join(QUEUE, name + ".json")
    json.dump(dict(name=name, cmd=cmd, priority=0), open(p + ".tmp", "w"))
    os.rename(p + ".tmp", p)
    while True:
        for sub in ("done", "failed"):
            hit = [f for f in os.listdir(os.path.join(QUEUE, sub)) if f.endswith(f"__{name}.json")]
            if hit:
                d = json.load(open(os.path.join(QUEUE, sub, hit[0])))
                if sub == "failed" or d.get("returncode"):
                    raise RuntimeError(d.get("stderr", d.get("error", ""))[-1500:])
                os.remove(npy)
                st = json.load(open(out_json))
                return (st, np.load(labels)["labels"]) if labels else (st, None)
        time.sleep(5)


def reference(tag):
    p = os.path.join(cdir(tag), "reference.json")
    if os.path.exists(p):
        return json.load(open(p))
    st = state(tag)
    ref = {}
    for g, src in REF.items():
        meds = []
        for i, idx in src:
            w = st["windows"][i]
            fr = read_frames(w["pick"]["mkv"])
            s, _ = sam3_garments(fr[idx], list(range(len(idx))), os.path.join(cdir(tag), f"ref_w{i:02d}.json"),
                                 tag=f"ref{i}")
            meds += [s[k][g]["med"] for k in s if g in s[k] and s[k][g]["n"] >= MIN_PX]
        if meds:
            ref[g] = np.median(np.array(meds), 0).tolist()
    json.dump(ref, open(p, "w"), indent=1)
    return ref


def offsets(stats, n, ref, seated=True):
    """(n, G, 3) Lab offsets per frame and garment: interpolate gaps, median-then-box smooth over time."""
    D = np.full((n, len(GARMENTS), 3), np.nan, np.float32)
    for f in range(n):
        for gi, g in enumerate(GARMENTS):
            v = stats.get(str(f), {}).get(g)
            if v and v["n"] >= MIN_PX and g in ref:
                k, c = np.array(STRENGTH[g], np.float32), np.array(CLIP[g], np.float32)
                if not seated:
                    k[0] = 0.0
                D[f, gi] = np.clip(k * (np.array(ref[g]) - np.array(v["med"])), -c, c)
    t = np.arange(n)
    for gi in range(len(GARMENTS)):
        for c in range(3):
            y = D[:, gi, c]
            ok = ~np.isnan(y)
            D[:, gi, c] = np.interp(t, t[ok], y[ok]) if ok.any() else 0.0
    M = np.stack([np.median(D[max(0, f - 4): f + 5], 0) for f in range(n)])
    return np.stack([M[max(0, f - 3): f + 4].mean(0) for f in range(n)])


SIGMA_AB = 22.0     # colour-similarity width (a*b* units): the offset only acts on pixels of the garment's own colour


def current_colours(stats, n):
    """(n, G, 2) the garment's own a*b* median per frame (interpolated over frames where it was not measured)."""
    C = np.full((n, len(GARMENTS), 2), np.nan, np.float32)
    for f in range(n):
        for gi, g in enumerate(GARMENTS):
            v = stats.get(str(f), {}).get(g)
            if v and v["n"] >= MIN_PX:
                C[f, gi] = v["med"][1:]
    t = np.arange(n)
    for gi in range(len(GARMENTS)):
        for c in range(2):
            ok = ~np.isnan(C[:, gi, c])
            C[:, gi, c] = np.interp(t, t[ok], C[ok, gi, c]) if ok.any() else 128.0
    return C


def apply(frame, labels, D, cur):
    """Add each garment's Lab offset inside its soft mask, weighted by how close each pixel's colour is to the
    garment's own colour this frame: a second colour inside the mask (the navy chest band of his sweater, skin,
    hair at the edge) keeps its colour."""
    lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32)
    for gi in range(len(GARMENTS)):
        m = (labels == gi + 1).astype(np.float32)
        if not m.any() or not np.any(D[gi]):
            continue
        m = cv2.GaussianBlur(m, (0, 0), 1.5)
        d2 = ((lab[..., 1:] - cur[gi][None, None, :]) ** 2).sum(-1)
        wgt = m * np.exp(-d2 / (2 * SIGMA_AB ** 2))
        lab += wgt[..., None] * D[gi][None, None, :]
    return cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def correct(tag, i, mkv, beats):
    """Colour-correct one window's pick -> (<pick>_cc.mkv, mean |offset| L/a/b). Copies the request json too."""
    fr = read_frames(mkv)
    n = len(fr)
    sj, lz = os.path.join(cdir(tag), f"w{i:02d}_stats.json"), os.path.join(cdir(tag), f"w{i:02d}_labels.npz")
    if all(os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(mkv) for p in (sj, lz)):
        stats, labels = json.load(open(sj)), np.load(lz)["labels"]          # masks of this very pick: reuse
    else:
        stats, labels = sam3_garments(fr, list(range(n)), sj, labels=lz, tag=f"w{i:02d}")
    D = offsets(stats, n, reference(tag), seated=set(beats) <= SEATED_BEATS)
    cur = current_colours(stats, n)
    out = np.stack([apply(fr[f], labels[f], D[f], cur[f]) for f in range(n)])
    cc = mkv[:-4] + "_cc.mkv"
    write_video(out, cc, cc[:-4] + ".mp4")
    shutil.copy(mkv[:-4] + ".json", cc[:-4] + ".json")
    np.save(os.path.join(cdir(tag), f"w{i:02d}_offsets.npy"), D)
    off = np.abs(D).mean((0, 1)).round(2).tolist()
    print(f"window {i}: colour fix, mean |offset| L/a/b = {off} -> {os.path.basename(cc)}", flush=True)
    return cc, off


def fix_window(tag, i):
    """CLI: correct window i and record it in the chain state (do not run while the chain driver is running)."""
    sp = os.path.join(ROOT, "work", "vace", "chains", tag, "state.json")
    w = json.load(open(sp))["windows"][i]
    cc, off = correct(tag, i, w["pick"]["mkv"], w["beats"])
    st = json.load(open(sp))
    st["windows"][i]["pick"].update(mkv_cc=cc, cc_offset_mean=off)
    json.dump(st, open(sp + ".tmp", "w"), indent=1)
    os.replace(sp + ".tmp", sp)
    return cc


def trend(tag):
    st = state(tag)
    frames, keys = [], []
    for w in st["windows"]:
        if not w.get("pick"):
            break
        fr = read_frames(w["pick"]["mkv"])
        for f in (20, 50, 80):
            frames.append(fr[f])
            keys.append((w["i"], f))
    s, _ = sam3_garments(np.stack(frames), list(range(len(frames))), os.path.join(cdir(tag), "trend.json"), tag="trend")
    for g in GARMENTS:
        row = []
        for wi in sorted({k[0] for k in keys}):
            meds = [s[str(j)][g]["med"] for j, k in enumerate(keys) if k[0] == wi and g in s[str(j)]
                    and s[str(j)][g]["n"] >= MIN_PX]
            if meds:
                L, A, B = np.median(np.array(meds), 0)
                row.append(f"w{wi:02d} L{L:.0f} a{A - 128:+.0f} b{B - 128:+.0f}")
        print(f"{g:20s}: " + " | ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["trend", "window"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--i", type=int, nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "trend":
        trend(a.tag)
    else:
        for i in a.i:
            fix_window(a.tag, i)


if __name__ == "__main__":
    main()
