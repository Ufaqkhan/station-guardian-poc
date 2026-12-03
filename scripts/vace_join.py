"""Stitch VACE windows that were generated with an overlap (request "prev" + "overlap") and check each join.

  python scripts/vace_join.py <run>/stitched/out_stem clipA.mkv clipB.mkv clipC.mkv --overlap 9
(keep stitched videos out of the run folder itself: vace_score.py scores every *.mkv there)
Writes out_stem.mkv / .mp4 (clip A in full; each next clip crossfades in over the overlap frames it shares with
the previous one, then continues; --hard = cut instead) and out_stem_joins.jpg
(frames around each join). Prints, per join, the frame-to-frame change inside the people region at the join and the
median change inside the clips: a join is invisible when its jump is close to the normal motion.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from assemble import read_frames  # noqa: E402
from wan_worker import write_video  # noqa: E402


def people_mask(mkv, n):
    req = json.load(open(mkv[:-4] + ".json"))
    m = np.load(req["inputs"])["mask"][:n] > 127
    return np.stack([cv2.dilate(x.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for x in m])


def step_change(frames, masks):
    """Mean |frame[t+1] - frame[t]| inside the people region, per step."""
    out = []
    for t in range(len(frames) - 1):
        m = masks[t] | masks[t + 1]
        d = np.abs(frames[t + 1].astype(np.int16) - frames[t].astype(np.int16)).mean(-1)
        out.append(float(d[m].mean()) if m.any() else 0.0)
    return np.array(out)


def stitch_map(overlaps, n=81, fade=True):
    """Per output frame, its sources [(clip, frame, weight)]. Clip 0 in full; clip i (overlap k) shares its first k
    frames with the previous clip's last k (the same content, re-encoded), crossfaded over those k frames so the
    hand-over spreads out instead of popping; then clip i's own frames k..n-1. fade=False: hard cut after the overlap."""
    out = [[(0, f, 1.0)] for f in range(n)]
    for i, k in enumerate(overlaps[1:], start=1):
        L = len(out)
        if fade:
            for j in range(k):
                a = (j + 1) / (k + 1)
                out[L - k + j] = [(c, f, w * (1 - a)) for c, f, w in out[L - k + j]] + [(i, j, a)]
        out += [[(i, f, 1.0)] for f in range(k, n)]
    return out


def render(smap, clips):
    """Frames from a stitch map; clips = list of (n,H,W,3) uint8 arrays."""
    out = []
    for src in smap:
        if len(src) == 1:
            c, f, _ = src[0]
            out.append(clips[c][f])
        else:
            acc = sum(w * clips[c][f].astype(np.float32) for c, f, w in src)
            out.append(acc.round().clip(0, 255).astype(np.uint8))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--overlap", type=int, default=9, help="used when a clip's request has no overlap field")
    ap.add_argument("--hard", action="store_true", help="hard cut after the overlap instead of a crossfade")
    a = ap.parse_args()
    clips, masks, overlaps, joins = [], [], [], []
    for i, c in enumerate(a.clips):
        f = read_frames(c)
        clips.append(f)
        masks.append(people_mask(c, len(f)))
        k = int(json.load(open(c[:-4] + ".json")).get("overlap") or a.overlap) if i > 0 else 0
        overlaps.append(k)
        if i > 0:
            kept = float(np.abs(f[:k].astype(np.int16) - clips[i - 1][-k:].astype(np.int16)).mean())
            joins.append((sum(len(x) for x in clips[:-1]) - sum(overlaps[1:i]) - k, kept))
    smap = stitch_map(overlaps, len(clips[0]), fade=not a.hard)
    frames = [render(smap, clips)]
    masks = [np.stack([np.any([masks[c][f] for c, f, _ in src], 0) for src in smap])]
    F = np.concatenate(frames)
    M = np.concatenate(masks)
    ch = step_change(F, M)
    inside = np.delete(ch, [j + d for j, _ in joins for d in range(-1, 10) if 0 <= j + d < len(ch)])
    print(f"{len(F)} frames ({len(F) / 16:.1f} s); normal step change: median {np.median(inside):.2f}, "
          f"95th pct {np.percentile(inside, 95):.2f}")
    for j, kept in joins:
        w = ch[max(j - 1, 0):j + 10]
        print(f"join at frame {j} (overlap starts): largest step in the hand-over {w.max():.2f} "
              f"(x{w.max() / np.median(inside):.1f} of normal); overlap frames vs previous clip: mean abs diff {kept:.2f}")
    write_video(F, a.out + ".mkv", a.out + ".mp4")
    rows = []
    for j, _ in joins:
        tiles = [cv2.resize(F[t][60:600, 360:1200], (280, 180)) for t in range(j, j + 11, 2)]
        rows.append(np.concatenate(tiles, 1))
    if rows:
        cv2.imwrite(a.out + "_joins.jpg", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(dict(clips=a.clips, frames=len(F), normal_median=float(np.median(inside)),
                   joins=[dict(frame=j, step=float(ch[max(j - 1, 0):j + 10].max()), kept_diff=kept) for j, kept in joins]),
              open(a.out + "_joins.json", "w"), indent=1)


if __name__ == "__main__":
    main()
