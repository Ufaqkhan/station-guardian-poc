"""Automatic scores for VACE runs (CPU), one row per clip, plus a review sheet per run folder.

  python scripts/vace_score.py work/vace/runs/p1            # every *.mkv in the folder
Writes <run>/scores.csv, <run>/scores.json and <run>/review.jpg.

Scores (lower is better unless marked +):
  bg_err     mean |output - plate| outside the mask (+10 px), 0-255: the real background is kept
  seam       mean |output - plate| in a 0-12 px ring just outside the mask: no visible blend edge
  pck +      share of driving body joints the generated people hit (within 0.15 x person height): follows the pose
  dE_woman   a*b* (hue/chroma) distance of her torso colour to her reference sweater (pale blue)
  dE_man     a*b* distance of his torso colour to his reference sweater (mustard)
  swap       share of frames (both torsos seen) where her torso is more mustard than his (identity swap; his
             sweater is mustard with a wide navy band, hers has no mustard, so the mustard share is a clean cue)
  col_std    frame-to-frame std of torso a*b* (appearance drift)
Lightness is left out of the colour scores: the studio references are evenly lit, the platform has hard sun and
shade, so L* differs by ~90 for the right sweater.
  flicker    flow-compensated frame difference inside the people region
"""
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vace_pose  # noqa: E402
from assemble import read_frames  # noqa: E402
from sg_paths import ROOT  # noqa: E402

POC = os.environ.get("SG_POC_V2", ROOT)
TORSO = [2, 5, 11, 8]          # openpose: R shoulder, L shoulder, L hip, R hip
AB = slice(1, 3)               # Lab a*, b*: colour without lightness


def torso_pixels(img, kp, sc, shrink=0.25):
    """Lab pixels inside the (shrunk) shoulder-hip quad, or None when the torso is not seen."""
    if (sc[TORSO] < 0.3).any():
        return None
    pts = kp[TORSO].astype(np.float32)
    c = pts.mean(0)
    pts = c + (pts - c) * (1 - shrink)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, pts.round().astype(np.int32), 1)
    if m.sum() < 12:
        return None
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3)[m.ravel() > 0].astype(np.float32)


def torso_lab(img, kp, sc, shrink=0.25):
    px = torso_pixels(img, kp, sc, shrink)
    return None if px is None else np.median(px, 0)


def mustard_share(img, kp, sc, mustard_ab, tol=18):
    px = torso_pixels(img, kp, sc)
    return None if px is None else float((np.linalg.norm(px[:, AB] - mustard_ab, axis=1) < tol).mean())


def ref_colour(model, path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    nonwhite = np.where(img.min(-1) < 245)
    box = [nonwhite[1].min(), nonwhite[0].min(), nonwhite[1].max(), nonwhite[0].max()]
    kp, sc = vace_pose.estimate_boxes(model, img, [box], max_people=1)
    return torso_lab(img, kp[0], sc[0])


def _centre(kp, sc):
    ok = sc[:18] > 0.3
    return kp[:18][ok].mean(0) if ok.sum() >= 4 else None


def who_is_who(src_frames, kp, sc):
    """Per-frame labels {skeleton index: 'woman'|'man'} for the driving skeletons. The pose tool does not keep the
    person order fixed, so each frame is labelled from the delivered take (her coat was red: Lab a* high, his jacket
    teal) when both torsos are clear, otherwise carried from the previous frame by nearest skeleton centre."""
    T, P = kp.shape[:2]
    out, prev = [], None
    for t in range(T):
        lab = None
        if P >= 2:
            a = [torso_lab(src_frames[t], kp[t, p], sc[t, p]) for p in range(2)]
            if a[0] is not None and a[1] is not None and abs(a[0][1] - a[1][1]) > 8:
                w = int(np.argmax([a[0][1], a[1][1]]))
                lab = {w: "woman", 1 - w: "man"}
        if lab is None and prev is not None:
            lab = {}
            for p in range(P):
                c = _centre(kp[t, p], sc[t, p])
                if c is None:
                    continue
                best = min(prev[1], key=lambda q: np.linalg.norm(prev[1][q] - c))
                lab[p] = prev[0][best]
            if P >= 2 and len(set(lab.values())) < len(lab):
                lab = dict(prev[0])
        if lab is None:
            lab = {}
        cen = {p: c for p in range(P) if (c := _centre(kp[t, p], sc[t, p])) is not None and p in lab}
        if cen:
            prev = ({p: lab[p] for p in cen}, cen)
        out.append(lab)
    first = next((x for x in out if x), {0: "woman", 1: "man"})
    return [x if x else first for x in out]


def match_people(drv_kp, drv_sc, out_kp, out_sc):
    """Assign output skeletons to driving skeletons by mean body-joint distance."""
    P = drv_kp.shape[0]
    pairs = {}
    used = set()
    cost = np.full((P, out_kp.shape[0]), np.inf)
    for i in range(P):
        for j in range(out_kp.shape[0]):
            ok = (drv_sc[i, :18] > 0.3) & (out_sc[j, :18] > 0.3)
            if ok.sum() >= 4:
                cost[i, j] = np.linalg.norm(drv_kp[i, :18][ok] - out_kp[j, :18][ok], axis=1).mean()
    for _ in range(P):
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        if not np.isfinite(cost[i, j]):
            break
        pairs[i] = j
        cost[i, :], cost[:, j] = np.inf, np.inf
    return pairs


def score_clip(model, mkv, refs_lab, plate, cache):
    req = json.load(open(mkv[:-4] + ".json"))
    inp = req["inputs"]
    if inp not in cache:
        d = np.load(inp)
        if "roles" in d.files:          # authored poses (v5): person index = role, fixed for every frame
            roles = [str(r) for r in d["roles"]]
            who = [{i: r for i, r in enumerate(roles)} for _ in range(len(d["kp"]))]
            cache[inp] = dict(mask=d["mask"] > 127, kp=d["kp"], sc=d["sc"], src=None, who=who)
        else:
            sb = d["src_beat"] if "src_beat" in d.files else np.array([str(d["beat"])] * len(d["src_frames"]))
            clips = {b: read_frames(os.path.join(POC, "chain", f"{b}.mkv")) for b in dict.fromkeys(sb.tolist())}
            src = np.stack([clips[b][f] for b, f in zip(sb.tolist(), d["src_frames"])])
            cache[inp] = dict(mask=d["mask"] > 127, kp=d["kp"], sc=d["sc"], src=src,
                              who=who_is_who(src, d["kp"], d["sc"]))
    I = cache[inp]
    out = read_frames(mkv)
    n = min(len(out), len(I["mask"]))
    M = I["mask"][:n]
    big = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0 for m in M])
    ring = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0 for m in M]) & ~M
    diff = np.abs(out[:n].astype(np.int16) - plate[None].astype(np.int16)).mean(-1)
    bg_err = float(diff[~big].mean())
    seam = float(diff[ring].mean())
    hits, total, swaps, nsw = 0, 0, 0, 0
    mustard = refs_lab["man"][AB]
    cols = {"woman": [], "man": []}
    for t in range(n):
        region = cv2.dilate(M[t].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        boxes = []
        for p in range(I["kp"].shape[1]):
            ok = I["sc"][t, p, :18] > 0.3
            if ok.sum() >= 4:
                xy = I["kp"][t, p, :18][ok]
                boxes.append([*(xy.min(0) - 20), *(xy.max(0) + 20)])
        okp, osc = (vace_pose.estimate_boxes(model, out[t], boxes) if boxes
                    else vace_pose.estimate(model, out[t], region))
        pairs = match_people(I["kp"][t], I["sc"][t], okp, osc)
        share = {}
        for i, j in pairs.items():
            ok = I["sc"][t, i, :18] > 0.3
            ys = I["kp"][t, i, :18][ok][:, 1]
            h = max(ys.max() - ys.min(), 40)
            dist = np.linalg.norm(I["kp"][t, i, :18][ok] - okp[j, :18][ok], axis=1)
            vis = osc[j, :18][ok] > 0.3
            hits += int(((dist < 0.15 * h) & vis).sum())
            total += int(ok.sum())
            role = I["who"][t].get(i)
            c = torso_lab(out[t], okp[j], osc[j])
            if role and c is not None:
                cols[role].append(c[AB])
                share[role] = mustard_share(out[t], okp[j], osc[j], mustard)
        if share.get("woman") is not None and share.get("man") is not None:
            swaps += int(share["woman"] > share["man"])
            nsw += 1
        for i in range(I["kp"].shape[1]):
            if i not in pairs and (I["sc"][t, i, :18] > 0.3).sum() >= 4:
                total += int((I["sc"][t, i, :18] > 0.3).sum())
    # flicker: Farneback-compensated difference inside the people region (crop for speed)
    ys, xs = np.where(M.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = [cv2.cvtColor(np.ascontiguousarray(f[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY) for f in out[:n]]
    fl = []
    for t in range(1, n):
        flow = cv2.calcOpticalFlowFarneback(g[t], g[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        hh, ww = g[t].shape
        mx, my = np.meshgrid(np.arange(ww), np.arange(hh))
        warped = cv2.remap(g[t - 1], (mx + flow[..., 0]).astype(np.float32), (my + flow[..., 1]).astype(np.float32),
                           cv2.INTER_LINEAR)
        mm = M[t, y0:y1, x0:x1]
        if mm.any():
            fl.append(np.abs(warped.astype(np.int16) - g[t].astype(np.int16))[mm].mean())
    row = dict(name=os.path.basename(mkv)[:-4], beat=str(np.load(inp)["beat"]), guidance=req.get("guidance"),
               cond=req.get("conditioning_scale"), steps=req.get("steps"), shift=req.get("shift"),
               seed=req.get("seed"), refs=len(req.get("refs", [])), gen_s=req.get("gen_seconds"),
               bg_err=round(bg_err, 2), seam=round(seam, 2), pck=round(hits / max(total, 1), 3))
    for role in ("woman", "man"):
        v = np.array(cols[role])
        row[f"dE_{role}"] = round(float(np.linalg.norm(np.median(v, 0) - refs_lab[role][AB])), 1) if len(v) else None
        row[f"col_std_{role}"] = round(float(v.std(0).mean()), 1) if len(v) > 2 else None
    row["swap"] = round(swaps / max(nsw, 1), 3)
    row["flicker"] = round(float(np.mean(fl)), 2) if fl else None
    return row, out


def review_sheet(rows, outs, path, idx=(0, 16, 32, 48)):
    tiles = []
    for r, o in zip(rows, outs):
        crops = []
        for i in idx:
            f = o[min(i, len(o) - 1)]
            crops.append(cv2.resize(f[40:600, 380:1180], (400, 280)))
        strip = np.concatenate(crops, 1)
        label = (f"{r['name'][-40:]}  pck {r['pck']}  bg {r['bg_err']}  seam {r['seam']}  "
                 f"dE w/m {r['dE_woman']}/{r['dE_man']}  swap {r['swap']}  flick {r['flicker']}")
        bar = np.full((26, strip.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        tiles.append(np.concatenate([bar, strip], 0))
    cv2.imwrite(path, cv2.cvtColor(np.concatenate(tiles, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    run = sys.argv[1]
    mkvs = sorted(glob.glob(os.path.join(run, "*.mkv")))
    model = vace_pose.load()
    refs = {w: ref_colour(model, os.path.join(ROOT, "work", "characters", f"{w}.png")) for w in ("woman", "man")}
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    rows, outs, cache = [], [], {}
    for m in mkvs:
        r, o = score_clip(model, m, refs, plate, cache)
        rows.append(r)
        outs.append(o)
        print(json.dumps(r), flush=True)
    if not rows:
        return
    with open(os.path.join(run, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(run, "scores.json"), "w"), indent=1)
    review_sheet(rows, outs, os.path.join(run, "review.jpg"))
    print("wrote", os.path.join(run, "scores.csv"))


if __name__ == "__main__":
    main()
