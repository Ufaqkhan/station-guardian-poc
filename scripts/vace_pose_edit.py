"""Edit the driving skeletons of a timeline window where the delivered take misses the script, then redraw the
control video. Edits are functions of the master-timeline frame, so overlapping windows get identical poses.

  python scripts/vace_pose_edit.py shove T1080_n81_sil21        # -> work/vace/inputs/T1080_n81_sil21_shove.npz
  python scripts/vace_pose_edit.py headgap T0936_n81_sil21      # -> ..._headgap.npz (edits can be chained)

upright (A05-A16): the take has him reclining / lying back along the bench (torso up to 71 deg from upright, while
seated-upright reads ~18 deg in this view); his torso is turned back towards upright, hips/legs/hands kept.

headgap (A11-A16): the script's hard limit says their faces never touch, but the take brings his head onto hers
(head centres 3-65 px apart, head size ~50 px). The heads are pushed apart to >= 1.5x his head size: 60 % by her
leaning away (as the script has her do), 40 % by his head, so his upright posture is kept.

shove (A15, timeline 1120-1199): the delivered take has her lean in and then raise both hands beside her head; the
script says she shoves him away with both hands on his shoulder, arms straight. From T1130 her wrists go to his near
shoulder (arms straight, at most her arm's reach), stay extended while he rocks back, and from T1158 return to the
take's own arm track by T1172 (so A16 still starts from the same pose). Everything else is the take's pose.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import vace_pose  # noqa: E402
import vace_score  # noqa: E402
from assemble import read_frames  # noqa: E402
from sg_paths import ROOT  # noqa: E402

INP = os.path.join(ROOT, "work", "vace", "inputs")
NECK, RSH, REL, RWR, LSH, LEL, LWR = 1, 2, 3, 4, 5, 6, 7


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shove_weight(T, a=1130, b=1138, c=1158, d=1172):
    if T <= a or T >= d:
        return 0.0
    if T < b:
        return float(smooth((T - a) / (b - a)))
    if T <= c:
        return 1.0
    return float(1 - smooth((T - c) / (d - c)))


def shove(kw, sw, km, sm, T):
    """kw/km: woman/man (134,2) keypoints for timeline frame T; returns edited woman keypoints and scores."""
    w = shove_weight(T)
    kw, sw = kw.copy(), sw.copy()
    if w == 0:
        return kw, sw
    target = km[LSH] if sm[LSH] > 0.3 else km[NECK]        # his shoulder nearer to her (smaller x in this view)
    reach = 1.0 * (np.linalg.norm(kw[RSH] - kw[REL]) + np.linalg.norm(kw[REL] - kw[RWR]))
    reach = float(np.clip(reach, 55, 85))
    for sh, el, wr, off in ((RSH, REL, RWR, np.array([-4.0, -10.0])), (LSH, LEL, LWR, np.array([2.0, 6.0]))):
        v = target + off - kw[sh]
        dist = np.linalg.norm(v)
        tw = kw[sh] + v / max(dist, 1e-3) * min(dist, reach)
        te = kw[sh] + 0.5 * (tw - kw[sh])
        kw[wr] = (1 - w) * kw[wr] + w * tw
        kw[el] = (1 - w) * kw[el] + w * te
        sw[[sh, el, wr]] = np.maximum(sw[[sh, el, wr]], 0.9)
    return kw, sw


EDITS = {"shove": shove}
HEAD = [0, 14, 15, 16, 17]          # openpose nose, eyes, ears
FACE = slice(24, 92)                # DWPose face points


def head_centre(k, s):
    ok = s[HEAD] > 0.3
    return k[HEAD][ok].mean(0) if ok.any() else None


def headgap(kp, sc, roles, t0, k_min=1.5, smooth=6, share_woman=0.6):
    """Script hard limit: their faces never touch. Where the take brings their heads within k_min x his head size
    (neck-to-nose), the heads are pushed apart along the line between them: she leans away (share_woman of the
    gap; the script has her leaning / turning away from him) and his head moves the rest, so his upright posture
    is kept. Face points + nose/eyes/ears move fully, the neck by half; smoothed over +-smooth frames.
    Returns the edited frame indices."""
    T = len(kp)
    shift = np.zeros((T, 2), np.float32)       # applied to him; she gets -shift * share_woman / (1 - share_woman)
    for t in range(T):
        r = roles[t]
        if "woman" not in r or "man" not in r:
            continue
        iw, im = r["woman"], r["man"]
        hw, hm = head_centre(kp[t, iw], sc[t, iw]), head_centre(kp[t, im], sc[t, im])
        if hw is None or hm is None:
            continue
        scale = np.linalg.norm(kp[t, im, 1] - kp[t, im, 0]) if (sc[t, im, [0, 1]] > 0.3).all() else 50.0
        need = k_min * float(np.clip(scale, 35, 70))
        v = hm - hw
        dist = float(np.linalg.norm(v))
        if dist < need:
            u = v / dist if dist > 1e-3 else np.array([1.0, 0.0], np.float32)   # degenerate: push to his side
            shift[t] = u * (need - dist)
    sm = np.stack([shift[max(0, t - smooth): t + smooth + 1].mean(0) for t in range(T)])
    sm = np.where(np.linalg.norm(shift, axis=1, keepdims=True) > np.linalg.norm(sm, axis=1, keepdims=True), shift, sm)
    edited = []
    for t in range(T):
        if not np.any(sm[t]) or "man" not in roles[t] or "woman" not in roles[t]:
            continue
        for who_, f in (("man", 1.0 - share_woman), ("woman", -share_woman)):
            i = roles[t][who_]
            d = sm[t] * f
            kp[t, i, HEAD] += d
            kp[t, i, FACE] += d
            kp[t, i, 1] += 0.5 * d
        edited.append(t)
    return edited


NECK, RHIP, LHIP = 1, 8, 11
SEATED = (320, 1280)       # timeline frames where he sits on the bench (A05-A16)


def torso_angle(k):
    """Degrees between the hip->neck vector and straight up (+ = neck to the right, i.e. back along this bench)."""
    v = k[NECK] - (k[RHIP] + k[LHIP]) / 2
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def _ik(S, Wr, E0, l1, l2):
    """Elbow for shoulder S and wrist Wr (2-bone IK), on the side of the reference elbow E0; wrist pulled in if out of
    reach. Returns (elbow, wrist)."""
    d = Wr - S
    dist = float(np.linalg.norm(d))
    if dist < 1e-3:
        return E0, Wr
    u = d / dist
    if dist >= 0.98 * (l1 + l2):
        Wr = S + u * 0.98 * (l1 + l2)
        return S + u * 0.98 * l1, Wr
    a = (l1 ** 2 - l2 ** 2 + dist ** 2) / (2 * dist)
    h = float(np.sqrt(max(l1 ** 2 - a ** 2, 0.0)))
    base = S + a * u
    perp = np.array([-u[1], u[0]])
    c1, c2 = base + h * perp, base - h * perp
    return (c1 if np.linalg.norm(c1 - E0) <= np.linalg.norm(c2 - E0) else c2), Wr


def upright(kp, sc, roles, t0, target=18.0, keep=0.25, smooth=4, keep_late=0.1, late_from=1120):
    """He reclines / lies back along the bench in the take (torso up to 71 deg from upright; seated upright reads
    ~18 deg in this view). While he sits (A05-A16) his torso is turned back towards upright: angle -> 18 + 0.25 x
    (angle - 18). Neck, shoulders, head and face rotate about his hips; hips and legs stay; wrists stay where they
    were (hand contacts survive) and the elbows are re-solved. Returns the edited frame indices."""
    T = len(kp)
    delta = np.zeros(T, np.float32)
    for t in range(T):
        if not (SEATED[0] <= t0 + t < SEATED[1]) or "man" not in roles[t]:
            continue
        k, s = kp[t, roles[t]["man"]], sc[t, roles[t]["man"]]
        if (s[[NECK, RHIP, LHIP]] < 0.3).any():
            continue
        ang = torso_angle(k)
        if ang > target:      # A15-A16 (from T1120): "pushed back / rocked back" still renders as lying -> stronger
            kk = keep_late if t0 + t >= late_from else keep
            delta[t] = (target + kk * (ang - target)) - ang
    delta = np.array([delta[max(0, t - smooth): t + smooth + 1].mean() for t in range(T)], np.float32)
    edited = []
    for t in range(T):
        if abs(delta[t]) < 0.5 or "man" not in roles[t]:
            continue
        im = roles[t]["man"]
        k, s = kp[t, im].copy(), sc[t, im]
        hip = (k[RHIP] + k[LHIP]) / 2
        r = np.radians(delta[t])
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32)
        rot = lambda p: (R @ (p - hip).T).T + hip  # noqa: E731
        new = k.copy()
        for idx in ([NECK, RSH, LSH] + HEAD):
            new[idx] = rot(k[idx])
        new[FACE] = rot(k[FACE])
        for sh, el, wr in ((RSH, REL, RWR), (LSH, LEL, LWR)):
            if (s[[sh, el, wr]] > 0.3).all():
                l1, l2 = np.linalg.norm(k[sh] - k[el]), np.linalg.norm(k[el] - k[wr])
                new[el], new[wr] = _ik(new[sh], k[wr], rot(k[el]), l1, l2)
            else:
                new[el], new[wr] = rot(k[el]), rot(k[wr])
        kp[t, im] = new
        edited.append(t)
    return edited


def main(kind, name):
    d = dict(np.load(os.path.join(INP, name + ".npz")))
    t0 = int(d["t0"])
    assert t0 >= 0, "timeline windows only (built with --t0)"
    P = vace_score.POC
    clips = {b: read_frames(os.path.join(P, "chain", f"{b}.mkv")) for b in dict.fromkeys(d["src_beat"].tolist())}
    src = np.stack([clips[b][f] for b, f in zip(d["src_beat"].tolist(), d["src_frames"])])
    # who is who comes from the UNEDITED take: after an edit his moved torso can sit over her red coat and flip the
    # colour-based labels (then the next edit would move the wrong person). Person indices survive every edit.
    base = name
    for k in ("_upright", "_headgap", "_shove"):
        base = base.split(k)[0]
    b0 = np.load(os.path.join(INP, base + ".npz"))
    who = vace_score.who_is_who(src, b0["kp"], b0["sc"])
    plate = cv2.cvtColor(cv2.imread(os.path.join(P, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    H, W = plate.shape[:2]
    kp, sc, pose, mask = d["kp"].copy(), d["sc"].copy(), d["pose"].copy(), d["mask"].copy()
    n_edit = 0
    if kind == "upright":
        roles = [{v: k for k, v in who[t].items()} for t in range(len(kp))]
        idx = upright(kp, sc, roles, t0)
        for t in idx:
            pose[t] = vace_pose.draw(kp[t], sc[t], H, W)
            k = kp[t, roles[t]["man"]]
            limbs = np.zeros((H, W), np.uint8)
            for a, b in ((NECK, RSH), (NECK, LSH), (RSH, REL), (REL, RWR), (LSH, LEL), (LEL, LWR), (NECK, 0)):
                cv2.line(limbs, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), 255, 40)
            cv2.circle(limbs, tuple(int(v) for v in k[0]), 40, 255, -1)
            mask[t] = np.maximum(mask[t], limbs)
        n_edit = len(idx)
    if kind == "headgap":
        roles = [{v: k for k, v in who[t].items()} for t in range(len(kp))]
        idx = headgap(kp, sc, roles, t0)
        for t in idx:
            pose[t] = vace_pose.draw(kp[t], sc[t], H, W)
            hc = head_centre(kp[t, roles[t]["man"]], sc[t, roles[t]["man"]])
            if hc is not None:
                blob = np.zeros((H, W), np.uint8)
                cv2.circle(blob, tuple(int(v) for v in hc), 45, 255, -1)
                mask[t] = np.maximum(mask[t], blob)
        n_edit = len(idx)
    for t in range(len(kp) if kind == "shove" else 0):
        role = {v: k for k, v in who[t].items()}
        if "woman" not in role or "man" not in role:
            continue
        iw, im = role["woman"], role["man"]
        new_w, new_s = EDITS[kind](kp[t, iw], sc[t, iw], kp[t, im], sc[t, im], t0 + t)
        if np.allclose(new_w, kp[t, iw]):
            continue
        kp[t, iw], sc[t, iw] = new_w, new_s
        pose[t] = vace_pose.draw(kp[t], sc[t], H, W)
        limbs = np.zeros((H, W), np.uint8)
        for a, b in ((RSH, REL), (REL, RWR), (LSH, LEL), (LEL, LWR)):
            cv2.line(limbs, tuple(int(v) for v in new_w[a]), tuple(int(v) for v in new_w[b]), 255, 30)
        mask[t] = np.maximum(mask[t], limbs)
        n_edit += 1
    control = np.where(mask[..., None] > 127, pose, plate[None])
    d.update(kp=kp, sc=sc, pose=pose, mask=mask, control=control.astype(np.uint8), edit=kind)
    out = os.path.join(INP, f"{name}_{kind}.npz")
    np.savez_compressed(out, **d)
    if kind == "shove":
        idx = [t for t in range(len(kp)) if shove_weight(t0 + t) > 0][::6][:6]
    else:
        idx = [t for t in range(len(kp)) if not np.array_equal(kp[t], np.load(os.path.join(INP, name + ".npz"))["kp"][t])]
        idx = idx[::max(1, len(idx) // 6)][:6]
    idx = idx or [0]
    prev = [np.concatenate([d["control"][t][60:480, 760:1200], src[t][60:480, 760:1200]], 0) for t in idx]
    cv2.imwrite(out[:-4] + "_preview.jpg", cv2.cvtColor(np.concatenate(prev, 1), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{out}: edited {n_edit} frames (preview frames {[t0 + t for t in idx]})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
