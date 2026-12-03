"""2D pose operations for authoring skeleton motion in the fixed GP02 camera view (v5 choreography).

A pose is (kp, sc): kp (134, 2) float32 image pixels (720p), sc (134,) confidences, DWPose whole-body layout:
0-17 OpenPose body, 18-23 feet, 24-91 face (68), 92-133 hands. VACE's pose annotator draws body + face only.
Perspective: a person whose feet are at image row y is h(y) = 0.785 (y + 52) px tall (measured on the real view
for the PoC); moving a pose to another ground point scales it about the feet by h(y1) / h(y0).
"""
import numpy as np

NOSE, NECK, RSH, REL, RWR, LSH, LEL, LWR, RHIP, RKNEE, RANK, LHIP, LKNEE, LANK = range(14)
REYE, LEYE, REAR, LEAR = 14, 15, 16, 17
HEAD = [NOSE, REYE, LEYE, REAR, LEAR]
FACE = slice(24, 92)
FEETX = slice(18, 24)
HANDS = slice(92, 134)
UPPER = [NECK, RSH, LSH] + HEAD
ARM = {"R": (RSH, REL, RWR), "L": (LSH, LEL, LWR)}


def height(y):
    return 0.785 * (y + 52.0)


def copy(p):
    return p[0].copy(), p[1].copy()


def feet(p):
    k, s = p
    ok = s[[RANK, LANK]] > 0.3
    if ok.any():
        return k[[RANK, LANK]][ok].mean(0)
    return hips(p) + np.array([0.0, 0.45 * height(hips(p)[1])], np.float32)


def hips(p):
    k, s = p
    return (k[RHIP] + k[LHIP]) / 2


def shoulders(p):
    k, s = p
    return (k[RSH] + k[LSH]) / 2


def head(p):
    k, s = p
    ok = s[HEAD] > 0.3
    return k[HEAD][ok].mean(0) if ok.any() else k[NOSE]


def chest(p):
    return shoulders(p) + 0.3 * (hips(p) - shoulders(p))


def move(p, dxy=(0.0, 0.0), anchor=None, scale=True):
    """Translate by dxy; if scale, rescale about the anchor (default the feet) by the perspective law."""
    k, s = copy(p)
    a = feet(p) if anchor is None else np.asarray(anchor, np.float32)
    d = np.asarray(dxy, np.float32)
    f = height(a[1] + d[1]) / height(a[1]) if scale else 1.0
    k = (k - a) * f + a + d
    return k, s


def move_to(p, target, anchor_fn=feet, scale=True):
    a = anchor_fn(p)
    return move(p, np.asarray(target, np.float32) - a, anchor=a, scale=scale)


def rot(pts, c, deg):
    r = np.radians(deg)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32)
    return (R @ (pts - c).T).T + c


def lean(p, deg, keep_wrists=False):
    """Rotate the upper body (neck, shoulders, head, face, arms) about the hips by deg (+ = clockwise on screen,
    i.e. the neck moves to the right)."""
    k, s = copy(p)
    c = hips(p)
    k0 = k.copy()
    for i in UPPER:
        k[i] = rot(k0[i], c, deg)
    k[FACE] = rot(k0[FACE], c, deg)
    for side, (sh, el, wr) in ARM.items():
        if keep_wrists:
            k[el], k[wr] = ik(k[sh], k0[wr], rot(k0[el], c, deg), *bones(p, side))
        else:
            k[el], k[wr] = rot(k0[el], c, deg), rot(k0[wr], c, deg)
    k[HANDS] = rot(k0[HANDS], c, deg)
    return k, s


def bones(p, side):
    k, s = p
    sh, el, wr = ARM[side]
    return float(np.linalg.norm(k[sh] - k[el])), float(np.linalg.norm(k[el] - k[wr]))


def ik(S, W, E0, l1, l2):
    """Elbow for shoulder S and wrist target W on the side of reference elbow E0; wrist pulled in if out of reach."""
    d = W - S
    dist = float(np.linalg.norm(d))
    if dist < 1e-3:
        return E0, W
    u = d / dist
    if dist >= 0.97 * (l1 + l2):
        W = S + u * 0.97 * (l1 + l2)
        dist = 0.97 * (l1 + l2)
    a = (l1 ** 2 - l2 ** 2 + dist ** 2) / (2 * dist)
    h = float(np.sqrt(max(l1 ** 2 - a ** 2, 0.0)))
    base = S + a * u
    perp = np.array([-u[1], u[0]], np.float32)
    c1, c2 = base + h * perp, base - h * perp
    return (c1 if np.linalg.norm(c1 - E0) <= np.linalg.norm(c2 - E0) else c2).astype(np.float32), W.astype(np.float32)


def reach(p, side, target, w=1.0, elbow_hint=None):
    """Move the hand of arm `side` towards target (blend w in 0..1), elbow by IK."""
    k, s = copy(p)
    sh, el, wr = ARM[side]
    W = (1 - w) * k[wr] + w * np.asarray(target, np.float32)
    E0 = k[el] if elbow_hint is None else np.asarray(elbow_hint, np.float32)
    k[el], k[wr] = ik(k[sh], W, E0, *bones(p, side))
    s[[sh, el, wr]] = np.maximum(s[[sh, el, wr]], 0.9)
    return k, s


def shift_head(p, dxy, neck_frac=0.5):
    k, s = copy(p)
    d = np.asarray(dxy, np.float32)
    k[HEAD] += d
    k[FACE] += d
    k[NECK] += neck_frac * d
    return k, s


def _face_frame(p):
    """(centre, size) of the face from its 68 points (fallback: nose/eyes)."""
    k, s = p
    good = s[FACE] > 0.3
    if good.sum() >= 20:
        f = k[FACE][good]
        return f.mean(0), float(np.linalg.norm(f.max(0) - f.min(0)))
    h = [i for i in HEAD if s[i] > 0.3]
    c = k[h].mean(0) if h else k[NOSE]
    return c, 30.0


def swap_face(p, q):
    """Give pose p the head orientation of pose q: q's nose/eyes/ears/face points, placed on p's face centre and
    scaled to p's face size (nose-to-neck length is a poor scale: it changes with head pitch)."""
    k, s = copy(p)
    kq, sq = q
    cp, zp = _face_frame(p)
    cq, zq = _face_frame(q)
    f = zp / max(zq, 1e-3)
    for i in HEAD:
        if sq[i] > 0.3:                                 # low-confidence template points sit at (0, 0): skip them
            k[i] = (kq[i] - cq) * f + cp
            s[i] = sq[i]
    good = sq[FACE] > 0.3
    if good.mean() > 0.5:
        fk, fs = k[FACE].copy(), s[FACE].copy()
        fk[good] = (kq[FACE][good] - cq) * f + cp
        fs[good] = sq[FACE][good]
        fs[~good] = 0.0
        k[FACE], s[FACE] = fk, fs
    return k, s


def turn_away(p, away_from, amount):
    """Head turned away from a point: nose/eyes shift towards the far side and the facial landmarks fade out (from
    behind / the side the camera sees hair, not a face). amount 0..1."""
    if amount <= 0:
        return copy(p)
    k, s = copy(p)
    c, z = _face_frame(p)
    d = c - np.asarray(away_from, np.float32)
    d = d / (np.linalg.norm(d) + 1e-3)
    off = d * 0.35 * z * amount
    for i in (NOSE, REYE, LEYE):
        k[i] += off
    k[FACE] += off
    if amount > 0.5:
        s[FACE] = 0.0
        s[[REYE, LEYE]] = np.minimum(s[[REYE, LEYE]], 0.25)     # below the draw threshold: eyes hidden
    return k, s


def arms_to(p, q, w=1.0):
    """Blend p's arms (elbows, wrists, hands) towards q's arm pose, expressed relative to the shoulders."""
    k, s = copy(p)
    kq, _ = q
    for side, (sh, el, wr) in ARM.items():
        for j in (el, wr):
            tgt = kq[j] - kq[sh] + k[sh]
            k[j] = (1 - w) * k[j] + w * tgt
    return k, s


def near_arm(p, target):
    """'R' or 'L': the arm whose shoulder is closer to target."""
    k, _ = p
    t = np.asarray(target, np.float32)
    return "R" if np.linalg.norm(k[RSH] - t) <= np.linalg.norm(k[LSH] - t) else "L"


def step_lift(p, phase, stride=(14.0, -6.0)):
    """Lift/advance the ankles alternately for phase in 0..1 (two steps): a light walking cue while translating."""
    k, s = copy(p)
    a = np.sin(np.pi * np.clip(phase * 2, 0, 1))
    b = np.sin(np.pi * np.clip(phase * 2 - 1, 0, 1))
    k[RANK] += np.asarray(stride, np.float32) * a
    k[LANK] += np.asarray(stride, np.float32) * b
    return k, s


def lerp(p, q, a):
    """Joint-wise blend p -> q (a in 0..1); confidences: those of the nearer pose."""
    k = (1 - a) * p[0] + a * q[0]
    s = p[1] if a < 0.5 else q[1]
    return k.astype(np.float32), s.copy()


def ease(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def ramp(T, a, b):
    """0 before a, 1 after b, smooth in between."""
    return ease((T - a) / max(b - a, 1e-6))


def torso_angle(p):
    v = shoulders(p) - hips(p)
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def absent():
    return np.zeros((134, 2), np.float32), np.zeros(134, np.float32)
