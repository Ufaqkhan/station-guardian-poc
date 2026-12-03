"""v5 choreography: 1440 frames (90 s) of driving skeletons for the woman (person 0) and the man (person 1), built
from story_v5.py's staging. Motion of the delivered takes is reused where it was good (walk-in, sitting down, rising,
walking away, final stand-off) and the escalation is authored on top of real poses (no reclining, heads apart,
standing grab and shove).

  python scripts/v5/choreo_v5.py track     # -> work/v5/track.npz (kp, sc per frame and person) + preview sheet
  python scripts/v5/choreo_v5.py windows   # -> work/vace/inputs/V5_T<t0>.npz (VACE control + mask per window)
  python scripts/v5/choreo_v5.py video     # skeleton preview video work/v5/track_preview.mp4

Old-take track: work/v5/oldtrack.npz (role-labelled DWPose of the delivered takes on the 1440-frame timeline).
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import poseops as P  # noqa: E402
import story_v5  # noqa: E402
from sg_paths import ROOT  # noqa: E402

W, M = 0, 1
N = 1440
POC = os.environ.get("SG_POC_V2", ROOT)


def load_old():
    o = np.load(os.path.join(ROOT, "work", "v5", "oldtrack.npz"))
    return o["kp"], o["sc"]


class Track:
    def __init__(self):
        self.kp = np.zeros((N, 2, 134, 2), np.float32)
        self.sc = np.zeros((N, 2, 134), np.float32)

    def get(self, T, who):
        return self.kp[T, who].copy(), self.sc[T, who].copy()

    def set(self, T, who, p):
        self.kp[T, who], self.sc[T, who] = p


def pingpong(i, n):
    i = i % (2 * n - 2)
    return i if i < n else 2 * n - 2 - i


def clip(old, who, Ta, Tb, n_out):
    """Old frames Ta..Tb resampled to n_out frames (linear in time)."""
    kp, sc = old
    out = []
    for j in range(n_out):
        x = Ta + (Tb - Ta) * j / max(n_out - 1, 1)
        a, f = int(np.floor(x)), x - np.floor(x)
        b = min(a + 1, Tb)
        out.append(P.lerp((kp[a, who], sc[a, who]), (kp[b, who], sc[b, who]), f))
    return out


def reroot(poses, start, end=None, anchor=P.feet):
    """Keep each pose's shape, move its anchor (feet) along a straight path start -> end (perspective-scaled);
    the clip's own anchor motion is replaced (end None: keep the clip's own displacement, offset to start)."""
    a0 = anchor(poses[0])
    n = len(poses)
    out = []
    for j, p in enumerate(poses):
        if end is None:
            tgt = np.asarray(start, np.float32) + (anchor(p) - a0)
        else:
            a = P.ease(j / max(n - 1, 1))
            tgt = (1 - a) * np.asarray(start, np.float32) + a * np.asarray(end, np.float32)
        out.append(P.move_to(p, tgt, anchor_fn=anchor))
    return out


def upright(p, target=18.0, keep=0.2):
    ang = P.torso_angle(p)
    return P.lean(p, (target + keep * (ang - target)) - ang, keep_wrists=True) if ang > target else p


def blend_into(track, who, T0, n=8):
    """Smooth a discontinuity at T0: blend frames T0-n..T0+n towards a straight interpolation across the cut."""
    a, b = max(T0 - n, 0), min(T0 + n, N - 1)
    pa, pb = track.get(a, who), track.get(b, who)
    if pa[1][P.NECK] < 0.3 or pb[1][P.NECK] < 0.3:
        return
    for T in range(a + 1, b):
        w = 1 - abs(T - T0) / n                     # 1 at the cut, 0 at the ends
        lin = P.lerp(pa, pb, (T - a) / (b - a))
        track.set(T, who, P.lerp(track.get(T, who), lin, 0.8 * w))


def build():
    old = load_old()
    okp, osc = old
    tr = Track()
    o = lambda T, who: (okp[T, who].copy(), osc[T, who].copy())  # noqa: E731

    # ---- A01-A06 (T0-479): the takes; his seated frames turned upright --------------------------------------------
    # His walk-in: the take stood still mid-walkway for 2.5 s (old T208-248), against "walks past ... without
    # stopping"; cut 32 of those frames (old 210 -> 242: the best-matching pair) and spend them standing over her
    # by the bench before he sits (A04), by slowing the take's short stand there (old 304-316).
    def man_src(T):
        if T <= 210:
            return float(T)
        if T < 272:
            return T + 32.0
        if T < 316:
            return 304 + 12 * (T - 272) / 44
        return float(T)

    for T in range(0, 480):
        tr.set(T, W, o(T, W))
        x = man_src(T)
        a = int(np.floor(x))
        p = P.lerp(o(a, M), o(min(a + 1, N - 1), M), x - a)
        if 250 <= T < 330 and p[0][P.LWR][1] < p[0][P.LSH][1]:
            # his far arm is hidden behind him here and DWPose put it above his head (harmless for the take's
            # 0.5 s, not for the slowed 2.6 s stand): let it hang at his side as just before
            k_, s_ = p
            k_[P.LEL] = k_[P.LSH] + np.array([3.0, 53.0], np.float32)
            k_[P.LWR] = k_[P.LEL] + np.array([9.0, 38.0], np.float32)
            s_[[P.LEL, P.LWR]] = 0.6
        if T >= 330 and p[1][P.NECK] > 0.3:
            p = upright(p)
        tr.set(T, M, p)
    blend_into(tr, M, 211, n=8)

    # A05 sit-down: in the take he sits down right in front of her and DWPose merged the two (her track copies his
    # body for T327-367, heads swap, her legs garbled from T321). Rebuild it: she stays seated with her phone (eased
    # between her clean poses either side); he goes from his clean standing pose to his clean seated pose, leaning
    # forward as he lowers himself.
    wa, wb = tr.get(318, W), tr.get(393, W)                  # (her face is mis-detected till ~T390)
    for T in range(319, 393):
        tr.set(T, W, P.lerp(wa, wb, P.ease((T - 318) / 75)))
    ma, mb = tr.get(321, M), tr.get(373, M)
    for T in range(322, 373):
        u = (T - 321) / 52
        tr.set(T, M, P.lean(P.lerp(ma, mb, P.ease(u)), -35.0 * np.sin(np.pi * u)))   # bends well forward (take)

    # ---- A07-A11 (T480-879): seated escalation, authored on an idle loop of A06 ------------------------------------
    for T in range(480, 800):
        # idle loop over the take's clean middle (old T408-468: faces at both ends are mis-detected), entered at
        # its end so it runs on backwards from A06
        src = 408 + pingpong(T - 480 + 60, 61)
        w, m = upright(o(src, W), keep=0.5), upright(o(src, M))
        # No sliding along the bench: with both seated bodies translating, VACE swapped who sits in front in all 6
        # seeds of window 9 (v5). They keep their seats; the escalation is body language.
        # A07: he leans in from the waist, she leans away (both towards the far end of the bench); A09: further
        m = P.lean(m, -12 * P.ramp(T, 484, 506) - 8 * P.ramp(T, 652, 690), keep_wrists=False)
        w = P.lean(w, -9 * P.ramp(T, 494, 516) - 7 * P.ramp(T, 662, 700), keep_wrists=True)
        # A08: his near (right) hand gestures at her phone and comes near her arm, then back
        g = P.ramp(T, 566, 584) - P.ramp(T, 606, 626)
        if g > 0:
            tgt = w[0][P.LWR] + np.array([22.0, 10.0], np.float32)
            m = P.reach(m, "R", tgt, w=0.85 * g)
        # her bag to her lap (A08): her near (left) hand across to her lap
        b = P.ramp(T, 596, 616)
        if b > 0:
            lap = P.hips(w) + np.array([-38.0, 4.0], np.float32)
            w = P.reach(w, "L", lap, w=0.8 * b)
        # A10: she sits rigid, looking down at her phone (as generated in window 10)
        tr.set(T, W, w)
        tr.set(T, M, m)
    blend_into(tr, W, 480)
    blend_into(tr, M, 480)

    # ---- A11 (T800-879): she stands up to leave and steps away from the bench; he gets straight up after her ------
    # (No touch while seated: from this camera the pair overlap and every seated touch made the generator swap them,
    # windows 10-11. The first touch is the standing grab in A12.)
    w_end, m_end = tr.get(799, W), tr.get(799, M)
    rise = clip(old, W, 1204, 1222, 30)                          # the take's rise (18 frames -> 30: unhurried)
    rise = reroot(rise, P.hips(w_end), anchor=P.hips)            # from her seat, keeping the clip's own rise
    step = clip(old, W, 1222, 1230, 16)                          # one step away from the bench
    step = reroot(step, P.feet(rise[-1]), anchor=P.feet)
    m_up = clip(old, M, 1276, 1300, 26)                          # his rise; feet stay put while he stands
    m_up = reroot(m_up, P.feet(m_end), P.feet(m_end), anchor=P.feet)
    for T in range(800, 880):
        if T < 810:
            w = P.lerp(w_end, rise[0], P.ramp(T, 800, 810))
        elif T < 840:
            w = rise[T - 810]
        elif T < 856:
            w = step[T - 840]
        else:                                                    # settles into a standing pose, weight back
            w = P.lerp(step[-1], P.move_to(o(1262, W), P.feet(step[-1])), P.ramp(T, 856, 872))
        if T < 836:
            m = m_end
        elif T < 862:
            m = P.lerp(m_end, m_up[T - 836], P.ramp(T, 836, 842))
        else:
            m = m_up[-1]
        tr.set(T, W, w)
        tr.set(T, M, m)

    # ---- A12-A14 (T880-1119), r3 re-staging (2026-11-19). r2: her hand went to his hand (two upright people, arms
    # meeting in the middle) = a handshake. A forearm grip was tried first (r3a): at this size the generator still
    # drew hands meeting. Now the contact is on HER BODY: she walks away and he grabs her UPPER ARM from behind, so
    # his hand is near her shoulder, far from her hand. Then two yanks with her free hand pushing his hand off her
    # arm, then he drags her closer and leans in while she leans back, free hand against his chest.
    def grip_upper(w, m, sw, sm, frac=0.3, pullback=1.0, w_amt=1.0):
        """His hand `sm` on her upper arm near the shoulder, his arm straight across the gap; her arm `sw` swings
        FORWARD, away from him, so no limb of hers lies along his (r3b: when his arm overlapped her near arm the
        generator drew it as hers - arm-in-arm). If his arm cannot reach, he is moved closer (a small step)."""
        sh_w = w[0][P.ARM[sw][0]]
        side = 1.0 if P.chest(m)[0] > sh_w[0] else -1.0
        lw = sum(P.bones(w, sw))
        v = np.array([-0.45 * side, 1.0], np.float32)             # down and away from him
        v /= np.linalg.norm(v)
        w = P.reach(w, sw, sh_w + 0.88 * lw * v, w=pullback * w_amt)
        U = sh_w + frac * (w[0][P.ARM[sw][1]] - sh_w)              # mid upper arm
        lm = sum(P.bones(m, sm))
        sh_m = m[0][P.ARM[sm][0]]
        d = U - sh_m
        dist = float(np.linalg.norm(d))
        if dist > 0.95 * lm:
            m = P.move(m, d * (1 - 0.95 * lm / dist) * w_amt)
            sh_m = m[0][P.ARM[sm][0]]
        m = P.reach(m, sm, U, w=w_amt, elbow_hint=0.5 * (sh_m + U) + np.array([0.0, 6.0], np.float32))
        return w, m, U

    w_hold, m_st0 = tr.get(879, W), tr.get(879, M)
    Fw0 = P.feet(w_hold)
    # her walk away = the take's own walk-away stride (old T1222-1250, as in A16), heading down-left towards
    # (560, 470); he catches up on her right, slightly behind (side by side, bodies apart: no overlap/swap)
    head_to = np.array([560.0, 470.0], np.float32) - Fw0
    Fw = Fw0 + 70.0 * head_to / np.linalg.norm(head_to)
    walk_a = clip(old, W, 1226, 1236, 24)                       # walking towards the camera, face visible
    walk_a = reroot(walk_a, Fw0, Fw)
    Fm = Fw + np.array([108.0, -14.0], np.float32)             # r3c: arm's length behind her (r3b 78: merged)
    m_tmpl = P.move_to(o(1330, M), Fm)                           # standing, facing her, near arm out
    side_w = side_m = None
    # A12 (T880-959): she walks away; he catches up and grabs her upper arm; she is held mid-stride, leaning away
    for T in range(880, 960):
        a = P.ramp(T, 882, 904)
        m = P.lerp(m_st0, P.move_to(m_tmpl, (1 - a) * P.feet(m_st0) + a * Fm), P.ramp(T, 882, 892))
        m = P.step_lift(m, np.clip((T - 882) / 22.0, 0, 1))
        j = min(T - 880, len(walk_a) - 1)                         # walks, then held mid-stride (grabbed at ~T900)
        w = walk_a[j]
        if T < 890:
            w = P.lerp(w_hold, w, P.ramp(T, 880, 890))
        yank = P.ramp(T, 930, 938) - P.ramp(T, 944, 956)          # one hard yank back towards him
        w = P.move(w, (9.0 * yank, -3.0 * yank))
        w = P.lean(w, -9 * P.ramp(T, 904, 916) + 6 * yank, keep_wrists=False)
        grab = P.ramp(T, 898, 906)                                # (face visible: she looks ahead, away from him)
        if side_w is None and T >= 896:
            side_w, side_m = P.near_arm(w, P.chest(m)), P.near_arm(m, P.chest(w))
        if grab > 0:
            m = P.lean(m, -4 * grab + 6 * yank, keep_wrists=False)  # leans in to grab, back when yanking
            w, m, _ = grip_upper(w, m, side_w, side_m, w_amt=grab)
        tr.set(T, W, w)
        tr.set(T, M, m)

    # A13 (T960-1039): two more yanks; she pulls away against the grip and pushes his hand off her arm
    w_g, m_g = tr.get(959, W), tr.get(959, M)
    free_w = "L" if side_w == "R" else "R"
    for T in range(960, 1040):
        tug = 0.5 * (1 - np.cos(2 * np.pi * (T - 960) / 40.0))  # 1 = he has yanked her towards him
        w = P.move(w_g, (10.0 * tug, 2.0 * tug))
        w = P.lean(w, 7.0 * tug, keep_wrists=False)               # yanked upright, then leaning away again
        m = P.lean(m_g, 5.0 * tug, keep_wrists=False)
        w, m, U = grip_upper(w, m, side_w, side_m)
        off = P.ramp(T, 972, 990)
        if off > 0:                                               # her free hand across her body to his hand
            w = P.reach(w, free_w, U + np.array([-6.0, 4.0], np.float32), w=0.9 * off)
        tr.set(T, W, w)
        tr.set(T, M, m)

    # A14 (T1040-1119): he drags her closer and pushes his face towards hers; she leans back as far as she can,
    # head turned away, free hand pushing against his chest (her two-hand shove follows in A15)
    w_a, m_a = tr.get(1039, W), tr.get(1039, M)
    for T in range(1040, 1120):
        pull = P.ramp(T, 1046, 1062)
        lean_in = P.ramp(T, 1058, 1080) - 0.6 * P.ramp(T, 1104, 1118)
        idle = P.move_to(o(1330 + pingpong(T - 1040, 12), M), P.feet(m_a))
        m = P.lerp(m_a, idle, 0.5)
        m = P.lean(m, -12 * lean_in, keep_wrists=False)                 # his neck towards her (left on screen)
        w = P.move(w_a, (14.0 * pull, 3.0 * pull))                       # pulled half a step towards him
        w = P.lean(w, -10 * P.ramp(T, 1056, 1078), keep_wrists=False)   # leaning back away from him
        w = P.turn_away(w, P.head(m), P.ramp(T, 1050, 1062))            # turns her head hard away as he leans in
        w, m, U = grip_upper(w, m, side_w, side_m)
        w = P.reach(w, free_w, P.chest(m) + np.array([-10.0, 6.0], np.float32), w=P.ramp(T, 1060, 1078))
        tr.set(T, W, w)
        tr.set(T, M, m)

    # ---- A15 (T1120-1199): she wrenches free, turns to him and shoves him in the chest; he stumbles back ----------
    w_s, m_s = tr.get(1119, W), tr.get(1119, M)
    F_end = np.array([1031.0, 457.0], np.float32)                # where the take's stand-off (A17) has him
    face_him = o(1310, W)                                        # her head turned towards him
    for T in range(1120, 1200):
        free = P.ramp(T, 1120, 1128)
        turn = P.ramp(T, 1122, 1132)
        push = P.ramp(T, 1130, 1138) - P.ramp(T, 1154, 1168)
        back = P.ramp(T, 1136, 1172)
        # her: straighten up, face him, step in and push with both hands, arms straight; then step back
        w = P.lean(w_s, 4 * turn + 4 * push, keep_wrists=False)       # r3: he is close; was 12/8 (bodies merged)
        w = P.turn_away(w, P.head(m_s), 1.0 - turn)
        w = P.arms_to(w, face_him, w=P.ramp(T, 1160, 1176))           # hands back down after the shove
        w = P.move(w, (-40.0 * P.ramp(T, 1164, 1190), 0.0))   # r3: he is already close, no step in for the shove
        # him: grip released, staggers back two steps to F_end, torso tipped back then recovering, arms out
        Fm = (1 - back) * P.feet(m_s) + back * F_end
        m = P.move_to(m_s, Fm)
        m = P.step_lift(m, np.clip((T - 1136) / 36.0, 0, 1), stride=(20.0, -8.0))
        m = P.lean(m, 16 * (P.ramp(T, 1134, 1144) - P.ramp(T, 1156, 1180)), keep_wrists=False)
        side_m = P.near_arm(m, P.chest(w))
        far_m = "L" if side_m == "R" else "R"
        m = P.reach(m, side_m, P.shoulders(m) + np.array([-50.0, 45.0], np.float32), w=free)
        m = P.reach(m, far_m, P.shoulders(m) + np.array([60.0, 50.0], np.float32), w=P.ramp(T, 1138, 1150))
        if push > 0:
            ch = P.chest(m)
            w = P.reach(w, "L", ch + np.array([-4.0, -8.0], np.float32), w=push)
            w = P.reach(w, "R", ch + np.array([-8.0, 10.0], np.float32), w=push)
        tr.set(T, W, w)
        tr.set(T, M, m)

    # ---- A16 (T1200-1279): she hurries away up the platform and turns to face him; he stays, arms out ------------
    w_a, m_a = tr.get(1199, W), tr.get(1199, M)
    walk = clip(old, W, 1222, 1250, 46)
    walk = reroot(walk, P.feet(w_a), np.array([560.0, 470.0], np.float32))
    turn = clip(old, W, 1250, 1279, 34)
    turn = reroot(turn, np.array([560.0, 470.0], np.float32), P.feet(o(1279, W)))
    for T in range(1200, 1280):
        j = T - 1200
        w = walk[j] if j < 46 else turn[j - 46]
        if j < 10:
            w = P.lerp(w_a, w, P.ramp(T, 1200, 1210))
        idle = P.move_to(o(1300 + pingpong(j, 20), M), P.feet(m_a))
        m = P.lerp(m_a, idle, P.ramp(T, 1200, 1216))
        tr.set(T, W, w)
        tr.set(T, M, m)

    # ---- A17-A18 (T1280-1439): the take's stand-off; he is already standing (the take has him rising till T1300) --
    for T in range(1280, N):
        tr.set(T, W, o(T, W))
        if T < 1300:
            m = P.lerp(tr.get(1279, M), o(1300, M), P.ramp(T, 1280, 1300))
        else:
            m = o(T, M)
        tr.set(T, M, m)

    # r3: her head turned away (walk clip + turn_away + lean) drifted up to 55 px from her neck at 55-75 s (a long
    # sideways "neck"); cap nose-neck at 26 px, moving head and face points together
    for T in range(880, 1200):
        k, s_ = tr.get(T, W)
        d = k[P.NOSE] - k[P.NECK]
        n = float(np.linalg.norm(d))
        if n > 26.0:
            off = d * (1 - 26.0 / n)
            k[P.HEAD] -= off
            k[P.FACE] -= off
            tr.set(T, W, (k, s_))
    for T0 in (480, 800, 880, 960, 1040, 1120, 1200, 1280):
        blend_into(tr, W, T0, n=4)
        blend_into(tr, M, T0, n=4)
    face_fix(tr)
    headgap(tr)
    occlude(tr, 321, 842, legs_hidden=(600, 810))
    return tr


def occlude(tr, T0, T1, win=6, legs_hidden=(600, 880)):
    """Depth order on the bench (A05-A11): whoever is nearer the camera (feet lower in the image) hides the other's
    limbs behind his/her body, as DWPose on real footage would. Full overlapping skeletons made the generator seat him
    in her place (v5 window 4, first try); v4, whose take skeletons had her legs hidden, rendered the sit-down
    cleanly. Only elbows, wrists, knees and ankles are hidden (head, neck, shoulders and hips stay, so the torso keeps
    its shape), and each point's hidden/visible state is a majority over +-win frames (no blinking limbs)."""
    LIMB_PTS = [P.REL, P.RWR, P.LEL, P.LWR, P.RKNEE, P.RANK, P.LKNEE, P.LANK]
    n = T1 - T0
    raw = np.zeros((n, len(LIMB_PTS)), bool)
    backs = np.full(n, -1)
    for j, T in enumerate(range(T0, T1)):
        w, m = tr.get(T, W), tr.get(T, M)
        if w[1][P.NECK] < 0.3 or m[1][P.NECK] < 0.3:
            continue
        front, back = (M, W) if P.feet(m)[1] >= P.feet(w)[1] else (W, M)
        backs[j] = back
        kf, sf = tr.get(T, front)
        kb, sb = tr.get(T, back)
        h = P.height(P.feet((kf, sf))[1])
        body = np.zeros((720, 1280), np.uint8)
        lw = max(int(0.06 * h), 6)
        for a, b in [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (1, 11), (8, 9), (9, 10), (11, 12),
                     (12, 13), (8, 11), (2, 8), (5, 11)]:
            if sf[a] > 0.3 and sf[b] > 0.3:
                cv2.line(body, tuple(int(v) for v in kf[a]), tuple(int(v) for v in kf[b]), 255, lw)
        tor = [kf[i] for i in (2, 5, 11, 8) if sf[i] > 0.3]
        if len(tor) == 4:
            cv2.fillConvexPoly(body, np.array(tor).round().astype(np.int32), 255)
        for c, i in enumerate(LIMB_PTS):
            x, y = (int(round(v)) for v in kb[i])
            raw[j, c] = sb[i] > 0.3 and 0 <= x < 1280 and 0 <= y < 720 and body[y, x] > 0
    n_hidden = 0
    for j, T in enumerate(range(T0, T1)):
        if backs[j] < 0:
            continue
        lo, hi = max(0, j - win), min(n, j + win + 1)
        same = backs[lo:hi] == backs[j]
        hide = raw[lo:hi][same].mean(0) > 0.5
        kb, sb = tr.get(T, backs[j])
        if legs_hidden[0] <= T < legs_hidden[1]:        # seated side by side: the back person's lower legs stay
            hide = hide | np.isin(LIMB_PTS, [P.RKNEE, P.RANK, P.LKNEE, P.LANK])   # behind (v5 w9: they reappeared
        for c, i in enumerate(LIMB_PTS):                # over his lap and the generator swapped their sweaters)
            if hide[c] and sb[i] > 0.3:
                sb[i] = 0.0
                n_hidden += 1
        for wr, hand in ((P.RWR, slice(113, 134)), (P.LWR, slice(92, 113))):
            if sb[wr] <= 0.3:
                sb[hand] = 0.0
        tr.set(T, backs[j], (kb, sb))
    print(f"occlude T{T0}-{T1}: {n_hidden} limb points hidden", flush=True)


def face_fix(tr, win=24, hi=1.35, lo=0.65, reach=40, hi_global=1.8):
    """The takes' DWPose sometimes spreads a face over twice its size (merged with the other person's face, or one
    stray point) - the kind of input that grows extra heads. Per person: drop stray face points (> 2.5x the median
    radius from the face centre); a face whose size is off its +-win-frame median by more than hi/lo is replaced by
    the nearest good face (moved to this frame's nose, scaled by the perspective law). Hidden faces (turn_away) are
    left alone."""
    for who in (W, M):
        z = np.full(N, np.nan, np.float32)
        for T in range(N):
            k, s = tr.get(T, who)
            good = s[P.FACE] > 0.3
            if good.sum() < 20:
                continue
            f = k[P.FACE]
            c = np.median(f[good], 0)
            r = np.linalg.norm(f - c, axis=1)
            rm = float(np.median(r[good]))
            stray = good & (r > 2.5 * max(rm, 2.0))
            if stray.any():
                s[24:92][stray] = 0.0
                tr.set(T, who, (k, s))
                good = good & ~stray
            fg = f[good]
            z[T] = float(np.linalg.norm(fg.max(0) - fg.min(0)))
        hgt = np.array([P.height(P.feet(tr.get(T, who))[1]) for T in range(N)], np.float32)
        zn_med = np.nanmedian(z / hgt)                        # usual face size per unit body height
        bad = np.zeros(N, bool)
        for T in np.nonzero(~np.isnan(z))[0]:
            med = np.nanmedian(z[max(0, T - win): T + win + 1])
            bad[T] = z[T] > hi * med or z[T] < lo * med or z[T] / hgt[T] > hi_global * zn_med
        good_idx = np.nonzero(~np.isnan(z) & ~bad)[0]
        for T in np.nonzero(bad)[0]:
            near = good_idx[np.abs(good_idx - T) <= reach]
            k, s = tr.get(T, who)
            if len(near) == 0:
                s[P.FACE] = 0.0                                   # no good face nearby: hide it
                tr.set(T, who, (k, s))
                continue
            g = int(near[np.argmin(np.abs(near - T) + 0.5 * (near > T))])   # nearest, earlier preferred
            kg, sg = tr.get(g, who)
            a = P.NOSE if s[P.NOSE] > 0.3 and sg[P.NOSE] > 0.3 else P.NECK
            f = P.height(P.feet((k, s))[1]) / P.height(P.feet((kg, sg))[1])
            k[P.FACE] = (kg[P.FACE] - kg[a]) * f + k[a]
            s[P.FACE] = sg[P.FACE]
            tr.set(T, who, (k, s))
        print(f"face_fix {'WM'[who]}: {int(bad.sum())} faces replaced: {np.nonzero(bad)[0].tolist()}", flush=True)


def headgap(tr, share_w=0.6):
    """Faces never touch: heads at least ~one head-width apart beyond touching (gap measured centre to centre in
    units of his face size: 1.9 seated side by side, 2.4 standing face to face where he leans in), pushed apart
    60 % by her leaning away and 40 % by him, each move capped at 0.8 face sizes (no detached heads)."""
    for T in range(N):
        w, m = tr.get(T, W), tr.get(T, M)
        if w[1][P.NECK] < 0.3 or m[1][P.NECK] < 0.3:
            continue
        hw, hm = P.head(w), P.head(m)
        _, z = P._face_frame(m)
        z = float(np.clip(z, 25, 60))
        seated = T < 920
        need = (1.9 if seated else 2.4) * z
        v = hm - hw
        d = float(np.linalg.norm(v))
        if d < need:
            u = v / d if d > 1e-3 else np.array([1.0, 0.0], np.float32)
            dm = min((need - d) * (1 - share_w), 0.8 * z)
            dw = min((need - d) * share_w, 0.8 * z)
            tr.set(T, M, P.shift_head(m, u * dm))
            tr.set(T, W, P.shift_head(w, -u * dw))


def person_mask(p, H=720, Wd=1280):
    k, s = p
    m = np.zeros((H, Wd), np.uint8)
    if s[P.NECK] < 0.3 and (s[:18] > 0.3).sum() < 4:
        return m
    h = P.height(P.feet(p)[1])
    lw = max(int(0.075 * h), 6)
    limbs = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (1, 11), (8, 9), (9, 10), (11, 12), (12, 13),
             (8, 11), (2, 8), (5, 11)]
    for a, b in limbs:
        if s[a] > 0.3 and s[b] > 0.3:
            cv2.line(m, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), 255, lw)
    tor = [k[i] for i in (2, 5, 11, 8) if s[i] > 0.3]
    if len(tor) == 4:
        cv2.fillConvexPoly(m, np.array(tor).round().astype(np.int32), 255)
    hc = P.head(p)
    cv2.circle(m, tuple(int(v) for v in hc), max(int(0.075 * h), 8), 255, -1)
    return m


def masks(tr, grow=21, tpad=2):
    H, Wd = 720, 1280
    base = np.zeros((N, H, Wd), np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    for T in range(N):
        m = np.maximum(person_mask(tr.get(T, W)), person_mask(tr.get(T, M)))
        base[T] = cv2.dilate(m, ker)
    out = base.copy()
    for T in range(N):
        out[T] = base[max(0, T - tpad): T + tpad + 1].max(0)
    return out


def save_track(tr):
    np.savez_compressed(os.path.join(ROOT, "work", "v5", "track.npz"), kp=tr.kp, sc=tr.sc,
                        roles=np.array(["woman", "man"]))


def load_track():
    d = np.load(os.path.join(ROOT, "work", "v5", "track.npz"))
    tr = Track()
    tr.kp, tr.sc = d["kp"], d["sc"]
    return tr


DEPTH_DRAW = (321, 842)        # bench section (until she has risen): he is in front of her


def render_pose(tr, T):
    """VACE pose drawing. On the bench (DEPTH_DRAW) the person behind is drawn first and the one in front on top:
    VACE's own drawing goes limb by limb across people, which put her leg lines over his arms and lap."""
    import vace_pose
    if DEPTH_DRAW[0] <= T < DEPTH_DRAW[1]:
        back = vace_pose.draw(tr.kp[T][[W]], tr.sc[T][[W]], 720, 1280)
        front = vace_pose.draw(tr.kp[T][[M]], tr.sc[T][[M]], 720, 1280)
        return np.where(front.max(-1, keepdims=True) > 0, front, back)
    return vace_pose.draw(tr.kp[T], tr.sc[T], 720, 1280)


def do_windows(tr):
    import vace_chain
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    Mk = masks(tr)
    ids = [b["id"] for b in story_v5.BEATS]
    for t0 in vace_chain.windows():
        sl = slice(t0, t0 + 81)
        pose = np.stack([render_pose(tr, T) for T in range(t0, t0 + 81)])
        mask = Mk[sl]
        control = np.where(mask[..., None] > 127, pose, plate[None]).astype(np.uint8)
        beats = [b for b in ids if sum(ids[T // 80] == b for T in range(t0, t0 + 81)) >= 8]
        main = max(beats, key=lambda b: sum(ids[T // 80] == b for T in range(t0, t0 + 81)))
        out = os.path.join(ROOT, "work", "vace", "inputs", f"V5_T{t0:04d}.npz")
        if os.path.exists(out):                     # unchanged windows are not rewritten (the worker may read them)
            old = np.load(out)
            if all(np.array_equal(old[k], v) for k, v in (("kp", tr.kp[sl]), ("sc", tr.sc[sl]), ("mask", mask))):
                print("unchanged", os.path.basename(out), flush=True)
                continue
        tmp = out[:-4] + ".tmp.npz"                 # atomic: write aside, then rename over
        np.savez_compressed(tmp, control=control, mask=mask, pose=pose, kp=tr.kp[sl], sc=tr.sc[sl],
                            roles=np.array(["woman", "man"]), t0=t0, beat=main, beats=np.array(beats),
                            src_frames=np.arange(t0, t0 + 81))
        os.replace(tmp, out)
        print("wrote", os.path.basename(out), beats, flush=True)


def do_video(tr, path=None):
    path = path or os.path.join(ROOT, "work", "v5", "track_preview.mp4")
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                           "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", path],
                          stdin=subprocess.PIPE)
    ids = [b["id"] for b in story_v5.BEATS]
    for T in range(N):
        pose = render_pose(tr, T)
        f = np.where(pose.max(-1, keepdims=True) > 0, pose, (plate * 0.45).astype(np.uint8))
        cv2.putText(f, f"{ids[T // 80]}  T{T}  {T / 16:5.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        pr.stdin.write(np.ascontiguousarray(f).tobytes())
    pr.stdin.close()
    pr.wait()
    print("wrote", path)


def do_sheet(tr, ts, path):
    tiles = []
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    for T in ts:
        pose = render_pose(tr, T)
        f = np.where(pose.max(-1, keepdims=True) > 0, pose, (plate * 0.45).astype(np.uint8))
        t = cv2.resize(f[0:620, 380:1180], (320, 248))
        cv2.putText(t, f"T{T} {T / 16:.1f}s", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
    cv2.imwrite(path, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "track":
        tr = build()
        save_track(tr)
        do_sheet(tr, list(range(440, 1300, 36)), os.path.join(ROOT, "work", "v5", "track_sheet.jpg"))
    elif cmd == "windows":
        do_windows(load_track())
    elif cmd == "video":
        do_video(load_track())
    elif cmd == "sheet":
        a, b, st = (int(x) for x in sys.argv[2:5])
        do_sheet(load_track(), list(range(a, b, st)), sys.argv[5])
