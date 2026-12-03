"""Place a two-person InterGen motion on the GP02 platform and preview it from the real camera.

The pair is turned about the vertical and moved (no scaling) so that, at the first frame, its two people stand as
close as possible to two target foot pixels (who is who is chosen by the better fit), then every joint is projected
with scripts/gp02_camera.py.

  python scripts/place_motion.py --motion work/motion/grab_s1.npz --woman 672 352 --man 838 389 --out work/motion/grab_s1
-> {out}_placed.npz (world joints (T,2,22,3) at 16 fps, roles), {out}_preview.mp4, {out}_sheet.jpg
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp02_camera as cam  # noqa: E402

CHAIN = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
COL = {"woman": (230, 160, 60), "man": (40, 200, 240)}        # BGR: blue-ish woman, yellow man
PLATE = os.path.join(os.environ.get("SG_POC_V2", ""), "work", "plates", "plate.png")


def to_world(j):
    """InterGen (x, y up, z) -> GP02 world (x right, y forward, z up); a proper rotation."""
    return np.stack([j[..., 0], -j[..., 2], j[..., 1]], -1)


def place(J, tw, tm):
    """Rigid ground-plane fit of the two first-frame pelvis positions onto targets tw, tm (world xy)."""
    best = None
    for roles in ((0, 1), (1, 0)):                          # which InterGen person is the woman
        a, b = J[0, roles[0], 0, :2], J[0, roles[1], 0, :2]
        src_v, dst_v = b - a, tm - tw
        ang = np.arctan2(dst_v[1], dst_v[0]) - np.arctan2(src_v[1], src_v[0])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        t = (tw + tm) / 2 - R @ ((a + b) / 2)
        err = abs(np.linalg.norm(src_v) - np.linalg.norm(dst_v))
        if best is None or err < best[0]:
            best = (err, roles, R, t)
    _, roles, R, t = best
    out = J[:, list(roles)].copy()
    out[..., :2] = out[..., :2] @ R.T + t
    out[..., 2] -= out[..., 2].min()                        # feet on the ground
    return out, best[0]


def resample(J, src=30, dst=16):
    n = int(round(len(J) * dst / src))
    x = np.linspace(0, len(J) - 1, n)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, len(J) - 1)
    w = (x - i0)[:, None, None, None]
    return J[i0] * (1 - w) + J[i1] * w


def draw(img, J, roles=("woman", "man")):
    px, depth = cam.project(J)
    order = np.argsort([-depth[p].mean() for p in range(2)])  # far person first
    for p in order:
        for ch in CHAIN:
            for a, b in zip(ch[:-1], ch[1:]):
                cv2.line(img, tuple(px[p, a].astype(int)), tuple(px[p, b].astype(int)), COL[roles[p]], 3, cv2.LINE_AA)
        cv2.circle(img, tuple(px[p, 15].astype(int)), 9, COL[roles[p]], -1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--woman", type=float, nargs=2, required=True)
    ap.add_argument("--man", type=float, nargs=2, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    J = to_world(np.load(a.motion)["joints"])
    tw, tm = cam.ground_point(np.array(a.woman))[:2], cam.ground_point(np.array(a.man))[:2]
    P, err = place(J, tw, tm)
    P = resample(P)
    print(f"placed: spacing mismatch {err:.2f} m, {len(P)} frames at 16 fps", flush=True)
    np.savez(a.out + "_placed.npz", joints=P.astype(np.float32), roles=np.array(["woman", "man"]))
    plate = cv2.imread(PLATE)
    frames = [draw(plate.copy(), P[t]) for t in range(len(P))]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720",
                          "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                          a.out + "_preview.mp4"], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    px, _ = cam.project(P)
    x0, y0 = np.clip(px[..., 0].min() - 60, 0, 1280).astype(int), np.clip(px[..., 1].min() - 40, 0, 720).astype(int)
    x1, y1 = np.clip(px[..., 0].max() + 60, 0, 1280).astype(int), np.clip(px[..., 1].max() + 40, 0, 720).astype(int)
    picks = np.linspace(0, len(P) - 1, 8).astype(int)
    tiles = [cv2.putText(cv2.resize(frames[i][y0:y1, x0:x1], (300, int(300 * (y1 - y0) / (x1 - x0)))), f"{i}",
                         (5, 20), 0, 0.6, (0, 0, 255), 2) for i in picks]
    cv2.imwrite(a.out + "_sheet.jpg", np.concatenate(tiles, 1))


if __name__ == "__main__":
    main()
