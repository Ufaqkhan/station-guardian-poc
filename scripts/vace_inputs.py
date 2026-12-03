"""Build VACE inputs for one beat window: control video + mask (pose-driven repaint on the fixed real view).

VACE "repaint + control" composition (vace/annotators/composition.py): outside the mask the control video is the real
plate (kept), inside the mask it is the DWPose skeleton (generated). The mask is the people region of the delivered
take, grown so the new characters (other clothes and hair) fit.

  python scripts/vace_inputs.py --beat A15 --start 16 --frames 49 --grow 21 --shape sil --tag w16
  python scripts/vace_inputs.py --t0 1112 --frames 81 --tag T1112      # timeline mode (windows may cross beats)
Timeline mode uses the delivered 90 s master timeline: beat k (A01 = 0) supplies chain frames 1..80 as timeline
frames 80k .. 80k+79 (frame 0 of each beat repeats the previous beat's last frame), like assemble.py.
Writes work/vace/inputs/<beat>_<tag>.npz (control, mask, pose, plate window info) and a preview jpg.

--shape sil  dilated silhouette of both people (tight)
--shape box  per-person bounding box, grown (more freedom for different clothes / hair)
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sg_paths import ROOT  # noqa: E402

POC = os.environ.get("SG_POC_V2", ROOT)      # data of the delivered version (plate, chain clips, mattes)


def region_masks(alpha, grow, shape):
    m = alpha > 40
    k = np.ones((3, 3), np.uint8)
    out = np.zeros(m.shape, np.uint8)
    for t in range(len(m)):
        mt = cv2.morphologyEx(m[t].astype(np.uint8), cv2.MORPH_OPEN, k)
        if shape == "box":
            n, lab, st, _ = cv2.connectedComponentsWithStats(mt)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a < 150:
                    continue
                cv2.rectangle(out[t], (x - grow, y - grow), (x + w + grow, y + h + grow // 2), 1, -1)
        else:
            out[t] = cv2.dilate(mt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return out


def load_window(src):
    """Frames, people alpha, SAM3 instance labels and ground homographies for [(beat, frame), ...]."""
    from assemble import read_frames
    cache = {}
    fr, al, inst, Hs = [], [], [], []
    for b, f in src:
        if b not in cache:
            lock = os.path.join(POC, "work", "lock", b)
            ip = os.path.join(lock, "instances.npz")
            cache[b] = (read_frames(os.path.join(POC, "chain", f"{b}.mkv")),
                        np.load(os.path.join(lock, "matte.npz"))["alpha"],
                        np.load(ip)["labels"] if os.path.exists(ip) else None,
                        np.load(os.path.join(lock, "homographies.npy")) if os.path.exists(ip) else None)
        c = cache[b]
        assert f < len(c[0]), f"{b} has no frame {f}"
        fr.append(c[0][f])
        al.append(c[1][f])
        inst.append(None if c[2] is None else c[2][f])
        Hs.append(None if c[3] is None else c[3][f])
    return np.stack(fr), np.stack(al), inst, Hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beat", default=None)
    ap.add_argument("--t0", type=int, default=None, help="timeline mode: first master-timeline frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=49, help="4k+1 (VAE): 33, 49, 65, 81")
    ap.add_argument("--grow", type=int, default=21)
    ap.add_argument("--shape", choices=["sil", "box"], default="sil")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    assert (a.frames - 1) % 4 == 0, "frames must be 4k+1"
    assert (a.beat is None) != (a.t0 is None), "give --beat or --t0"
    import vace_pose

    if a.t0 is not None:
        import story
        ids = [b["id"] for b in story.BEATS]
        src = [(ids[T // 80], T % 80 + 1) for T in range(a.t0, a.t0 + a.frames)]
        assert a.t0 >= 0 and a.t0 + a.frames <= 80 * len(ids), "window outside the timeline"
    else:
        src = [(a.beat, f) for f in range(a.start, a.start + a.frames)]
    fr, al, inst, Hs = load_window(src)
    plate = cv2.cvtColor(cv2.imread(os.path.join(POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    H, W = plate.shape[:2]
    model = vace_pose.load()
    pose, kps, scs = [], [], []
    for t in range(len(fr)):
        boxes = vace_pose.person_boxes(inst[t], Hs[t], W, H) if inst[t] is not None else []
        if boxes:      # per-person boxes from the SAM3 instances: overlapping people still get two skeletons
            kp, sc = vace_pose.estimate_boxes(model, fr[t], boxes)
        else:
            region = cv2.dilate((al[t] > 40).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            kp, sc = vace_pose.estimate(model, fr[t], region)
        pose.append(vace_pose.draw(kp, sc, H, W))
        kps.append(kp)
        scs.append(sc)
    pose = np.stack(pose)
    M = region_masks(al, a.grow, a.shape)
    control = np.where(M[..., None] > 0, pose, plate[None])
    beats = list(dict.fromkeys(b for b, _ in src))
    main_beat = max(beats, key=lambda b: sum(x == b for x, _ in src))
    tag = a.tag or (f"s{a.start}_n{a.frames}_{a.shape}{a.grow}" if a.t0 is None else f"n{a.frames}_{a.shape}{a.grow}")
    stem = f"{a.beat}_{tag}" if a.t0 is None else f"T{a.t0:04d}_{tag}"
    out = os.path.join(ROOT, "work", "vace", "inputs", f"{stem}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, control=control.astype(np.uint8), mask=(M * 255).astype(np.uint8), pose=pose,
                        kp=np.stack(kps), sc=np.stack(scs), src_frames=np.array([f for _, f in src]),
                        src_beat=np.array([b for b, _ in src]), beat=main_beat, beats=np.array(beats),
                        t0=-1 if a.t0 is None else a.t0)
    prev = [np.concatenate([fr[t], control[t]], 0) for t in (0, len(fr) // 2, len(fr) - 1)]
    cv2.imwrite(out[:-4] + "_preview.jpg", cv2.cvtColor(cv2.resize(np.concatenate(prev, 1), None, fx=0.5, fy=0.5),
                                                        cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    found = (np.stack(scs)[..., :18] > 0.3).sum(-1) >= 6
    print(f"{out}: {a.frames} frames from {a.start}, mask cover {M.mean():.3f}, "
          f"people found per frame {np.bincount(found.sum(1), minlength=3).tolist()}")


if __name__ == "__main__":
    main()
