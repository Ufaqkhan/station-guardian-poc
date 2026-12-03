"""DWPose skeletons for VACE pose control, drawn exactly like VACE's own annotator (body + face, black background).

People on the GP02 view are small (100-250 px tall at 720p), so pose is estimated on an upscaled crop around the
people (from the people matte) and mapped back to full-frame coordinates. Runs on CPU (onnxruntime).

  python scripts/vace_pose.py --video chain/A15.mkv --matte work/lock/A15/matte.npz --out work/vace/inputs/A15_pose.npz

Output npz: pose (N,H,W,3) uint8 skeleton frames; kp (N,P,134,2) keypoints in pixels; sc (N,P,134) scores
(P = up to 2 people; missing people have score 0).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sg_paths import REPO  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tools", "vace", "vace", "annotators"))
from dwpose import util  # noqa: E402
from dwpose.wholebody import Wholebody  # noqa: E402

ANN = os.path.join(REPO, "weights", "vace-annotators", "pose")


def load(device="cpu"):
    return Wholebody(os.path.join(ANN, "yolox_l.onnx"), os.path.join(ANN, "dw-ll_ucoco_384.onnx"), device=device)


def estimate(model, frame, region, max_people=2, crop_min=768):
    """frame RGB uint8; region bool mask of where people are. Returns kp (P,134,2) px and sc (P,134)."""
    H, W = frame.shape[:2]
    kp = np.zeros((max_people, 134, 2), np.float32)
    sc = np.zeros((max_people, 134), np.float32)
    ys, xs = np.where(region)
    if len(ys) == 0:
        return kp, sc
    m = 48
    x0, x1 = max(0, xs.min() - m), min(W, xs.max() + m)
    y0, y1 = max(0, ys.min() - m), min(H, ys.max() + m)
    crop = frame[y0:y1, x0:x1]
    k = crop_min / min(crop.shape[:2])
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    keypoints, scores, det = model(big[..., ::-1].copy())          # DWPose expects BGR
    if len(keypoints) == 0:
        return kp, sc
    keypoints = keypoints / k + np.array([x0, y0], np.float32)
    # keep detections whose body centre is inside the people region, best first
    keep = []
    for i in range(len(keypoints)):
        body = keypoints[i, :18][scores[i, :18] > 0.3]
        if len(body) < 3:
            continue
        cx, cy = np.clip(body.mean(0).round().astype(int), [0, 0], [W - 1, H - 1])
        near = region[max(0, cy - 12):cy + 13, max(0, cx - 12):cx + 13].any()
        if near:
            keep.append((float(scores[i, :18].mean()), i))
    for p, (_, i) in enumerate(sorted(keep, reverse=True)[:max_people]):
        kp[p], sc[p] = keypoints[i], scores[i]
    return kp, sc


def _to_openpose(keypoints, scores):
    """Wholebody.__call__ post-processing: add the neck joint and reorder mmpose -> openpose indices."""
    info = np.concatenate((keypoints, scores[..., None]), axis=-1)
    neck = np.mean(info[:, [5, 6]], axis=1)
    neck[:, 2:4] = np.logical_and(info[:, 5, 2:4] > 0.3, info[:, 6, 2:4] > 0.3).astype(int)
    info = np.insert(info, 17, neck, axis=1)
    mm = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    op = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[:, op] = info[:, mm]
    return info[..., :2], info[..., 2]


def estimate_boxes(model, frame, boxes, max_people=2):
    """Top-down pose for given person boxes [x0,y0,x1,y1] (full-frame px); handles overlapping people, which the
    detector merges into one box. The pose model crops and upscales each box itself (padding 1.25)."""
    from dwpose.onnxpose import inference_pose
    kp = np.zeros((max_people, 134, 2), np.float32)
    sc = np.zeros((max_people, 134), np.float32)
    if len(boxes) == 0:
        return kp, sc
    k, s = inference_pose(model.session_pose, np.asarray(boxes, np.float32)[:max_people], frame[..., ::-1].copy())
    k, s = _to_openpose(k, s)
    n = min(max_people, len(k))
    kp[:n], sc[:n] = k[:n], s[:n]
    return kp, sc


def person_boxes(labels_t, H_t, W, H, min_area=150, pad=6):
    """Boxes of each SAM3 instance (take coordinates) after warping into the plate view."""
    import cv2 as _cv2
    out = []
    for k in np.unique(labels_t):
        if k == 0:
            continue
        m = _cv2.warpPerspective((labels_t == k).astype(np.uint8), H_t, (W, H), flags=_cv2.INTER_NEAREST)
        ys, xs = np.where(m > 0)
        if len(ys) < min_area:
            continue
        out.append([xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad, len(ys)])
    out.sort(key=lambda b: -b[4])
    return [b[:4] for b in out]


def draw(kp, sc, H, W, face=True, thr=0.3):
    """VACE's PoseBodyFace drawing (dwpose/util.py) for the given people."""
    P = kp.shape[0]
    cand = kp.copy()
    cand[..., 0] /= W
    cand[..., 1] /= H
    body = cand[:, :18].reshape(P * 18, 2)
    subset = np.where(sc[:, :18] > thr, np.arange(P * 18).reshape(P, 18), -1).astype(float)
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas = util.draw_bodypose(canvas, body, subset)
    if face:
        faces = cand[:, 24:92].copy()
        faces[sc[:, 24:92] < thr] = -1
        canvas = util.draw_facepose(canvas, faces)
    return canvas[..., ::-1].copy()          # util draws BGR-ordered colours; VACE flips to RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--matte", required=True, help="npz with 'alpha' (N,H,W) people matte in the same coordinates")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, nargs=2, default=None, help="first last (inclusive)")
    a = ap.parse_args()
    from assemble import read_frames
    fr = read_frames(a.video)
    al = np.load(a.matte)["alpha"]
    n = min(len(fr), len(al))
    idx = range(n) if a.frames is None else range(a.frames[0], a.frames[1] + 1)
    model = load()
    H, W = fr.shape[1:3]
    poses, kps, scs = [], [], []
    for t in idx:
        region = cv2.dilate((al[t] > 40).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        kp, sc = estimate(model, fr[t], region)
        poses.append(draw(kp, sc, H, W))
        kps.append(kp)
        scs.append(sc)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, pose=np.stack(poses), kp=np.stack(kps), sc=np.stack(scs), frames=np.array(list(idx)))
    found = (np.stack(scs)[..., :18] > 0.3).sum(-1) >= 6
    print(f"pose {a.video}: {len(poses)} frames, people found per frame "
          f"{np.bincount(found.sum(1), minlength=3).tolist()} (0/1/2) -> {a.out}")


if __name__ == "__main__":
    main()
