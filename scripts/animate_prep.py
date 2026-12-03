"""Wan2.2-Animate-14B replacement inputs for ONE person of a two-person clip (the official preprocessing is
single-person only: it tracks the most prominent person and segments with SAM2 from that).

Here the person is chosen by identity: per frame, the SAM3 instance (from the VACE chain's *_cc_inst.npz) that
overlaps that person's choreography skeleton (work/v5/track.npz) most. Its box goes straight to ViTPose (no YOLO), so
the pose, the face crop and the mask all belong to the right person even when the two overlap.

  python scripts/animate_prep.py --video IN.mp4 --t0 864 --n 160 --role man --ref work/characters/man2.png \
      --out work/animate/runs/grab_man [--tag full5]
Writes src_pose.mp4, src_face.mp4, src_bg.mp4, src_mask.mp4, src_ref.png (the layout generate.py --replace_flag
expects) + check.jpg. IN.mp4 frame 0 = timeline frame t0; any resolution (resized to 1280x720).
Run with the cosmos env python and PYTHONPATH=work/animate/pydeps:work/animate/sam2src (needs onnxruntime-gpu).
"""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository
PRE = os.path.join(ROOT, "work", "animate", "wan22", "wan", "modules", "animate", "preprocess")
sys.path.insert(0, PRE)
CKPT = os.path.expanduser("~/.cache/huggingface/hub/models--Wan-AI--Wan2.2-Animate-14B/snapshots/"
                          "cb93a225fbaf1ca100f54e79da8f994995b689b3/process_checkpoint")
W, H, FPS = 1280, 720, 16
BODY = list(range(18))


def read_video(path, n):
    cap, out = cv2.VideoCapture(path), []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return out


def write_mp4(frames, path):
    import subprocess
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{frames[0].shape[1]}x{frames[0].shape[0]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "10", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f.astype(np.uint8)).tobytes())
    p.stdin.close()
    assert p.wait() == 0, path


def instance_labels(tag, t0, n):
    """Timeline frames t0..t0+n-1 -> SAM3 label maps of the VACE window that renders them (later window in overlaps)."""
    st = json.load(open(os.path.join(ROOT, "work", "vace", "chains", tag, "state.json")))
    wins = sorted(st["windows"], key=lambda w: w["t0"])
    cache, out = {}, []
    for T in range(t0, t0 + n):
        w = [x for x in wins if x["t0"] <= T][-1]
        if w["i"] not in cache:
            mkv = w["pick"].get("mkv_cc", w["pick"]["mkv"])
            cache[w["i"]] = np.load(mkv[:-4] + "_inst.npz")["labels"]
        out.append(cache[w["i"]][T - w["t0"]])
    return out


def person_masks(labels, kp, sc):
    """Per frame: union of instances hit by this person's skeleton (body points + 3-px bone lines)."""
    masks, prev = [], None
    for lab, k, s in zip(labels, kp, sc):
        sk = np.zeros((H, W), np.uint8)
        pts = [(int(k[j, 0]), int(k[j, 1])) if s[j] > 0.3 else None for j in BODY]
        for a, b in [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12),
                     (12, 13), (0, 1)]:
            if pts[a] and pts[b]:
                cv2.line(sk, pts[a], pts[b], 1, 3)
        ids, votes = np.unique(lab[sk > 0], return_counts=True)
        keep = [i for i, v in zip(ids, votes) if i > 0 and v >= 0.15 * votes[ids > 0].sum()] if (ids > 0).any() else []
        m = np.isin(lab, keep) if keep else (prev if prev is not None else np.zeros((H, W), bool))
        masks.append(m)
        prev = m
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t0", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--role", choices=["woman", "man"], required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="full5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dilate", type=int, default=3, help="mask dilation iterations (7x7 kernel)")
    ap.add_argument("--block", type=int, nargs=2, default=[6, 12], help="get_aug_mask w_len h_len (1 1 = box)")
    ap.add_argument("--protect-other", action="store_true",
                    help="keep the OTHER person's pixels out of the repaint mask (contact: no smeared hands)")
    a = ap.parse_args()
    from pose2d import Pose2d
    from pose2d_utils import AAPoseMeta
    from human_visualization import draw_aapose_by_meta_new
    from utils import get_face_bboxes, get_aug_mask, get_mask_body_img, padding_resize

    os.makedirs(a.out, exist_ok=True)
    frames = read_video(a.video, a.n)
    n = len(frames)
    tr = np.load(os.path.join(ROOT, "work", "v5", "track.npz"))
    p = list(tr["roles"]).index(a.role)
    kp, sc = tr["kp"][a.t0:a.t0 + n, p], tr["sc"][a.t0:a.t0 + n, p]
    labels = instance_labels(a.tag, a.t0, n)
    masks = person_masks(labels, kp, sc)
    other = None
    if a.protect_other:
        q = 1 - p
        om = person_masks(labels, tr["kp"][a.t0:a.t0 + n, q], tr["sc"][a.t0:a.t0 + n, q])
        other = [cv2.dilate((o & ~m).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for o, m in zip(om, masks)]

    pose = Pose2d(checkpoint=os.path.join(CKPT, "pose2d", "vitpose_h_wholebody.onnx"), detector_checkpoint=None, device=a.device)
    kp2ds = []
    for f, m in zip(frames, masks):
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        bbox = np.array([x0, y0, x1, y1, 1.0], np.float32)
        img, center, scale = pose.model.preprocess(f, bbox)
        kp2ds.append(pose.model(img[None], center[None], scale[None]))
    from pose2d_utils import load_pose_metas_from_kp2ds_seq
    metas = load_pose_metas_from_kp2ds_seq(np.concatenate(kp2ds, 0), width=W, height=H)

    ref = cv2.cvtColor(cv2.imread(a.ref), cv2.COLOR_BGR2RGB)
    shutil.copy(a.ref, os.path.join(a.out, "src_ref.png"))
    faces, conds, bgs, mks = [], [], [], []
    for k, (f, m, meta) in enumerate(zip(frames, masks, metas)):
        x1, x2, y1, y2 = get_face_bboxes(meta["keypoints_face"][:, :2], scale=1.3, image_shape=(H, W))
        faces.append(cv2.resize(f[y1:y2, x1:x2], (512, 512)))
        conds.append(draw_aapose_by_meta_new(np.zeros((H, W, 3), np.uint8), AAPoseMeta.from_humanapi_meta(meta)))
        _, dm = get_mask_body_img(f, m.astype(np.uint8), iterations=a.dilate, k=7)
        am = get_aug_mask(dm, w_len=a.block[0], h_len=a.block[1])
        if other is not None:
            am = am * (~other[k]).astype(am.dtype)
        bgs.append(f * (1 - am[:, :, None]))
        mks.append(np.repeat(am[:, :, None] * 255, 3, 2))
    for name, fr in [("src_face", faces), ("src_pose", conds), ("src_bg", bgs), ("src_mask", mks)]:
        write_mp4(fr, os.path.join(a.out, name + ".mp4"))
    picks = [0, n // 3, 2 * n // 3, n - 1]
    rows = [np.concatenate([frames[i], conds[i], bgs[i]], 1) for i in picks]
    cv2.imwrite(os.path.join(a.out, "check.jpg"),
                cv2.cvtColor(cv2.resize(np.concatenate(rows, 0), (1920, 4 * 360)), cv2.COLOR_RGB2BGR))
    print("prep done", a.role, n, "frames ->", a.out, flush=True)


if __name__ == "__main__":
    main()
