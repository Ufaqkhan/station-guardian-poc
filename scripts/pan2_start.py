"""Start frame for a PAN 2 clip: one frame of a video, at PAN 2's 1248x704.

Chained clips start from the previous clip's LAST frame (the default); the first PAN 2 clip of v6 started from frame 288
(18.0 s) of the r3 1080p master.

  python scripts/pan2_start.py work/pan2/out/grabE_s2.mp4 work/pan2/in/afterG_start.png           # last frame
  python scripts/pan2_start.py work/v3/full5/story_1080.mkv work/pan2/in/seat18b_start.png --frame 288
"""
import argparse

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--frame", type=int, default=-1, help="frame index; -1 = last frame")
    a = ap.parse_args()
    cap, f, i = cv2.VideoCapture(a.src), None, 0
    while True:
        ok, x = cap.read()
        if not ok:
            break
        f = x
        if i == a.frame:
            break
        i += 1
    assert f is not None and (a.frame < 0 or i == a.frame), f"frame {a.frame} not found in {a.src} ({i} frames)"
    if f.shape[:2] != (704, 1248):
        f = cv2.resize(f, (1248, 704), interpolation=cv2.INTER_AREA)
    cv2.imwrite(a.out, f)
    print(f"wrote {a.out} from frame {i if a.frame >= 0 else i - 1} of {a.src}")


if __name__ == "__main__":
    main()
