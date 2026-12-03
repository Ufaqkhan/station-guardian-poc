"""Put a studio character image on pure white (VACE pads reference images with white).

The backdrop is a smooth light-grey studio sweep, so the person is separated by colour distance (Lab) from a
backdrop model fitted to the image border (a low-order surface, to follow the light fall-off), cleaned with
morphology, holes filled, largest component kept, edges feathered by about 1 px.

  python scripts/ref_cutout.py work/characters/man_raw.png work/characters/man.png
Also writes <out>_check.jpg (cut-out on white | on black) for a quick look.
"""
import sys

import cv2
import numpy as np


def backdrop(lab, border=24):
    H, W = lab.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    m = np.zeros((H, W), bool)
    m[:border], m[-border:], m[:, :border], m[:, -border:] = True, True, True, True
    X = np.stack([np.ones(m.sum()), xx[m] / W, yy[m] / H, (xx[m] / W) ** 2, (yy[m] / H) ** 2, xx[m] * yy[m] / (W * H)], 1)
    Xall = np.stack([np.ones(H * W), xx.ravel() / W, yy.ravel() / H, (xx.ravel() / W) ** 2, (yy.ravel() / H) ** 2,
                     xx.ravel() * yy.ravel() / (W * H)], 1)
    out = np.zeros_like(lab)
    for c in range(3):
        coef = np.linalg.lstsq(X, lab[..., c][m], rcond=None)[0]
        out[..., c] = (Xall @ coef).reshape(H, W)
    return out


def main(src, dst, thr=7.0):
    bgr = cv2.imread(src)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = backdrop(lab)
    # backdrop shadows are neutral grey and only moderately darker; people differ in colour or are much darker
    chroma = np.sqrt(((lab[..., 1:] - bg[..., 1:]) ** 2).sum(-1))
    dark = bg[..., 0] - lab[..., 0]
    seed = ((chroma > thr) | (dark > 70)).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(seed)
    seed = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    # GrabCut refines the boundary (skin and hair edges that are close to the backdrop colour)
    gc = np.full(seed.shape, cv2.GC_PR_BGD, np.uint8)
    gc[cv2.dilate(seed, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(seed, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
    gc[(chroma < 3) & (dark < 35) & (cv2.dilate(seed, np.ones((41, 41), np.uint8)) == 0)] = cv2.GC_BGD
    gc[:8], gc[-8:], gc[:, :8], gc[:, -8:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    bgdm, fgdm = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, gc, None, bgdm, fgdm, 6, cv2.GC_INIT_WITH_MASK)
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(fg)
    keep = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fg = (lab_cc == keep).astype(np.uint8)
    inv = 1 - fg                                         # fill holes: background not connected to the border
    n, cc = cv2.connectedComponents(inv)
    border = set(np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]])))
    for k in set(np.unique(cc)) - border:          # fill a hole only if it does not look like the backdrop
        h = (cc == k) & (inv > 0)
        if h.any() and (chroma[h].mean() > 4 or dark[h].mean() > 45):
            fg[h] = 1
    a = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1.0)[..., None]
    white = (bgr * a + 255 * (1 - a)).round().astype(np.uint8)
    cv2.imwrite(dst, white)
    rgba = np.dstack([bgr, (a[..., 0] * 255).astype(np.uint8)])
    cv2.imwrite(dst[:-4] + "_rgba.png", rgba)
    black = (bgr * a).round().astype(np.uint8)
    chk = np.concatenate([white, black], 1)
    cv2.imwrite(dst[:-4] + "_check.jpg", cv2.resize(chk, None, fx=0.4, fy=0.4), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{dst}: person {fg.mean():.3f} of the image")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
