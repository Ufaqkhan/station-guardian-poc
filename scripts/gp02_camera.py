"""Approximate pinhole model of the GP02 camera, for placing 3D motion (metres) on the real platform.

Estimated 2026-11-18 from the plate alone (no calibration target):
  - horizon row -279: vanishing point of the platform edge / yellow line (Hough + RANSAC on plate.png);
  - focal 1370 px (about 50 deg HFOV, 1280x720): the grit bin's lid and front face give a 37 deg view angle there;
  - camera height 2.90 m: matches the v5 person sizes around the benches (foot row ~420); nearer the camera
    v5 people are up to ~20 % larger than this model.
World frame: x right (across the platform), y forward (along the view, down the platform), z up; ground z = 0.
The platform curves and the lens has some barrel distortion, so expect ~10-20 % size error far from the benches.
"""
import numpy as np

W, H = 1280, 720
CX, CY = 640.0, 360.0
F = 1370.0
HORIZON = -279.0
PITCH = np.arctan((CY - HORIZON) / F)          # radians, camera tilted down
CAM_H = 2.90


def project(P):
    """World points (..., 3) -> pixels (..., 2) and camera depth (...)."""
    P = np.asarray(P, np.float64)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2] - CAM_H
    zc = Y * np.cos(PITCH) - Z * np.sin(PITCH)
    yc = -(Z * np.cos(PITCH) + Y * np.sin(PITCH))
    return np.stack([CX + F * X / zc, CY + F * yc / zc], -1), zc


def ground_point(px):
    """Pixel (..., 2) of a point on the ground -> world (..., 3) with z = 0."""
    px = np.asarray(px, np.float64)
    ray_c = np.stack([(px[..., 0] - CX) / F, (px[..., 1] - CY) / F, np.ones(px.shape[:-1])], -1)
    # camera -> world: x_w = x_c ; y_w = z_c cos + (-y_c) ... inverse of project()
    xc, yc, zc = ray_c[..., 0], ray_c[..., 1], ray_c[..., 2]
    dx = xc
    dy = zc * np.cos(PITCH) - yc * np.sin(PITCH)
    dz = -zc * np.sin(PITCH) - yc * np.cos(PITCH)
    t = CAM_H / -dz
    return np.stack([dx * t, dy * t, np.zeros_like(t)], -1)


if __name__ == "__main__":
    for y in (150, 300, 420, 550, 700):
        g = ground_point(np.array([640.0, y]))
        top, _ = project(g + [0, 0, 1.70])
        print(f"foot row {y}: ground {g[1]:.1f} m away, 1.70 m person = {y - top[1]:.0f} px (v5 rule {0.785 * (y + 52):.0f})")
