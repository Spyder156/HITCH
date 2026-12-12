"""Box tracker for real or generated frames: segments the yellow top plate, maps its outline to the
table plane with exact back-projection, and returns the planar pose.

Pose output: xy_W (2,) m = plate center in world (equals the box COM xy when the box is upright);
yaw_mod90 rad in (-pi/4, pi/4]: a square is 90-deg symmetric, so yaw is only known modulo 90 deg.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from experiments.vm_probe.scene import TOP_PLATE_HALF, CameraSpec


@dataclass(frozen=True)
class TrackResult:
    ok: bool
    xy_W: np.ndarray       # (2,) m, world
    yaw_mod90: float       # rad, (-pi/4, pi/4]
    area_m2: float         # plate area seen on the plane; true value = (2*TOP_PLATE_HALF)^2
    n_pixels: int


def yellow_mask(img_rgb: np.ndarray) -> np.ndarray:
    # expects: (H, W, 3) uint8 RGB. returns: (H, W) uint8 {0, 255}
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)  # OpenCV hue in [0, 180)
    m = cv2.inRange(hsv, (20, 120, 120), (38, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def track(img_rgb: np.ndarray, cam: CameraSpec, plate_z: float) -> TrackResult:
    m = yellow_mask(img_rgb)
    n = int(np.count_nonzero(m))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return TrackResult(False, np.full(2, np.nan), float("nan"), 0.0, n)
    c = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)  # (N, 2) pixel indices
    # contour pixel index i covers [i, i+1): use the pixel center +0.5 (top-left origin convention)
    P = cam.backproject_to_plane(c + 0.5, plate_z)[:, :2]
    # polygon area + centroid on the plane (shoelace)
    x, y = P[:, 0], P[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cross = x * ys - xs * y
    A = 0.5 * cross.sum()
    cx = ((x + xs) * cross).sum() / (6 * A)
    cy = ((y + ys) * cross).sum() / (6 * A)
    (_, _), (_, _), ang_deg = cv2.minAreaRect(P.astype(np.float32))
    yaw = np.deg2rad(ang_deg) % (np.pi / 2)
    if yaw > np.pi / 4:
        yaw -= np.pi / 2
    return TrackResult(True, np.array([cx, cy]), float(yaw), float(abs(A)), n)


def unwrap_mod90(yaw_seq) -> np.ndarray:
    """Unwrap a sequence of yaw_mod90 values assuming < 45 deg change between consecutive frames."""
    out = [yaw_seq[0]]
    for y in yaw_seq[1:]:
        d = (y - out[-1] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        out.append(out[-1] + d)
    return np.array(out)


PLATE_AREA_TRUE = (2 * TOP_PLATE_HALF) ** 2
