"""The HITCH language: the only data types that cross between physics, robot and loop.

Conventions (whole package, see SPEC.md):
  World frame W: right-handed, z up, fixed to the table. SI units (m, s, N, rad).
  Object frame O: origin at the object's center of mass, axes fixed to the object.
  Quaternions: [w, x, y, z] (MuJoCo order), unit norm. quat_WO rotates O vectors into W:
      v_W = R_WO @ v_O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    # expects: (4,) [w, x, y, z]; normalised here. returns: (3, 3) active rotation matrix.
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_quat(yaw_rad: float) -> np.ndarray:
    # returns: [w, x, y, z] for a rotation of yaw_rad about +z (counter-clockwise seen from above).
    return np.array([np.cos(yaw_rad / 2), 0.0, 0.0, np.sin(yaw_rad / 2)])


def wrap_angle(a: float) -> float:
    # returns: a wrapped to (-pi, pi].
    return float(-((-a + np.pi) % (2 * np.pi) - np.pi))


def rotation_angle_between(q_a: np.ndarray, q_b: np.ndarray) -> float:
    # returns: geodesic angle (rad, >= 0) between two orientations given as wxyz quaternions.
    dot = abs(float(np.dot(q_a / np.linalg.norm(q_a), q_b / np.linalg.norm(q_b))))
    return 2.0 * float(np.arccos(min(1.0, dot)))


@dataclass(frozen=True)
class ObjectState:
    pos_W: np.ndarray     # (3,) float64, COM position in world, m
    quat_WO: np.ndarray   # (4,) float64, [w, x, y, z], rotates object-frame vectors into world
    linvel_W: np.ndarray  # (3,) float64, COM linear velocity in world, m/s
    angvel_W: np.ndarray  # (3,) float64, angular velocity in world, rad/s

    @property
    def R_WO(self) -> np.ndarray:
        return quat_to_mat(self.quat_WO)

    def point_to_world(self, p_O) -> np.ndarray:
        return self.pos_W + self.R_WO @ np.asarray(p_O, dtype=np.float64)

    def point_to_object(self, p_W) -> np.ndarray:
        return self.R_WO.T @ (np.asarray(p_W, dtype=np.float64) - self.pos_W)

    def vec_to_world(self, v_O) -> np.ndarray:
        return self.R_WO @ np.asarray(v_O, dtype=np.float64)

    def vec_to_object(self, v_W) -> np.ndarray:
        return self.R_WO.T @ np.asarray(v_W, dtype=np.float64)

    def yaw(self) -> float:
        # returns: heading of the object's +x axis in the world xy-plane, rad, CCW from +x_W.
        R = self.R_WO
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("pos_W", "quat_WO", "linvel_W", "angvel_W")}


@dataclass(frozen=True)
class Touch:
    point_O: np.ndarray  # (3,) float64, contact point on the object surface, object frame, m
    force_O: np.ndarray  # (3,) float64, force applied ON the object, object frame, N

    def to_dict(self) -> dict:
        return {"point_O": self.point_O.tolist(), "force_O": self.force_O.tolist()}


@dataclass(frozen=True)
class Interaction:
    # touches: all applied at once. Expressed in the object frame at the START of the step.
    # ASSUMPTION (v0): during the step each touch moves with the object (sticking contact).
    touches: tuple[Touch, ...]
    duration_s: float  # how long the forces are held, s

    def to_dict(self) -> dict:
        return {"touches": [t.to_dict() for t in self.touches], "duration_s": self.duration_s}


@dataclass(frozen=True)
class Prediction:
    state: ObjectState  # predicted object state at t0 + horizon_s
    pos_std_m: float    # 1-sigma position uncertainty, m (0 = fully sure)
    rot_std_rad: float  # 1-sigma rotation uncertainty, rad


@dataclass(frozen=True)
class Feedback:
    # touches_felt: what the robot's sensors measured, averaged over the push, same frame as the
    # Interaction (object frame at step start). One entry per requested touch, same order.
    touches_felt: tuple[Touch, ...]
    ok: bool
    info: str = ""
