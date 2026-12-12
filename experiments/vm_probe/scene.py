"""Rendered scene for the video-model probe: box on a table, one fixed camera, exact projection math.

Conventions:
  World W: right-handed, z up, meters. Table top = plane z = 0.
  Camera: MuJoCo/OpenGL camera frame C: x right, y up, looks along -z_C.
  Pixels: (u, v) with origin at the TOP-LEFT, u right, v down, pixel centers at integer + 0.5.
  R_WC: columns = camera x, y, z axes expressed in world.  p_C = R_WC.T @ (p_W - cam_pos_W).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import mujoco
import numpy as np

from hitch.objects import BoxSpec

TOP_PLATE_HALF = 0.042   # m, yellow plate on the box top (inset from the 0.05 m half-size edge)
TOP_PLATE_THICK = 0.0015  # m, half-thickness
WOOD_PNG = str(pathlib.Path(__file__).with_name("wood.png"))  # procedural, made by make_wood.py


@dataclass(frozen=True)
class CameraSpec:
    width: int = 720
    height: int = 480
    fovy_deg: float = 45.0
    target_W: tuple = (0.05, 0.0, 0.0)  # point the camera looks at
    distance: float = 0.65             # m, camera to target
    elevation_deg: float = 55.0        # above the table plane
    azimuth_deg: float = -90.0         # camera placed on the -y side, looking toward +y

    def pose(self):
        """returns: cam_pos_W (3,), R_WC (3,3) with columns x_C, y_C, z_C in world."""
        el, az = np.deg2rad(self.elevation_deg), np.deg2rad(self.azimuth_deg)
        t = np.asarray(self.target_W, float)
        # direction from target to camera
        back = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        pos = t + self.distance * back
        z_c = back                          # camera looks along -z_C, i.e. toward the target
        x_c = np.cross([0.0, 0.0, 1.0], z_c)
        x_c /= np.linalg.norm(x_c)
        y_c = np.cross(z_c, x_c)
        return pos, np.stack([x_c, y_c, z_c], axis=1)

    @property
    def f_px(self) -> float:
        return (self.height / 2.0) / np.tan(np.deg2rad(self.fovy_deg) / 2.0)

    def project(self, p_W) -> np.ndarray:
        """p_W: (...,3) world points -> (...,2) pixel (u, v), top-left origin."""
        pos, R = self.pose()
        p_C = (np.asarray(p_W, float) - pos) @ R
        u = self.width / 2.0 + self.f_px * p_C[..., 0] / -p_C[..., 2]
        v = self.height / 2.0 - self.f_px * p_C[..., 1] / -p_C[..., 2]
        return np.stack([u, v], axis=-1)

    def backproject_to_plane(self, uv, z_plane: float) -> np.ndarray:
        """uv: (...,2) pixels -> (...,3) world points on the horizontal plane z = z_plane."""
        pos, R = self.pose()
        uv = np.asarray(uv, float)
        d_C = np.stack([(uv[..., 0] - self.width / 2.0) / self.f_px,
                        -(uv[..., 1] - self.height / 2.0) / self.f_px,
                        -np.ones(uv.shape[:-1])], axis=-1)
        d_W = d_C @ R.T
        s = (z_plane - pos[2]) / d_W[..., 2]
        return pos + s[..., None] * d_W

    def mjcf(self) -> str:
        pos, R = self.pose()
        xy = " ".join(f"{v:.6f}" for v in np.concatenate([R[:, 0], R[:, 1]]))
        return (f'<camera name="probe_cam" mode="fixed" pos="{pos[0]:.6f} {pos[1]:.6f} '
                f'{pos[2]:.6f}" xyaxes="{xy}" fovy="{self.fovy_deg}"/>')


def scene_xml(box: BoxSpec, cam: CameraSpec, box_xy=(0.0, 0.0), box_yaw=0.0,
              markers_W=()) -> str:
    """markers_W: optional list of world points rendered as tiny red spheres (for tests only)."""
    hx, hy, hz = box.half_extents
    q = (np.cos(box_yaw / 2), 0, 0, np.sin(box_yaw / 2))
    marks = "".join(f'<geom type="sphere" size="0.004" pos="{m[0]} {m[1]} {m[2]}" rgba="1 0 0 1" '
                    f'contype="0" conaffinity="0"/>' for m in markers_W)
    return f"""
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <visual><global offwidth="{cam.width}" offheight="{cam.height}"/>
    <quality shadowsize="4096"/><headlight ambient="0.4 0.4 0.4" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/></visual>
  <asset>
    <texture name="wood" type="2d" file="{WOOD_PNG}"/>
    <material name="table" texture="wood" texrepeat="1 1" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.5" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <geom name="floor" type="plane" size="1 1 0.1" material="table"/>
    {cam.mjcf()}
    <body name="object" pos="{box_xy[0]} {box_xy[1]} {hz}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="box" size="{hx} {hy} {hz}" mass="{box.mass_kg}"
            friction="{box.mu} 0.005 0.0001" priority="1" rgba="0.15 0.35 0.75 1"/>
      <geom name="top_plate" type="box" size="{TOP_PLATE_HALF} {TOP_PLATE_HALF} {TOP_PLATE_THICK}"
            pos="0 0 {hz + TOP_PLATE_THICK}" mass="0" contype="0" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
    </body>
    {marks}
  </worldbody>
</mujoco>"""


class Scene:
    def __init__(self, box: BoxSpec, cam: CameraSpec, box_xy=(0.0, 0.0), box_yaw=0.0, markers_W=()):
        self.box, self.cam = box, cam
        self.m = mujoco.MjModel.from_xml_string(scene_xml(box, cam, box_xy, box_yaw, markers_W))
        self.d = mujoco.MjData(self.m)
        self.bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.renderer = mujoco.Renderer(self.m, cam.height, cam.width)
        mujoco.mj_forward(self.m, self.d)

    def render(self) -> np.ndarray:
        # returns: (H, W, 3) uint8, top-left origin
        self.renderer.update_scene(self.d, camera="probe_cam")
        return self.renderer.render().copy()

    def box_pose(self):
        """returns: (xy_W (2,), yaw rad CCW from +x_W) of the box."""
        R = self.d.xmat[self.bid].reshape(3, 3)
        return self.d.xpos[self.bid][:2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    @property
    def top_plate_z(self) -> float:
        return 2 * self.box.half_extents[2] + 2 * TOP_PLATE_THICK
