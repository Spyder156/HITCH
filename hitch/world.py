"""Sim stand-in for the real world: table + object + one robot, in one MuJoCo model.

HITCH sees it only through the Observer interface (camera stand-in + clock).
The robot driver uses it as its hardware (motors + its own contact sensor).
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from hitch.interfaces import Observer
from hitch.ir import ObjectState
from hitch.objects import SIM_OPTION, BoxSpec, box_body_mjcf, floor_mjcf

Controller = Callable[[mujoco.MjModel, mujoco.MjData], None]  # sets d.ctrl before every sim step


class SimWorld(Observer):
    def __init__(self, truth: BoxSpec, robot_body_mjcf: str, robot_actuator_mjcf: str,
                 object_xy=(0.0, 0.0), object_yaw=0.0, record_fps: float = 0.0):
        q = (np.cos(object_yaw / 2), 0.0, 0.0, np.sin(object_yaw / 2))  # wxyz, yaw about +z
        xml = (
            f"<mujoco>{SIM_OPTION}"
            '<visual><global offwidth="640" offheight="480"/></visual>'
            f'<worldbody><light pos="0 0 2" dir="0 0 -1"/>{floor_mjcf()}'
            f"{box_body_mjcf(truth, pos=(object_xy[0], object_xy[1], None), quat=q)}"
            f"{robot_body_mjcf}</worldbody>"
            f"<actuator>{robot_actuator_mjcf}</actuator></mujoco>"
        )
        self.truth = truth
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.obj_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.controller: Controller | None = None
        self.t_steps = 0
        mujoco.mj_forward(self.m, self.d)
        # recording (optional): frames rendered every `record_every` sim steps
        self.frames: list[np.ndarray] = []
        self._renderer = None
        self.record_every = 0
        if record_fps > 0:
            self.record_every = max(1, int(round(1.0 / (record_fps * self.m.opt.timestep))))
            self._renderer = mujoco.Renderer(self.m, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = (0.15, 0.0, 0.0)
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.9, 90.0, -55.0

    # --- hardware side (used by robot drivers) ---------------------------------------------
    def set_controller(self, fn: Controller | None) -> None:
        self.controller = fn

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            if self.controller is not None:
                self.controller(self.m, self.d)
            else:
                self.d.ctrl[:] = 0.0
            mujoco.mj_step(self.m, self.d)
            self.t_steps += 1
            if self.record_every and self.t_steps % self.record_every == 0:
                self._renderer.update_scene(self.d, self._cam)
                self.frames.append(self._renderer.render().copy())

    def contact_forces_by_geom(self, geom_id: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Total force that geom `geom_id` applies on everything it touches (world frame, N), and
        the force-weighted contact point (world, m; None if no contact). Stand-in for a wrist F/T
        sensor + contact location.
        MuJoCo convention (checked on a resting box, scratch test): R_frame.T @ f[:3] is the
        force ON geom2 FROM geom1, frame rows = [normal (geom1 -> geom2), t1, t2]."""
        f6 = np.zeros(6)
        f_tot, p_acc, w_acc = np.zeros(3), np.zeros(3), 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if geom_id not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            f_on_g2 = np.array(c.frame).reshape(3, 3).T @ f6[:3]
            f_by_geom = f_on_g2 if c.geom1 == geom_id else -f_on_g2
            f_tot += f_by_geom
            w = float(np.linalg.norm(f_by_geom))
            p_acc += w * np.array(c.pos)
            w_acc += w
        return f_tot, (p_acc / w_acc if w_acc > 1e-9 else None)

    @property
    def time_s(self) -> float:
        return self.t_steps * self.m.opt.timestep

    # --- Observer side (used by HITCH) ------------------------------------------------------
    def observe(self) -> ObjectState:
        vel = np.zeros(6)
        # [ang(3), lin(3)] at the body origin (= COM for the uniform box), world orientation
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.obj_bid, vel, 0)
        return ObjectState(pos_W=self.d.xpos[self.obj_bid].copy(),
                           quat_WO=self.d.xquat[self.obj_bid].copy(),
                           linvel_W=vel[3:].copy(), angvel_W=vel[:3].copy())

    def wait(self, seconds: float) -> None:
        self.step(int(round(seconds / self.m.opt.timestep)))
