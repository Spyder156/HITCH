"""Ground truth for a poke: MuJoCo box on the table, short impulse at a point, simulate to rest.

Poke convention (all world frame, meters / N*s / rad):
  point_O: (3,) contact point on the box surface, OBJECT frame
  dir_W:   (2,) push direction in the table plane, world, unit
  impulse: N*s, applied as a constant force J/tau over tau = 0.02 s (short vs the slide time)
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from experiments.vm_probe.scene import CameraSpec, Scene
from hitch.objects import BoxSpec

TAU_S = 0.02


@dataclass(frozen=True)
class Poke:
    name: str
    point_O: tuple
    dir_W: tuple
    impulse: float


@dataclass
class TruthResult:
    frames: list              # rendered RGB frames (uint8) at the requested fps
    t_s: np.ndarray           # (F,) frame times, s
    xy_W: np.ndarray          # (F, 2) box COM xy per frame, m
    yaw: np.ndarray           # (F,) box yaw per frame, rad, continuous (not wrapped)
    final_xy_W: np.ndarray
    final_yaw: float


def simulate_poke(box: BoxSpec, cam: CameraSpec, poke: Poke, duration_s: float, fps: float,
                  render: bool = True) -> TruthResult:
    sc = Scene(box, cam)
    m, d, bid = sc.m, sc.d, sc.bid
    for _ in range(300):  # settle contacts before the poke
        mujoco.mj_step(m, d)
    dir_W = np.array([poke.dir_W[0], poke.dir_W[1], 0.0])
    dir_W /= np.linalg.norm(dir_W)
    F = (poke.impulse / TAU_S) * dir_W
    n_push = int(round(TAU_S / m.opt.timestep))
    n_total = int(round(duration_s / m.opt.timestep))
    every = int(round(1.0 / (fps * m.opt.timestep)))
    frames, ts, xys, yaws = [], [], [], []
    yaw_prev, yaw_acc = None, 0.0
    for k in range(n_total + 1):
        if k % every == 0:
            xy, yaw = sc.box_pose()
            if yaw_prev is not None:  # continuous yaw
                yaw_acc += (yaw - yaw_prev + np.pi) % (2 * np.pi) - np.pi
            else:
                yaw_acc = yaw
            yaw_prev = yaw
            ts.append(k * m.opt.timestep)
            xys.append(xy)
            yaws.append(yaw_acc)
            if render:
                frames.append(sc.render())
        if k == n_total:
            break
        if k < n_push:
            R = d.xmat[bid].reshape(3, 3)
            p_W = d.xpos[bid] + R @ np.asarray(poke.point_O, float)
            d.xfrc_applied[bid, :3] = F
            d.xfrc_applied[bid, 3:] = np.cross(p_W - d.xipos[bid], F)  # torque about the COM
        else:
            d.xfrc_applied[bid] = 0.0
        mujoco.mj_step(m, d)
    xy, _ = sc.box_pose()
    return TruthResult(frames, np.array(ts), np.array(xys), np.array(yaws), xy, yaws[-1])
