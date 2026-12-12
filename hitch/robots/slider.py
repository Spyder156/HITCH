"""#2 stand-in: the single-motor robot. One linear motor drives a pusher tip along world +x.

Calibration v0 is ANALYTIC: built from the maker's spec (geometry, motor limit), not learned by
play yet (play-learned calibration is SPEC items 8-9). Its force control is the generic
Jacobian-transpose rule tau = J^T F, so the same code shape carries over to arms and hands.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from hitch.interfaces import RobotCalibration
from hitch.ir import Feedback, Interaction, ObjectState, Touch


@dataclass(frozen=True)
class SliderSpec:
    # Robot maker's spec. World frame, meters / kg / N.
    rail_y: float = 0.0          # world y of the rail (tip center moves along y = rail_y)
    tip_z: float = 0.05          # world z of the tip center (= box COM height -> no tipping torque)
    q_range: tuple[float, float] = (-0.4, 1.2)  # joint range; tip center world x == q
    q_start: float = -0.15
    tip_radius: float = 0.01
    moving_mass: float = 0.05    # kg, tip + carriage
    max_force: float = 6.0       # N, motor limit (pushes only; it can pull itself back but not the object)

    def body_mjcf(self) -> str:
        r = self.tip_radius
        return (
            f'<body name="slider" pos="0 {self.rail_y} {self.tip_z}">'
            f'<joint name="slider_q" type="slide" axis="1 0 0" limited="true" '
            f'range="{self.q_range[0]} {self.q_range[1]}"/>'
            f'<geom name="slider_tip" type="sphere" size="{r}" mass="{self.moving_mass}" '
            f'rgba="0.2 0.4 0.9 1"/>'
            f'<geom name="slider_rod" type="capsule" fromto="-0.35 0 0 {-r} 0 0" size="0.004" '
            f'mass="0" contype="0" conaffinity="0" rgba="0.3 0.3 0.3 1"/>'
            '</body>'
        )

    def actuator_mjcf(self) -> str:
        # ctrl = motor force along +x (N)
        return (f'<motor name="slider_motor" joint="slider_q" gear="1" ctrllimited="true" '
                f'ctrlrange="{-self.max_force} {self.max_force}"/>')


def ray_box_entry(o: np.ndarray, d: np.ndarray, half: np.ndarray):
    """Slab test. o, d: ray origin / direction in the box frame; half: (3,) half extents.
    returns: (t_entry, entry_point) for a box ahead of an origin outside it, else None."""
    tmin, tmax = -np.inf, np.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(o[i]) > half[i]:
                return None
            continue
        t1, t2 = (-half[i] - o[i]) / d[i], (half[i] - o[i]) / d[i]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmax < tmin or tmin <= 0.0:
        return None
    return tmin, o + tmin * d


class SliderCalibration(RobotCalibration):
    # Control gains for the 0.05 kg carriage at 1 ms steps (explicit: Kd*dt/m = 0.13 << 2, stable).
    KP, KD = 200.0, 6.0          # position hold: N/m, N*s/m
    KV = 5.0                     # approach velocity loop, N*s/m
    KD_BRAKE = 20.0              # N*s/m, brake after a push
    APPROACH_GAP = 0.005         # m, fast move stops this far before the contact
    APPROACH_SPEED = 0.02        # m/s, slow final approach
    CONTACT_THRESH = 0.05        # N, "touching"
    PRELOAD = 0.1                # N, held after reach (well below the 1.96 N friction of the box)

    def __init__(self, world, spec: SliderSpec, object_half_extents,
                 magnitudes=(2.5, 3.5, 5.0), durations=(0.05, 0.1, 0.2)):
        # world: SimWorld (this robot's hardware). object_half_extents: (3,) m, object frame.
        # ASSUMPTION: the object's shape is visible to the robot (camera stand-in).
        self.w, self.spec = world, spec
        self.half = np.asarray(object_half_extents, dtype=np.float64)
        self.magnitudes, self.durations = magnitudes, durations
        m = world.m
        self.jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slider_q")
        self.qadr, self.vadr = m.jnt_qposadr[self.jid], m.jnt_dofadr[self.jid]
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "slider")
        self.tip_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "slider_tip")
        self.aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "slider_motor")
        world.d.qpos[self.qadr] = spec.q_start
        mujoco.mj_forward(m, world.d)
        self._hold(spec.q_start)

    # --- sensors / low-level control ----------------------------------------------------------
    def _q(self) -> float:
        return float(self.w.d.qpos[self.qadr])

    def _qd(self) -> float:
        return float(self.w.d.qvel[self.vadr])

    def _tip_W(self) -> np.ndarray:
        return self.w.d.xpos[self.bid].copy()  # tip center, world, m

    def _set(self, tau_fn) -> None:
        aid, lim = self.aid, self.spec.max_force

        def ctrl(m, d):
            d.ctrl[aid] = float(np.clip(tau_fn(), -lim, lim))
        self.w.set_controller(ctrl)

    def _hold(self, q_target: float) -> None:
        self._set(lambda: self.KP * (q_target - self._q()) - self.KD * self._qd())

    def _jacobian_T_force(self, f_W: np.ndarray) -> float:
        # tau = J_p^T f, J_p: (3, nv) translational Jacobian of the tip center. Slider: J_p = x-axis.
        jacp = np.zeros((3, self.w.m.nv))
        mujoco.mj_jac(self.w.m, self.w.d, jacp, None, self._tip_W(), self.bid)
        return float(jacp[:, self.vadr] @ f_W)

    # --- RobotCalibration ---------------------------------------------------------------------
    def menu(self, state: ObjectState) -> list[Interaction]:
        # The tip can only touch where the +x_W ray from its center enters the box.
        hit = ray_box_entry(state.point_to_object(self._tip_W()), state.vec_to_object([1.0, 0, 0]),
                            self.half)
        if hit is None:
            return []
        p_O = hit[1]
        q_contact = float(state.point_to_world(p_O)[0]) - self.spec.tip_radius
        if q_contact > self.spec.q_range[1]:
            return []  # out of the rail's reach
        push_dir_O = state.vec_to_object([1.0, 0, 0])  # it can only push along +x_W
        return [Interaction((Touch(p_O.copy(), mag * push_dir_O),), dur)
                for mag in self.magnitudes if mag <= self.spec.max_force for dur in self.durations]

    def reach(self, interaction: Interaction, state: ObjectState) -> bool:
        p_W = state.point_to_world(interaction.touches[0].point_O)
        q_contact = float(p_W[0]) - self.spec.tip_radius
        # 1) fast move (position hold target) to APPROACH_GAP before the contact
        q_pre = q_contact - self.APPROACH_GAP
        self._hold(q_pre)
        for _ in range(3000):
            self.w.step()
            if abs(self._q() - q_pre) < 1e-3 and abs(self._qd()) < 1e-2:
                break
        else:
            return False
        # 2) slow approach until the tip feels the object
        self._set(lambda: float(np.clip(self.KV * (self.APPROACH_SPEED - self._qd()), -0.5, 0.5)))
        for _ in range(2000):
            self.w.step()
            f, _ = self.w.contact_forces_by_geom(self.tip_gid)
            if np.linalg.norm(f) > self.CONTACT_THRESH:
                break
        else:
            return False
        # 3) keep a light preload so contact is kept until apply()
        self._set(lambda: self.PRELOAD - self.KD * self._qd())
        self.w.step(20)
        return True

    def apply(self, interaction: Interaction, state: ObjectState) -> Feedback:
        touch = interaction.touches[0]
        # Touches are body-fixed (SPEC): each tick the requested force is rotated with the object's
        # CURRENT pose (robot watches the object through the world's camera stand-in), then mapped
        # to the motor with tau = J^T f. The slider can only realise the x_W part of it.
        cur = {"s": state}
        self._set(lambda: self._jacobian_T_force(cur["s"].vec_to_world(touch.force_O)))
        n = int(round(interaction.duration_s / self.w.m.opt.timestep))
        f_sum, p_sum, w_sum = np.zeros(3), np.zeros(3), 0.0
        for _ in range(n):
            self.w.step()
            cur["s"] = self.w.observe()
            f, p = self.w.contact_forces_by_geom(self.tip_gid)  # force BY tip ON object, world
            f_sum += cur["s"].vec_to_object(f)                   # -> object frame, body-fixed
            if p is not None:
                wgt = float(np.linalg.norm(f))
                p_sum, w_sum = p_sum + wgt * cur["s"].point_to_object(p), w_sum + wgt
        # brake, then hold where it stopped
        self._set(lambda: -self.KD_BRAKE * self._qd())
        self.w.step(30)
        self._hold(self._q())
        f_avg_O = f_sum / max(n, 1)  # time-average = impulse / duration, object frame
        p_avg_O = p_sum / w_sum if w_sum > 0 else touch.point_O.copy()
        felt = Touch(p_avg_O, f_avg_O)
        return Feedback((felt,), ok=w_sum > 0, info="" if w_sum > 0 else "no contact during push")
