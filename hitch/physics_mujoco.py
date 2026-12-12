"""#1 stand-in v0: MuJoCo as the physics model (SPEC item 5).

Its MuJoCo model holds ONLY the table and the object; touches are applied as external
forces at points on the object. It never sees a robot.
"""

from __future__ import annotations

import mujoco
import numpy as np

from hitch.interfaces import PhysicsModel
from hitch.ir import Interaction, ObjectState, Prediction
from hitch.objects import SIM_OPTION, BoxSpec, box_body_mjcf, floor_mjcf


class MujocoPhysics(PhysicsModel):
    def __init__(self, belief: BoxSpec):
        # belief: what this plugin thinks the object is (size, mass, friction).
        self.belief = belief
        xml = f"<mujoco>{SIM_OPTION}<worldbody>{floor_mjcf()}{box_body_mjcf(belief)}</worldbody></mujoco>"
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "object_free")
        self.qadr = self.m.jnt_qposadr[jid]  # freejoint qpos: [pos_W(3), quat_WO wxyz(4)]
        self.vadr = self.m.jnt_dofadr[jid]   # freejoint qvel: [linvel_W(3), angvel in BODY frame(3)]

    def _set_state(self, s: ObjectState) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr:self.qadr + 3] = s.pos_W
        self.d.qpos[self.qadr + 3:self.qadr + 7] = s.quat_WO / np.linalg.norm(s.quat_WO)
        self.d.qvel[self.vadr:self.vadr + 3] = s.linvel_W
        self.d.qvel[self.vadr + 3:self.vadr + 6] = s.R_WO.T @ s.angvel_W  # world -> body frame
        mujoco.mj_forward(self.m, self.d)

    def _get_state(self) -> ObjectState:
        vel = np.zeros(6)
        # mj_objectVelocity: [ang(3), lin(3)] at the body origin (= COM here), world orientation (flg_local=0)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.bid, vel, 0)
        return ObjectState(pos_W=self.d.xpos[self.bid].copy(), quat_WO=self.d.xquat[self.bid].copy(),
                           linvel_W=vel[3:].copy(), angvel_W=vel[:3].copy())

    def _apply_touches(self, interaction: Interaction) -> None:
        # xfrc_applied[body] = [force_W(3), torque_W(3)], acting at the body COM (d.xipos), world frame.
        # Touches are body-fixed (SPEC ASSUMPTION): convert with the CURRENT pose every sub-step.
        R = self.d.xmat[self.bid].reshape(3, 3)  # R_WO
        p_body = self.d.xpos[self.bid]
        com = self.d.xipos[self.bid]
        f_tot, tau_tot = np.zeros(3), np.zeros(3)
        for t in interaction.touches:
            p_W = p_body + R @ t.point_O
            f_W = R @ t.force_O
            f_tot += f_W
            tau_tot += np.cross(p_W - com, f_W)
        self.d.xfrc_applied[self.bid, :3] = f_tot
        self.d.xfrc_applied[self.bid, 3:] = tau_tot

    def predict(self, state: ObjectState, interaction: Interaction, horizon_s: float) -> Prediction:
        self._set_state(state)
        dt = self.m.opt.timestep
        n_push = int(round(interaction.duration_s / dt))
        n_total = max(n_push, int(round(horizon_s / dt)))
        for k in range(n_total):
            if k < n_push:
                self._apply_touches(interaction)
            else:
                self.d.xfrc_applied[self.bid] = 0.0
            mujoco.mj_step(self.m, self.d)
        self.d.xfrc_applied[self.bid] = 0.0
        # v0: the plugin's belief is taken as exact, so it reports zero uncertainty.
        return Prediction(state=self._get_state(), pos_std_m=0.0, rot_std_rad=0.0)
