"""#1 stand-in (MuJoCo physics plugin): known-answer checks on units, signs and frames."""

import numpy as np
import pytest

from hitch.ir import Interaction, ObjectState, Touch, yaw_quat
from hitch.objects import BoxSpec
from hitch.physics_mujoco import MujocoPhysics

G = 9.81
SPEC = BoxSpec()  # 0.1 m cube, 0.5 kg, mu 0.4


@pytest.fixture(scope="module")
def phys():
    return MujocoPhysics(SPEC)


def _rest(phys, yaw=0.0, xy=(0.0, 0.0)):
    s = ObjectState(np.array([xy[0], xy[1], SPEC.half_extents[2]]), yaw_quat(yaw), np.zeros(3),
                    np.zeros(3))
    return phys.predict(s, Interaction((), 0.0), 0.5).state  # let contacts settle


def _push(point_O, force_O, T):
    return Interaction((Touch(np.array(point_O, float), np.array(force_O, float)),), T)


def test_no_touch_stays_put(phys):
    s0 = _rest(phys)
    s1 = phys.predict(s0, Interaction((), 0.0), 1.0).state
    assert np.linalg.norm(s1.pos_W - s0.pos_W) < 1e-5
    assert abs(s1.yaw() - s0.yaw()) < 1e-6


def test_below_friction_barely_moves(phys):
    # 1 N < mu*m*g = 1.96 N: rigid Coulomb says 0 m. MuJoCo's soft friction creeps ~0.1 mm.
    s0 = _rest(phys)
    s1 = phys.predict(s0, _push([-0.05, 0, 0], [1.0, 0, 0], 0.2), 0.8).state
    assert np.linalg.norm(s1.pos_W - s0.pos_W) < 5e-4


@pytest.mark.parametrize("F,T", [(3.0, 0.1), (4.0, 0.2), (5.0, 0.2)])
def test_slide_distance_matches_coulomb(phys, F, T):
    # push through the COM: accelerate with a = F/m - mu*g for T, then coast at -mu*g to rest.
    s0 = _rest(phys)
    s1 = phys.predict(s0, _push([-0.05, 0, 0], [F, 0, 0], T), T + 0.6).state
    a = F / SPEC.mass_kg - SPEC.mu * G
    d = 0.5 * a * T**2 + (a * T) ** 2 / (2 * SPEC.mu * G)
    dx = s1.pos_W[0] - s0.pos_W[0]
    assert dx == pytest.approx(d, rel=0.02)
    assert abs(s1.pos_W[1] - s0.pos_W[1]) < 1e-6 and abs(s1.yaw()) < 1e-6
    assert np.linalg.norm(s1.linvel_W) < 1e-3  # at rest again after the horizon


def test_offset_push_rotates_with_right_hand_sign(phys):
    # push +x on the -x face at y = +0.03: torque_z = r x F = (-0.05, 0.03, 0) x (F, 0, 0) = -0.03 F < 0
    # Gentle push on purpose: touches are body-fixed (SPEC ASSUMPTION), so a long hard off-center
    # push keeps turning with the box like a thruster (5 N, 0.2 s spins it ~266 deg).
    s0 = _rest(phys)
    s1 = phys.predict(s0, _push([-0.05, 0.03, 0], [3.0, 0, 0], 0.05), 0.6).state
    assert -np.pi / 2 < s1.yaw() < -0.05
    s2 = phys.predict(s0, _push([-0.05, -0.03, 0], [3.0, 0, 0], 0.05), 0.6).state
    assert 0.05 < s2.yaw() < np.pi / 2
    assert s1.yaw() == pytest.approx(-s2.yaw(), abs=1e-6)  # mirror symmetry


def test_touch_is_in_object_frame(phys):
    # box yawed +90 deg: object +x points along world +y, so an object-frame +x push moves it along +y_W
    s0 = _rest(phys, yaw=np.pi / 2)
    s1 = phys.predict(s0, _push([-0.05, 0, 0], [4.0, 0, 0], 0.2), 0.8).state
    d = s1.pos_W - s0.pos_W
    assert d[1] > 0.1 and abs(d[0]) < 1e-4


def test_predict_is_pure(phys):
    # same question twice -> same answer (no state leaks between queries)
    s0 = _rest(phys)
    it = _push([-0.05, 0.02, 0], [4.0, 0, 0], 0.15)
    a = phys.predict(s0, it, 0.7).state
    phys.predict(s0, _push([-0.05, 0, 0], [5.0, 0, 0], 0.2), 0.8)
    b = phys.predict(s0, it, 0.7).state
    assert np.array_equal(a.pos_W, b.pos_W) and np.array_equal(a.quat_WO, b.quat_WO)


def test_velocity_frames(phys):
    # angvel_W given in world must come back in world even when the box is rotated
    # (MuJoCo freejoint stores angular velocity in the BODY frame).
    R_x90 = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])  # 90 deg about +x
    s = ObjectState(np.array([0.0, 0.0, 1.0]), R_x90, np.array([0.1, 0.2, 0.3]),
                    np.array([0.0, 0.0, 1.0]))
    phys._set_state(s)
    back = phys._get_state()
    assert np.allclose(back.linvel_W, s.linvel_W) and np.allclose(back.angvel_W, s.angvel_W)
