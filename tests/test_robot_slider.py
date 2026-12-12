"""#2 stand-in (single-motor slider): menu geometry, reach, force sign, feedback frames."""

import numpy as np
import pytest

from hitch.ir import Interaction
from hitch.objects import BoxSpec
from hitch.physics_mujoco import MujocoPhysics
from hitch.robots.slider import SliderCalibration, SliderSpec, ray_box_entry
from hitch.world import SimWorld

SPEC = BoxSpec()


def _setup(rail_y=0.0, object_xy=(0.0, 0.0), object_yaw=0.0):
    rs = SliderSpec(rail_y=rail_y)
    w = SimWorld(SPEC, rs.body_mjcf(), rs.actuator_mjcf(), object_xy=object_xy,
                 object_yaw=object_yaw)
    r = SliderCalibration(w, rs, SPEC.half_extents)
    w.wait(0.5)
    return w, r


def _pick(menu, F, T):
    return next(i for i in menu
                if np.isclose(np.linalg.norm(i.touches[0].force_O), F) and i.duration_s == T)


def test_ray_box_entry_known_answers():
    half = np.array([0.05, 0.05, 0.05])
    t, p = ray_box_entry(np.array([-0.2, 0.01, 0.0]), np.array([1.0, 0, 0]), half)
    assert np.isclose(t, 0.15) and np.allclose(p, [-0.05, 0.01, 0.0])
    assert ray_box_entry(np.array([-0.2, 0.06, 0.0]), np.array([1.0, 0, 0]), half) is None  # misses
    assert ray_box_entry(np.array([0.2, 0.0, 0.0]), np.array([1.0, 0, 0]), half) is None  # behind
    assert ray_box_entry(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0, 0]), half) is None  # inside


def test_menu_touches_minus_x_face_and_only_pushes():
    w, r = _setup(rail_y=0.02)
    menu = r.menu(w.observe())
    assert len(menu) == 9
    for it in menu:
        (t,) = it.touches
        assert np.allclose(t.point_O, [-0.05, 0.02, 0.0], atol=1e-4)
        f_W = w.observe().vec_to_world(t.force_O)
        assert f_W[0] > 0 and np.allclose(f_W[1:], 0, atol=1e-9)  # +x_W only: it cannot pull


def test_menu_rotated_box_is_in_object_frame():
    # box yawed +90 deg: the -x_W face is the object's -y face; push +x_W is object -y
    w, r = _setup(object_yaw=np.pi / 2)
    (t,) = r.menu(w.observe())[0].touches
    assert np.allclose(t.point_O, [0.0, 0.05, 0.0], atol=1e-4)
    assert np.allclose(t.force_O / np.linalg.norm(t.force_O), [0, -1, 0], atol=1e-6)


def test_menu_empty_when_rail_misses_box():
    w, r = _setup(rail_y=0.08)
    assert r.menu(w.observe()) == []


def test_reach_touches_without_moving_object():
    w, r = _setup()
    s0 = w.observe()
    assert r.reach(r.menu(s0)[0], s0)
    s1 = w.observe()
    assert np.linalg.norm(s1.pos_W - s0.pos_W) < 1e-4
    f, p = w.contact_forces_by_geom(r.tip_gid)
    assert 0.05 < f[0] < 0.2 and p is not None  # light +x preload on the object


def test_push_force_sign_and_size():
    # felt force is close to the request; the gap is the 0.05 kg tip's own inertia (m*a ~ 0.15 N)
    w, r = _setup()
    s0 = w.observe()
    it = _pick(r.menu(s0), 3.5, 0.1)
    r.reach(it, s0)
    fb = r.apply(it, w.observe())
    (ft,) = fb.touches_felt
    assert fb.ok and 3.2 < ft.force_O[0] < 3.5
    assert np.allclose(ft.point_O, [-0.05, 0.0, 0.0], atol=1e-3)


@pytest.mark.parametrize("rail_y,F,T", [(0.0, 5.0, 0.2), (0.02, 3.5, 0.05), (0.02, 3.5, 0.1)])
def test_felt_touch_replayed_through_physics_matches_reality(rail_y, F, T):
    # Frame check across the bridge: what the robot reports (object frame) fed back into the
    # physics plugin must reproduce what really happened. Wrong frames/signs would break this.
    w, r = _setup(rail_y=rail_y)
    s0 = w.observe()
    it = _pick(r.menu(s0), F, T)
    r.reach(it, s0)
    sc = w.observe()
    fb = r.apply(it, sc)
    w.wait(0.5)
    s1 = w.observe()
    replay = MujocoPhysics(SPEC).predict(sc, Interaction(fb.touches_felt, T), T + 0.5).state
    assert np.linalg.norm(s1.pos_W - replay.pos_W) < 3e-3
    assert abs(s1.yaw() - replay.yaw()) < np.deg2rad(1.0)
