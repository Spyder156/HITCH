"""Frame / rotation conventions of the language (hitch.ir). Known answers only."""

import numpy as np

from hitch.ir import ObjectState, quat_to_mat, rotation_angle_between, wrap_angle, yaw_quat


def _state(yaw=0.0, pos=(0.0, 0.0, 0.0)):
    return ObjectState(np.array(pos, float), yaw_quat(yaw), np.zeros(3), np.zeros(3))


def test_identity_quat_is_identity_matrix():
    assert np.allclose(quat_to_mat(np.array([1.0, 0, 0, 0])), np.eye(3))


def test_yaw_90_maps_x_to_y_right_handed():
    # +90 deg about +z (CCW seen from above): x_O -> +y_W, y_O -> -x_W
    R = quat_to_mat(yaw_quat(np.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R @ [0, 1, 0], [-1, 0, 0])
    assert np.isclose(np.linalg.det(R), 1.0)


def test_quat_order_is_wxyz():
    # 180 deg about x: [w,x,y,z] = [0,1,0,0] flips y and z
    assert np.allclose(quat_to_mat(np.array([0.0, 1, 0, 0])), np.diag([1, -1, -1]))


def test_point_round_trip_and_known_offset():
    s = _state(yaw=np.pi / 2, pos=(1.0, 2.0, 0.5))
    # object point (+0.1, 0, 0) is 0.1 m along world +y from the COM
    assert np.allclose(s.point_to_world([0.1, 0, 0]), [1.0, 2.1, 0.5])
    p = np.array([0.3, -0.2, 0.7])
    assert np.allclose(s.point_to_object(s.point_to_world(p)), p)
    assert np.allclose(s.vec_to_object(s.vec_to_world(p)), p)


def test_yaw_extraction_and_wrap():
    for y in (-3.0, -1.0, 0.0, 0.5, 3.0):
        assert np.isclose(_state(yaw=y).yaw(), y)
    assert np.isclose(wrap_angle(3 * np.pi / 2), -np.pi / 2)
    assert np.isclose(rotation_angle_between(yaw_quat(0.0), yaw_quat(0.3)), 0.3)
    # q and -q are the same rotation
    assert np.isclose(rotation_angle_between(yaw_quat(0.3), -yaw_quat(0.3)), 0.0)
