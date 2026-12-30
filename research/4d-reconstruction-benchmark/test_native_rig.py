"""Rotation and fixed-link checks independent of private assets."""

import numpy as np
from native_rig import continuous, frame, ik, rot, swing, turn


def test_local_orientation_is_proper_without_phase_scale_or_shear():
    a = rot(np.array([[1, 0.1, 0], [0, 0.8, 0.2], [0, 0, 1.3]]))
    assert np.isclose(np.linalg.det(a), 1)
    np.testing.assert_allclose(a.T @ a, np.eye(3), atol=1.0e-10)
    np.testing.assert_allclose(frame([1.0, 0, 0], [0.0, 1, 0]), np.eye(3))


def test_unreachable_and_folded_limbs_respect_lengths():
    root = np.array([0.1, 0.88, 0.25])
    ref = np.array([0.0, 0.0, 1.0])
    for delta in [[0, -1.8, 0], [0, -0.6, 0], [0.0, 0.0, 0.0]]:
        knee, ankle = ik(root, root + delta, ref, 0.39, 0.4, ref)
        assert np.isclose(np.linalg.norm(knee - root), 0.39)
        assert np.isclose(np.linalg.norm(ankle - knee), 0.4)
        assert knee[2] > root[2]


def test_twist_keeps_bone_direction_and_quaternion_signs():
    v = np.array([0.0, 1.0, 0.0])
    t = np.array([0.0, 0.0, 1.0])
    q = swing(np.eye(3), v, t, np.array([1.0, 0.0, 0.0]), v)
    np.testing.assert_allclose(q @ v, t, atol=1.0e-8)
    np.testing.assert_allclose(turn(v, -v) @ v, -v, atol=1.0e-8)
    data = np.array([[[1.0, 0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]])
    np.testing.assert_array_equal(continuous(data)[:, :, 0], np.ones((3, 1)))
