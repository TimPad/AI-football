"""Synthetic tests for the slim revision. No footage or model required."""

import numpy as np
from native_lean import surface
from native_proportion_fit import restore_neck, support_delta, tilt_for_double_support
from native_proportions import proportions
from scipy.spatial.transform import Rotation


def test_isolated_bilateral_shape_and_support():
    p = np.array(
        [
            [0.085, 1.66, 0.08],
            [0.475, 0.85, 0.085],
            [0.175, 0.0, 0.169],
            [0.08, 1.8, 0.04],
            [0.15, 1.08, 0.04],
            [0.18, 0.5, 0.005],
        ]
    )
    q = proportions(p)
    np.testing.assert_array_equal(q[4:], p[4:])
    assert q[0, 1] > p[0, 1] and q[0, 0] < p[0, 0]
    assert q[1, 1] > p[1, 1]
    assert q[2, 1] == 0 and q[2, 2] < p[2, 2]
    assert q[3, 1] == p[3, 1]
    flip = np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(proportions(p[[0, 2, 3]] * flip), q[[0, 2, 3]] * flip)
    np.testing.assert_array_equal(proportions(p, 0), p)
    np.testing.assert_allclose(proportions(p, 0.6), 0.6 * q + 0.4 * p)
    _, normals, jac = surface(p, np.tile([0.0, 0.0, 1.0], (len(p), 1)), 1.0, proportions)
    assert np.all(jac > 0)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_neck_extension_follows_prone_torso_and_never_changes_gaze():
    w = np.tile(np.eye(4), (2, 26, 1, 1))
    w[:, 15, 1, 3] = 0.075
    w[:, 14, 1, 3] = 0.130
    w[:, 12, 1, 3] = 0.350
    w[1, :, :3, :] = Rotation.from_euler('x', 90, degrees=True).as_matrix() @ w[1, :, :3, :]
    old = w.copy()
    restore_neck(w)
    np.testing.assert_allclose(w[:, 14, :3, 3] - old[:, 14, :3, 3], [[0, 0.015, 0], [0, 0, 0.015]], atol=1.0e-10)
    np.testing.assert_allclose(w[:, 12, :3, 3] - w[:, 14, :3, 3], old[:, 12, :3, 3] - old[:, 14, :3, 3])
    np.testing.assert_array_equal(w[:, :, :3, :3], old[:, :, :3, :3])


def test_support_follows_contact_and_leaves_airborne_pose():
    old = np.array([[0, 0.02], [0.037, 0.001], [0.09, 0.12], [0.08, 0.22]])
    now = np.array([[0.007, 0.028], [0.03, -0.001], [0.094, 0.13], [0.091, 0.23]])
    delta = support_delta(old, now)
    np.testing.assert_allclose(delta, [-0.007, 0.002, 0, 0], atol=1.0e-10)
    assert np.all(now + delta[:, None] >= 0)


def test_double_contact_roll_does_not_change_leg_lengths_or_cross_track_gaps():
    w = np.tile(np.eye(4), (3, 26, 1, 1))
    w[:, :, 1, 3] = 1
    w[:, 0:4, 0, 3] = 0.11
    w[:, 4:8, 0, 3] = -0.11
    w[:, 0:8, 1, 3] = np.tile([0.03, 0.12, 0.52, 0.925], 2)
    w[:, 22, 1, 3] = 1.12
    w[:, 21, 1, 3] = 1.24
    w[:, 20, 1, 3] = 1.36
    old = w.copy()
    meta = np.array([[0, 1, 1, 1], [1, 2, 2, 1], [8, 1, 1, 1]])
    angle = tilt_for_double_support(w, np.zeros((3, 2)), np.array([[0.015, 0.002], [0.0, 0.0], [0.004, 0.004]]), meta)
    assert angle[0] < 0 and np.all(angle[1:] == 0)
    np.testing.assert_allclose(w[0, 1, 1, 3] - w[0, 5, 1, 3], -0.013, atol=1.0e-10)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 7), (3, 23), (7, 23), (23, 22), (22, 21), (21, 20)]:

        def gap(m, a=i, b=j):
            return np.linalg.norm(m[:, a, :3, 3] - m[:, b, :3, 3], axis=1)

        np.testing.assert_allclose(gap(w), gap(old), atol=1.0e-10)
    np.testing.assert_array_equal(w[:, :8, :3, :3], old[:, :8, :3, :3])
