"""Synthetic tests for stance, torso and constrained fall passes."""

import numpy as np
from kit_load_chain import load_leg
from kit_load_fall import bounded, cushion, ease_leg
from kit_load_step import resolve, safe_pose
from kit_load_turn import realign, yaw_track
from kit_motion import norm


def rig(n=15):
    w = np.zeros((n, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    p = w[:, :, :, 3]
    p[:] = [0.0, 0.9, 5.0]
    p[:, 14, 1] = 1.64
    p[:, 20, 1] = 1.28
    p[:, 15, 1] = 1.5
    p[:, 21, 1] = 1.18
    p[:, 22, 1] = 1.03
    for j, s in [(1, 1.0), (5, -1.0)]:
        p[:, j + 2] = [-0.11 * s, 0.91, 5.0 + 0.05 * s]
        p[:, j + 1] = [-0.09 * s, 0.52, 4.87 + 0.05 * s]
        p[:, j] = [-0.10 * s, 0.11, 5.0 + 0.05 * s]
        p[:, j - 1] = p[:, j] + [0.0, -0.01, -0.17]
        a = 10 if j == 1 else 18
        p[:, a + 1] = [-0.09 * s, 1.42, 5.0 + 0.05 * s]
        p[:, a] = [-0.23 * s, 1.42, 5.0 + 0.10 * s]
        p[:, a - 1] = [-0.27 * s, 1.20, 5.14]
        p[:, a - 2] = [-0.28 * s, 1.02, 4.99]
    return w


def camera(n):
    return np.tile([[480.0, 0.0, 320.0, 0.0], [0.0, -480.0, 240.0, 0.0], [0.0, 0.0, 1.0, 0.0]], (n, 1, 1))


def test_turn_needs_both_knees_and_reliable_face():
    w = rig()
    cam = camera(len(w))
    kp = np.zeros((len(w), 17, 3))
    kp[:, :, 0] = 320.0
    kp[:, :, 2] = 0.91
    kp[6:9, 0, 0] += 7.0
    kp[6:9, 13:15, 0] += 8.0
    theta = yaw_track(w, cam, kp, 25.0)
    assert theta[7] < -0.15 and abs(theta[0]) < abs(theta[7])
    kp[6:9, 14, 0] -= 12.0
    assert not yaw_track(w, cam, kp, 25.0).any()
    kp[6:9, 14, 0] += 12.0
    kp[6:9, 0, 2] = 0.1
    assert not yaw_track(w, cam, kp, 25.0).any()


def test_waist_adjustment_keeps_toes_fixed_and_does_not_turn_head():
    w = rig()
    moved = realign(w, np.linspace(-0.19, 0.17, len(w)))
    assert not np.allclose(moved[:, 10], w[:, 10])
    np.testing.assert_allclose(moved[:, 14, :, :3], w[:, 14, :, :3])
    np.testing.assert_allclose(moved[:, [0, 1, 4, 5], :, 3], w[:, [0, 1, 4, 5], :, 3], atol=1.0e-6)
    for i, j in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 23),
        (8, 9),
        (9, 10),
        (10, 11),
        (14, 15),
        (15, 20),
        (20, 21),
        (21, 22),
        (22, 23),
    ]:
        np.testing.assert_allclose(
            norm(moved[:, i, :, 3] - moved[:, j, :, 3]), norm(w[:, i, :, 3] - w[:, j, :, 3]), atol=1.0e-7
        )


def test_bounded_step_respects_two_active_limits():
    x = bounded(
        np.eye(3),
        np.array([3.0, 2.0, -3.0]),
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
        np.array([1.0, 2.0, 4.0]),
    )
    np.testing.assert_allclose(x, [1.0, 2.0, -2.0], atol=1.0e-7)


def test_no_intervention_in_still_pose():
    w = rig()
    assert resolve(w, None, None, 25.0, None, None, None) is w
    np.testing.assert_array_equal(cushion(w, None, None, 25.0, None, None, None), w)


def test_joint_space_plant_reduces_drift_and_preserves_links():
    w = rig()
    w[8:, :, :, 3] += np.array([0.042, 0.0, 0.0])
    free = np.ones(len(w), bool)
    free[:2] = free[-2:] = False
    v = load_leg(
        w,
        1,
        7,
        np.diff(w[:, 1, :, 3], axis=0),
        np.zeros(len(w) - 1, bool),
        np.full(len(w), 0.003),
        free,
        None,
        np.empty(0, int),
        25.0,
    )
    assert norm(v[8, 1, :, 3] - v[7, 1, :, 3]) < 0.016
    assert safe_pose(w, v, 1)
    np.testing.assert_array_equal(v[~free], w[~free])
    for j in (0, 1, 2):
        np.testing.assert_allclose(
            norm(v[:, j, :, 3] - v[:, j + 1, :, 3]), norm(w[:, j, :, 3] - w[:, j + 1, :, 3]), atol=1.0e-6
        )


def test_fall_window_limits_do_not_move_fixed_poses():
    w = rig()
    n = len(w)
    w[7, :, :, 3] += [0.02, 0.0, 0.01]
    free = np.zeros(n)
    free[3:12] = 1.0
    v = ease_leg(w, 5, camera(n), 25.0, free, np.zeros((n, 3)), np.zeros(n))
    np.testing.assert_allclose(v[free == 0], w[free == 0], atol=1.0e-8)
    np.testing.assert_array_equal(v[:, 8:], w[:, 8:])
    assert norm(np.diff(v[:, 6, :, 3], 2, axis=0)).max() < norm(np.diff(w[:, 6, :, 3], 2, axis=0)).max()
