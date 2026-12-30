"""Synthetic fixtures for the running contact and camera constrained swing passes."""

import numpy as np
from kit_motion import norm
from kit_pose_solver import projection
from kit_trace import corrected_projections
from kit_trace_fall import fit_lift
from kit_trace_run import plan, settle


def camera(n):
    return np.tile([[480.0, 0.0, 320.0, 0.0], [0.0, -480.0, 240.0, 0.0], [0.0, 0.0, 1.0, 0.0]], (n, 1, 1))


def test_measurement_gap_does_not_send_joints_to_image_origin():
    p = np.zeros((21, 12, 3))
    p[:, :, 2] = 5.0
    cam = camera(len(p))
    xy = projection(p, cam)[0]
    fit = np.concatenate([xy + [2.0, -3.0], np.ones((*xy.shape[:2], 1))], axis=2)
    fit[10] = 0.0
    fit[:, 0] = 0.0
    fit[8, 1, :2] = [1400, 800]
    target, weight = corrected_projections(p, cam, fit, 25)
    np.testing.assert_allclose(target[:, 0], xy[:, 0])
    assert not weight[:, 0].any()
    assert weight[10, 1] > 0.6
    np.testing.assert_allclose(target[10, 1:], xy[10, 1:] + [2.0, -3.0], atol=1.0e-6)


def support():
    return (
        np.full((13, 2), 0.004),
        np.full((12, 2), 0.004),
        np.zeros((12, 2, 3)),
        np.full(12, 4.0),
        25.0,
        np.ones((13, 2)),
        np.ones(13),
    )


def test_low_reachable_patch_is_loaded_and_striking_foot_is_untouched():
    args = support()
    args[2][4, :, 0] = 0.054
    args[5][4, 1] = 0.23
    quiet, lock, moving, swing, rise = plan(*args)
    assert not quiet[4].any()
    assert lock[4].tolist() == [True, False]
    assert moving[4].tolist() == [True, False]
    assert not swing.any() and not rise.any()


def test_excessive_step_does_not_displace_adjacent_anchors():
    args = support()
    args[2][4, 0, 0] = 0.33
    quiet, lock, _, swing, rise = plan(*args)
    assert swing[4, 0] and not lock[4, 0]
    assert lock[3, 0] and quiet[5, 0]
    assert not rise.any()


def test_no_stance_or_fall_for_slow_still_player():
    w = np.zeros((15, 26, 3, 4))
    assert settle(w, None, None, None, None, None, None, 25) is w


def test_lift_shares_load_with_pelvis_and_keeps_support_ankle():
    n = 10
    w = np.zeros((n, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    p = w[:, :, :, 3]
    p[:, :, 2] = 4.0
    p[:, [3, 7], 1] = 0.84
    p[:, [2, 6], 1] = 0.48
    p[:, [2, 6], 2] = 3.83
    p[:, [0, 1, 4, 5], 1] = 0.12
    p[:, 4:8, 0] = 0.25
    p[:, [0, 4], 2] = 3.82
    cam = camera(n)
    old = projection(p, cam)[0][:, 5]
    goal = old.copy()
    goal[4, 1] += 3.0
    free = np.zeros(n)
    free[3:7] = 1.0
    new = fit_lift(w, cam, goal, np.ones(n) * 70.0, 5, free, 25)
    q = new[:, :, :, 3]
    actual = projection(q, cam)[0][:, 5]
    assert norm(actual[4] - goal[4]) < 2.8
    np.testing.assert_allclose(q[:, 1], p[:, 1], atol=1.0e-7)
    np.testing.assert_allclose(new[free == 0], w[free == 0], atol=1.0e-7)
    for j in (0, 1, 2, 4, 5, 6):
        np.testing.assert_allclose(norm(q[:, j] - q[:, j + 1]), norm(p[:, j] - p[:, j + 1]), atol=1.0e-7)


def test_running_clock_excludes_both_edges_of_a_keeper_fall():
    from kit_trace_eval import intervals

    n = 121
    w = np.zeros((n, 26, 3, 4))
    w[:, 23, 0, 3] = np.arange(n) * 0.14
    w[:, 23, 1, 3] = 0.9
    w[:, 14, 1, 3] = 1.64
    w[:, [8, 16], 1, 3] = 0.75
    m = np.zeros((n, 4), int)
    m[:, 3] = 2
    w[60, 23, 1, 3] = 0.41
    sample = intervals(m, w, 25.0)
    assert sample['all'].all()
    assert not sample['run'][59:61].any()
    assert sample['run'][0] and sample['run'][-1]
    m[:, 3] = 1
    field = intervals(m, w, 25.0)
    assert field['run'].all() and not field['stand'][59:61].any()
