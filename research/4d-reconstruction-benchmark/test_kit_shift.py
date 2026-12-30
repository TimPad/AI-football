"""Only synthetic court trajectories, rig transforms and colour patches."""

import numpy as np
from kit_motion import norm
from kit_pose_solver import projection
from kit_shift import shift_target
from kit_shift_fall import arc, carry, patches


def test_cut_requires_a_loaded_foot_and_is_invariant_to_world_origin():
    fps = 25
    t = np.arange(60) / fps
    center = np.stack([2 * np.cos(2 * t), np.ones(len(t)), 2 * np.sin(2 * t)], axis=1)
    p = np.repeat(center[:, None], 24, axis=1)
    h = np.tile([0.003, 0.12], (len(t) - 1, 1))
    steps = np.zeros((*h.shape, 3))
    contact = p[:-1, :2].copy()
    contact[:, :, 1] = 0
    contact[:, 1, 0] += 50
    shift, mass = shift_target(p, steps, h, contact, fps)
    assert np.all(mass[12:-12] > 0.5)
    assert norm(shift).max() <= 0.290001
    assert norm(shift[20]) > 0.1
    assert not shift[:, 1].any()
    offset = np.array([-5.0, 0, 16.0])
    np.testing.assert_allclose(shift_target(p + offset, steps, h, contact + offset, fps)[0], shift, atol=1.0e-10)
    lifted = shift_target(p, steps, h + 0.13, contact, fps)
    assert not any(x.any() for x in lifted)


def test_patches_ignore_neutral_floor_and_distant_kit_and_follow_both_colours():
    for channel in [0, 2]:
        rgb = np.full((120, 120, 3), 48, dtype=np.uint8)
        center = np.array([60.0, 60.0])
        assert not patches(rgb, center, 100)
        rgb[24:34, 24:34, channel] = 230
        rgb[50:68, 54:65, channel] = 180
        result = patches(rgb, center, 100)
        assert len(result) == 1
        point, hue, area = result[0]
        np.testing.assert_allclose(point, [59, 58.5])
        assert hue.argmax() == channel and 0.01 < area < 0.03
        assert not patches(rgb, center + 200, 100)


def fixture(n):
    w = np.zeros((n, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    p = w[:, :, :, 3]
    p[:, :, 2] = 5.0
    p[:, :, 1] = 0.9
    for side in (0, 4):
        p[:, side + 3, 0] = 0.12 if side else -0.12
        p[:, side + 2] = p[:, side + 3] + np.array([0.04, -0.31, 0.21])
        p[:, side + 1] = p[:, side + 2] + np.array([0.05, -0.27, -0.28])
        p[:, side] = p[:, side + 1] + np.array([0.0, -0.04, 0.15])
    cam = np.tile(np.diag([580.0, -580.0, 1.0]), (n, 1, 1))
    cam = np.concatenate([cam, np.zeros((n, 3, 1))], axis=2)
    return w, cam


def test_swing_keeps_lengths_support_and_pinned_ends_with_no_landmarks():
    n = 21
    w, cam = fixture(n)
    ix = [7, 6, 5, 4]
    guard = np.ones(n)
    guard[:3] = guard[-3:] = 0
    offset = np.column_stack([np.linspace(0, 4, n), -8 * np.sin(np.linspace(0, np.pi, n))])
    out = arc(w, cam, 25, ix, offset, guard, guard, np.zeros((n, 2, 3)))
    np.testing.assert_array_equal(out[guard == 0], w[guard == 0])
    np.testing.assert_array_equal(out[:, :4], w[:, :4])
    np.testing.assert_array_equal(out[:, 8:], w[:, 8:])
    p, q = [v[:, :, :, 3][:, ix] for v in (w, out)]
    assert np.max(abs(p - q)) > 0.01
    np.testing.assert_allclose(norm(np.diff(p, axis=1)), norm(np.diff(q, axis=1)), atol=1.0e-8)
    np.testing.assert_array_equal(p[:, 0], q[:, 0])


def test_trunk_correction_stops_at_palm_contact_and_leaves_stance_fixed():
    w, cam = fixture(25)
    w[15:, 16, 1, 3] = 0.08
    fit = np.zeros((25, 12, 3))
    fit[:, 6:8, :2] = projection(w[:, :, :, 3][:, [3, 7]], cam)[0] - [0, 12]
    fit[:, 6:8, 2] = 0.87
    out = carry(w, cam, fit, 25, 1, np.ones(25), np.ones((25, 2)))
    np.testing.assert_array_equal(out[:, :2], w[:, :2])
    np.testing.assert_array_equal(out[15:], w[15:])
    assert out[5, 7, 1, 3] > w[5, 7, 1, 3]
    p, q = [v[:, :, :, 3][:, 1:4] for v in (w, out)]
    np.testing.assert_allclose(norm(np.diff(p, axis=1)), norm(np.diff(q, axis=1)), atol=1.0e-8)


def test_flexion_derivative_matches_retraction_and_handles_extension():
    from kit_pose_solver import NODES, D, jacobian, retract
    from kit_shift import flexion

    w, _ = fixture(4)
    q = w[:, :, :, 3][:, NODES]
    angle, j = flexion(q, jacobian(q))
    dx = np.random.default_rng(42).normal(size=(4, D)) * 1.0e-7
    after, _ = retract(q, dx)
    new, _ = flexion(after, jacobian(after))
    np.testing.assert_allclose(new - angle, (j @ dx[:, :, None])[:, :, 0], atol=1.0e-10)
    q[:, 8:10] = 0.5 * (q[:, 6:8] + q[:, 10:])
    angle, j = flexion(q, jacobian(q))
    assert np.isfinite(j).all()
    np.testing.assert_allclose(angle, np.pi, atol=1.0e-6)


def test_linear_walk_has_no_knee_jerk_or_change_of_bend():
    from kit_shift_eval import derivatives

    w, _ = fixture(18)
    p = w[:, :, :, 3].copy()
    p[:, :, 0] += np.arange(len(w))[:, None] * 0.16
    accel, jerk = derivatives(p, 30)
    assert accel.shape == (16, 2)
    assert jerk.shape == (15, 2)
    assert max(np.max(jerk), np.max(accel)) < 1.0e-7
