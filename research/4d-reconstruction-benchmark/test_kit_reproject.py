"""Synthetic checks of occlusions, stance and held-out projection evidence."""

import numpy as np
from kit_motion import norm
from kit_pose_solver import ENDS, projection
from kit_reproject import match_fall, patches, solve, targets


def test_crossed_ankles_merged_hands_and_foreground_player():
    xy = np.zeros((4, 12, 2))
    xy[:, ::2, 0] = 18
    xy[:, 1::2, 0] = 65
    found = xy.copy()
    found[0, 10:] = xy[0, 10:][::-1]
    found[1, 5] = found[1, 4]
    found[2, :2, 1] += 80
    found[3, 4, 1] += 64
    recovered, weight = match_fall(found, np.ones((4, 12)), xy, np.full(4, 100.0))
    np.testing.assert_array_equal(recovered[0], xy[0])
    assert weight[0, 10:].min() == 1
    assert weight[1, 4] == 1 and weight[1, 5] == 0
    assert not weight[2].any()
    assert weight[3, 4] == 0 and weight[3, 5] == 1
    assert found[0, 10, 0] == 65


def test_ground_point_uses_both_frames_and_releases_when_airborne():
    x = np.zeros((5, 3, 2))
    x[:, 1, 0] = [0, 0.13, 0.01, 0.14, 0.12]
    x[:, 1, 1] = [0.01, 0.001, 0.1, 0.11, 0.13]
    x[:, 0, 0] = [0.1, 0.2, 0.3, 0.4, 0.5]
    x[:, 0, 1] = [0.0, 0.001, 0.06, 0.19, 0.3]
    height, slide, w = patches(x, 25)
    np.testing.assert_allclose(slide[0], [0.001, 0, 0])
    assert height[0] == 0 and w[0] > 1.0e6 and w[-1] == 0


def example():
    body = np.array(
        [[0.2, 1.4, 0], [0.2, 1.1, 0.07], [0.28, 0.97, 0.26], [0.12, 0.91, 0], [0.15, 0.49, 0.11], [0.16, 0.09, 0]]
    )
    base = np.tile(np.stack([body, body * [-1, 1, 1]], axis=1).reshape(1, 12, 3), (18, 1, 1))
    cam = np.tile([[115, 0, 0, 110], [0, -115, 0, 210], [0, 0, 0, 1.0]], (18, 1, 1))
    cam[:, 0, 3] += np.linspace(0, 200, 18)
    return base, cam


def test_held_out_outlier_does_not_change_interpolated_residual_on_pan():
    base, cam = example()
    xy, _ = projection(base, cam)
    found = xy + [1.0, 2.0]
    ok = np.ones(found.shape[:2], bool)
    ok[::5] = False
    found[::5] = [221.0, 190.0]
    pred, _ = targets(base, cam, found, ok, 25, None)
    np.testing.assert_allclose(pred, xy + [1.0, 2.0])


def test_pinned_kick_rigid_limbs_still_sole_and_better_arm_projection():
    base, cam = example()
    uv, _ = projection(base, cam)
    uv[:, 4] += np.array([6, 0])
    evidence = (uv, np.ones((len(uv), 12)))
    contact = (np.zeros((18, 2)), np.zeros((17, 2, 3)), np.full((17, 2), 1.0e7))
    gain = np.ones(18)
    gain[:2] = 0
    q, _ = solve(base, cam, evidence, contact, gain, 25, None)
    np.testing.assert_allclose(base[:2], q[:2], atol=1.0e-10)
    np.testing.assert_allclose(norm(q[:, ENDS] - q[:, ENDS - 2]), norm(base[:, ENDS] - base[:, ENDS - 2]), atol=1.0e-9)
    assert np.max(abs(np.diff(q[:, 10:, 0], axis=0))) < 0.0002
    assert np.median(norm(projection(q, cam)[0][:, 4] - uv[:, 4])) < 3.0


def test_guard_keeps_original_on_worse_or_missing_fall_evidence():
    from kit_pose_solver import NODES
    from kit_reproject import improves_fall

    base, cam = example()
    w = np.tile(np.eye(4)[:3], (len(base), 26, 1, 1))
    w[:, :, :, 3][:, NODES] = base
    q = w.copy()
    q[:, :, 0, 3] += 0.12
    raw = np.zeros((len(w), 17, 3))
    raw[:, 1:13, :2] = projection(base, cam)[0]
    valid = np.ones((len(w), 12), bool)
    low = np.ones(len(w))
    assert not improves_fall(w, q, cam, raw, valid, low)
    assert improves_fall(q, w, cam, raw, valid, low)
    valid[:] = False
    assert not improves_fall(q, w, cam, raw, valid, low)
