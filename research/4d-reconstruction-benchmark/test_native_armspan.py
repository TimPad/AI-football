"""Synthetic A-pose, moving elbow and finger samples, independent of the private model."""

import numpy as np
import pytest
from native_armspan import ARMS, arm_field, segments, shorter, targets
from native_lean import surface
from scipy.spatial.transform import Rotation


def fixture():
    w = np.tile(np.eye(4), (26, 1, 1))
    for sign, (s, e, h) in zip((1, -1), ARMS, strict=True):
        w[s, :3, 3] = [sign * 0.21, 1.39, -0.06]
        w[e, :3, 3] = [sign * 0.32, 1.17, -0.06]
        w[h, :3, 3] = [sign * 0.47, 0.99, 0.04]
    return w


def test_reduction_is_constant_through_rotation_and_flexion():
    w = np.tile(fixture(), (4, 1, 1, 1))
    w[:, 8, :3, 3] = w[:, 9, :3, 3] + Rotation.from_euler('x', [[0.0], [40.0], [70.0], [100.0]], degrees=True).apply(
        [0.15, -0.18, 0.1]
    )
    w[2, :, :3, :] = Rotation.from_euler('z', 70, degrees=True).as_matrix() @ w[2, :, :3, :]
    w[:, :, :3, 3] += np.arange(4)[:, None, None]
    q = shorter(w)
    np.testing.assert_array_equal(q[:, :, :3, :3], w[:, :, :3, :3])
    np.testing.assert_allclose(segments(q), 0.94 * segments(w))
    for s, e, h in ARMS:
        np.testing.assert_array_equal(q[:, s], w[:, s])
        for j in (e, h):
            np.testing.assert_allclose(
                q[:, j, :3, 3] - q[:, s, :3, 3], 0.94 * (w[:, j, :3, 3] - w[:, s, :3, 3]), atol=1.0e-10
            )
    np.testing.assert_allclose(segments(shorter(w, 1.5)), 0.91 * segments(w))
    np.testing.assert_array_equal(shorter(w, 0), w)
    with pytest.raises(ValueError):
        shorter(w, 2.0)


def test_palm_is_translated_as_a_whole_away_from_fixed_shorts():
    w = fixture()
    p = np.array(
        [
            [0.46, 0.939, 0.063],
            [0.49, 0.815, 0.117],
            [0.51, 0.91, 0.08],
            [0.2, 0.62, 0],
            [0.202, 0.72, 0.01],
            [0.14, 1.26, 0.11],
            [0.065, 1.62, 0.08],
            [0.16, 0.024, 0.044],
        ]
    )
    q = arm_field(w)(p, 1.0)
    np.testing.assert_allclose(q[:3], p[:3] + targets(w)[8])
    np.testing.assert_array_equal(p[3:], q[3:])
    np.testing.assert_allclose(np.diff(p[:3], axis=0), np.diff(q[:3], axis=0))
    flip = np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(arm_field(w)(p * flip, 1.0), q * flip)


def test_transition_is_smooth_and_preserves_axial_orientation():
    w = fixture()
    p = np.concatenate([np.linspace(w[a, :3, 3], w[b, :3, 3], 100) for a, b in [(10, 9), (9, 8)]])
    _, n, det = surface(p, np.tile([0.0, 0.0, 1.0], (len(p), 1)), 1.5, arm_field(w))
    assert det.min() > 0.6 and det.max() < 1.25
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)


def test_floor_support_uses_rotation_without_rescaling_the_arm():
    from native_arm_contact import LIMIT, length, lowest, restore

    poses = np.tile(fixture(), (5, 1, 1, 1))
    poses[:, :, 1, 3] -= 0.87
    pose = shorter(poses)
    # A single distal fingertip rigidly attached to the wrist.
    sample = np.array([[0.09, -0.118, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0]]).T
    cloud = (sample, np.zeros(1))
    meta = np.column_stack([np.arange(5), np.zeros((5, 3))])
    out, change = restore(poses, pose, meta, ARMS[0], (cloud, cloud))
    np.testing.assert_allclose(segments(pose), segments(out))
    np.testing.assert_array_equal(out[:, 10, :3, 3], pose[:, 10, :3, 3])
    assert np.all(length(change) <= LIMIT + 1.0e-9)
    assert np.max(abs(lowest(out, cloud, 8)[:, 1])) < 0.01
    assert np.min(lowest(pose, cloud, 8)[:, 1]) > 0.02


def test_support_smoothing_respects_track_boundaries_and_gaps():
    from native_arm_contact import neighbours

    meta = np.array([[0, 1, 3, 1], [1, 1, 3, 1], [2, 1, 4, 1], [4, 2, 4, 1], [5, 2, 4, 1], [6, 2, 4, 0]])
    a, b = neighbours(meta)
    assert set(zip(a, b, strict=True)) == {(0, 1), (3, 4)}
