"""Synthetic contact, reach and digit checks, without local replay assets."""

import numpy as np
import pytest
from native_armspan import ARMS, segments
from native_palm import Hand, axes, episodes, fingers, place_elbow, pressure_pose, swing
from scipy.spatial.transform import Rotation


def test_contact_margins_do_not_cross_frames_or_tracks():
    meta = np.array([[0, 1, 7, 0], [1, 1, 7, 0], [1, 3, 8, 1], [2, 1, 7, 0], [4, 1, 7, 0], [5, 1, 7, 0]])
    r = list(episodes(meta, np.array([False, True, False, False, False, True]), 3))
    assert len(r) == 2
    for (ix, d), a, b in zip(r, ([0, 1, 3], [4, 5]), ([1, 0, 1], [1, 0]), strict=True):
        np.testing.assert_array_equal(ix, a)
        np.testing.assert_array_equal(d[:, 0], b)


def test_open_and_release_keep_wrist_seam_and_separate_thumb():
    p = np.array([[0.0, 0.0, 0.0], [8.0, -40.0, 9.0], [45.0, 117.0, 46.0], [28.0, 173.0, 12.0], [14.0, 150.0, -32.0]])
    loaded, rolled = fingers(p), fingers(p, True)
    np.testing.assert_array_equal(loaded[:2], p[:2])
    np.testing.assert_array_equal(rolled[:2], p[:2])
    assert loaded[2, 2] > rolled[2, 2] > p[2, 2]
    assert loaded[3, 0] < rolled[3, 0] < p[3, 0]
    assert loaded[-1, 2] < rolled[-1, 2] < p[-1, 2]


def test_short_arc_interpolation_across_wrap():
    a = Rotation.from_euler('y', [[175.0]], degrees=True).as_matrix()
    b = Rotation.from_euler('y', [[-175.0]], degrees=True).as_matrix()
    np.testing.assert_allclose(swing(a, b, np.array([[0.5]]))[0], np.diag([-1, 1, -1]), atol=1.0e-12)


def arm(side, n=15):
    s, e, h = ARMS[side]
    w = np.tile(np.eye(4), (n, 26, 1, 1))
    w[:, s + 1, :3, 3] = [0, 0.49, 0]
    w[:, s, :3, 3] = [0.14, 0.49, 0]
    w[:, e, :3, 3] = [0.27, 0.28, 0]
    w[:, h, :3, 3] = [0.16, 0.07, 0.07]
    w[:, :, :3, :3] *= 0.01
    return w


@pytest.mark.parametrize('side', [0, 1])
def test_contact_preserves_rig_and_releases_without_stretch(side):
    w = arm(side)
    hand = Hand.__new__(Hand)
    hand.sign = 1 - 2 * side
    hand.basis = axes(hand.sign)
    hand.ids = ARMS[side]
    hand.relative = hand.basis
    # Distinct heel and finger pads with a blend only at the distal point.
    p = np.array([[3.0, 3.0, 1.0], [3.0, 13.0, -2.0]]) @ hand.basis.T
    points = np.column_stack([p, np.ones(2), np.zeros((2, 4))])
    hand.cloud = points.T, np.zeros(2)
    hand.vectors = [np.zeros((6, 2)), np.zeros((6, 2))]
    hand.vectors[0][:3, 1] = hand.basis[:, 1] * 0.6
    distance = np.array([11, 8, 5, 2, 0, 0, 0, 0, 0, 0, 0, 2, 5, 8, 11])[:, None]
    gap = np.where(distance == 0, 0.001, 0.04)
    q, weights = pressure_pose(w, hand, distance, gap)
    np.testing.assert_array_equal(w[[0, -1]], q[[0, -1]])
    np.testing.assert_allclose(segments(w), segments(q), atol=1e-10)
    np.testing.assert_array_equal(w[:, :8], q[:, :8])
    assert np.all(weights >= 0) and np.all(weights.sum(1) <= 1.00001)
    assert weights[7, 0] > weights[3, 0]
    y = hand.vertices(q, weights).min(1)
    assert np.all(y[4:11] >= 0) and np.max(y[4:11]) < 0.01


def test_unreachable_anchor_never_lengthens_arm():
    w = arm(0, 1)
    lengths = segments(w)
    place_elbow(w, ARMS[0], np.array([[0.16, -2.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(segments(w), lengths, atol=1e-10)
    assert w[0, 8, 1, 3] > -0.05


def test_straight_arm_can_bend_when_goal_is_collinear():
    w = arm(0, 1)
    w[0, 9, :3, 3] = [0.14, 0.24, 0]
    w[0, 8, :3, 3] = [0.14, -0.01, 0]
    lengths = segments(w)
    place_elbow(w, ARMS[0], np.array([[0.14, 0.09, 0]]), np.zeros((1, 3)))
    np.testing.assert_allclose(segments(w), lengths, atol=1.0e-10)
    np.testing.assert_allclose(w[0, 8, :3, 3], [0.14, 0.09, 0])
