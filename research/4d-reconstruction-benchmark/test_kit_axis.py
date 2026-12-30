"""Synthetic tests for the joint/ground pass and camera-space head direction."""

from types import SimpleNamespace

import numpy as np
from kit_axis import free_turn, limit, reposition
from kit_axis_eval import ground_samples
from kit_look import align, direction
from kit_motion import norm, spin
from kit_stride import logs


def skeleton(n):
    w = np.tile(np.eye(4)[:3], (n, 26, 1, 1))
    w[:, 10, 0, 3] = 0.21
    w[:, 18, 0, 3] = -0.21
    w[:, 14, 1, 3] = 1.57
    w[:, 15, 1, 3] = 1.50
    w[:, 12, 1, 3] = 1.8
    w[:, 13, 2, 3] = 0.12
    return w


def test_face_screen_side_and_absent_observation():
    n = 21
    w = skeleton(n)
    model = SimpleNamespace(inv=np.eye(4)[None], bones=[14])
    cam = np.tile([[100, 0, 0, 300], [0, -100, 0, 500], [0, 0, 0, 1.0]], (n, 1, 1))
    face = np.zeros((n, 5, 3))
    face[:, :, 0] = [310, 312, 307, 304, 296]
    face[:, :, 1] = [333, 330, 330, 333, 333]
    face[:, :, 2] = 0.87
    axis, _, confidence = direction(cam, face, w[:, 14, :, 3])
    assert np.all(axis[:, 0] > 0.7) and np.all(confidence > 0.7)
    before = w.copy()
    align(w, model, cam, face * 0, 25)
    np.testing.assert_array_equal(w, before)
    face[n // 2] = 0
    align(w, model, cam, face, 25)
    assert w[n // 2, 14, 0, 2] > 0.7
    np.testing.assert_allclose(w[:, 14, :, 3], before[:, 14, :, 3])
    np.testing.assert_allclose(norm(w[:, 13, :, 3] - w[:, 14, :, 3]), norm(before[:, 13, :, 3] - before[:, 14, :, 3]))


def test_limit_turns_and_forward_kinematics():
    w = skeleton(32)
    w[16:, [1, 5, 10, 14], :, :3] = spin(np.array([0.0, 2.2, 0.0]))
    w[:, 0, 2, 3] = 0.14
    model = SimpleNamespace(bones=[23, 1, 0], parent={1: 23, 0: 1})
    limit(w, model, 25, np.ones((32, 2)))
    r = w[:, :24, :, :3]
    assert np.rad2deg(norm(logs(r[1:] @ r[:-1].swapaxes(-1, -2)))).max() < 30
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1.0e-10)
    np.testing.assert_allclose(norm(w[:, 0, :, 3] - w[:, 1, :, 3]), 0.14, atol=1.0e-10)


def test_floor_correction_preserves_segment_lengths_in_extension():
    w = skeleton(2)
    w[:, 3, 1, 3] = 0.9
    w[:, 2, 1, 3] = 0.5
    w[1, 2, 2, 3] = 0.041
    w[:, 1, 1, 3] = 0.1
    before = w.copy()
    reposition(w, 1, np.array([[0, 0.01, 0], [0.01, 0.03, 0]]))
    assert np.all(w[:, 1, 1, 3] > 0.10)
    for src, dst in [(3, 2), (2, 1), (1, 0)]:
        np.testing.assert_allclose(
            norm(w[:, src, :, 3] - w[:, dst, :, 3]), norm(before[:, src, :, 3] - before[:, dst, :, 3]), atol=1.0e-10
        )


def test_sole_rise_does_not_remove_baseline_sample():
    sole = np.zeros((2, 3, 2))
    sole[1, 0, 0] = 0.31
    sole[:, 1, 1] = 0.01
    new = sole.copy()
    new[1, 1, 0] = 0.14
    new[1, 0, 0] = 0.14
    result = ground_samples(sole, new, np.array([[0], [1]]), np.array([3.1]), 25)
    np.testing.assert_allclose(result, [[7.75, 3.5, 3.1]])


def test_extra_winding_requires_free_feet_and_travel():
    w = skeleton(50)
    p = w[:, :, :, 3]
    theta = np.clip((np.arange(len(w)) - 10) / 19, 0, 1) * 2.12 * np.pi
    p[:, 10] = np.stack([np.cos(theta), np.zeros(len(w)), -np.sin(theta)], 1)
    p[:, 18] = 0
    p[:, 23, 1] = 0.99
    p[:, 23, 2] = np.arange(len(w)) * 0.12
    distance = np.ones((len(w), 2))
    assert free_turn(p, distance, 25) is not None
    distance[20, 0] = 0.17
    assert free_turn(p, distance, 25) is None
    p[:, 23, 2] = 0.12
    assert free_turn(p, distance + 1, 25) is None
