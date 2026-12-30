"""Synthetic tests for support at release and image-space arm refinement."""

import numpy as np
import pytest
from native_arm_contact import lowest, neighbours
from native_armspan import ARMS, segments
from native_fit import project
from native_hand_floor import align, diffuse, solve_contact

CLOUD = (np.array([[0.08, -0.12, 0.04, 1.0, 0.0, 0.0, 0.0, 0.0]]).T, np.zeros(1))


def sample(heights):
    w = np.tile(np.eye(4), (len(heights), 26, 1, 1))
    w[:, 22, :3, 3] = [0, 0.45, 0.20]
    w[:, 21, :3, 3] = [0, 0.52, 0.10]
    w[:, 20, :3, 3] = [0, 0.60, 0]
    for sign, (s, e, h) in zip((1, -1), ARMS, strict=True):
        w[:, s + 1, :3, 3] = [sign * 0.06, 0.58, 0]
        w[:, s, :3, 3] = [sign * 0.20, 0.55, 0]
        w[:, e, :3, 3] = [sign * 0.34, 0.33, 0]
        w[:, h, :3, 3] = [sign * 0.48, 0.12, 0.08]
    w[:, :, 1, 3] += np.array(heights)[:, None]
    meta = np.column_stack((np.arange(len(w)), np.zeros((len(w), 3))))
    return w, neighbours(meta)


@pytest.mark.parametrize('ids', ARMS)
def test_support_corrects_penetration_and_lost_contact(ids):
    w, links = sample([0.025, -0.012, -0.05, -0.015, 0.034])
    q = solve_contact(w, ids, links, CLOUD, np.zeros((len(w), 1)))
    y = lowest(q, CLOUD, ids[2])[:, 1]
    assert np.all((y >= 0) & (y < 0.005))
    np.testing.assert_allclose(segments(w), segments(q), atol=1e-10)
    np.testing.assert_array_equal(w[:, :8], q[:, :8])
    np.testing.assert_array_equal(w[:, 20:], q[:, 20:])


def test_single_support_can_reach_using_torso_without_moving_feet():
    w, links = sample([0.055])
    w[:, 16, 1, 3] = 0.75
    q = solve_contact(w, ARMS[0], links, CLOUD, np.zeros((1, 1)))
    assert 0 <= lowest(q, CLOUD, 8)[0, 1] < 0.005
    np.testing.assert_array_equal(w[:, :8], q[:, :8])
    np.testing.assert_allclose(segments(w), segments(q), atol=1e-10)
    assert q[0, 20, 1, 3] < w[0, 20, 1, 3]
    for j in (20, 21, 10, 18):
        before, after = (np.linalg.norm(arr[0, j, :3, 3] - arr[0, j + 1, :3, 3]) for arr in (w, q))
        assert before == pytest.approx(after)


def test_no_pull_down_in_flight_or_across_missing_frames():
    w, links = sample([0.14, 0.17, 0.20])
    np.testing.assert_array_equal(w, solve_contact(w, ARMS[0], links, CLOUD, np.full((3, 1), 0.16)))
    meta = np.array([[0, 1, 2, 0], [1, 1, 2, 0], [3, 1, 2, 0], [4, 1, 2, 1]])
    x = diffuse(np.eye(4), neighbours(meta), 10)
    np.testing.assert_array_equal(x[2:], np.eye(4)[2:])


def test_projection_has_no_effect_on_protected_frames():
    w, links = sample([0.85] * 8)
    camera = np.tile(np.array([[1000, 0, 0, 0], [0, 1000, 0, 0], [0, 0, 1, 8.0]]), (len(w), 1, 1))
    goal = project(camera, w[:, :, :3, 3][:, [9, 8]]) + [4, 2]
    protected = np.zeros(len(w), bool)
    protected[-1] = True
    q = align(w, ARMS[0], links, camera, goal, np.ones((len(w), 2), bool), protected)
    np.testing.assert_array_equal(q[-1], w[-1])
    np.testing.assert_allclose(segments(w), segments(q), atol=1e-10)
    assert np.mean(abs(project(camera, q[:, :, :3, 3][:, [9, 8]]) - goal)) < 3.0
