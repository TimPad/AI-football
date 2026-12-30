"""Synthetic tests for ball-only replay refinement, without weights or local footage."""

import cv2 as cv
import numpy as np
import pytest
from ball_benchmark import turn
from ball_flight import RADIUS, G, flight, project
from ball_light_fit import continuation, fit_pair, lift, patch_observations
from ball_reacquire import coherent_groups, ground_point, model
from ball_second_pass import associates, corroborate, regularize, repeat_mask, use_observations
from ball_shadows import spots
from test_ball_flight import samples


def test_repeated_frame_needs_temporal_contrast():
    measure = {str(i): [v] for i, v in enumerate([None, 8, 0.35, 9, 1, 1, 1, 1])}
    assert np.flatnonzero(repeat_mask(measure, 8)).tolist() == [2]


def test_short_zigzag_without_a_touch():
    _, p, x, s, d = samples()
    x[9, 1] += 0.048
    u = project(p, x)
    clear = np.zeros(len(x), bool)
    y = regularize(x, s, p, u, d, 25, clear, clear)
    assert np.max(abs(turn(x))) > 10
    assert np.max(abs(turn(y))) < 4
    np.testing.assert_array_equal(y[[0, -1]], x[[0, -1]])
    np.testing.assert_array_equal(x[:, 2], y[:, 2])
    d[9] = 0.1
    stopped = regularize(x, s, p, u, d, 25, clear, clear)
    np.testing.assert_array_equal(stopped[9], x[9])
    np.testing.assert_equal(regularize(x, s, p, u, d, 25, clear, ~clear), x)


def test_kick_and_missing_frames_are_not_interpolated():
    _, p, x, s, d = samples()
    x[13:, :2] = x[12, :2] + (x[13:, :2] - x[12, :2])[:, ::-1]
    s[4] = 0
    x[4] = np.nan
    mask = np.zeros(len(x), bool)
    np.testing.assert_equal(regularize(x, s, p, project(p, x), d, 25, mask, mask), x)


def test_new_candidates_need_both_neighbors_and_second_model():
    _, p, x, s, d = samples()
    u = project(p, x)
    s[8:11] = 1
    rows = {9: np.array([[*(u[9] + [4, 0]), 0.8, 14, 14]])}
    m = np.zeros(len(x), bool)
    hits = associates(x, s, p, u, d, 25, rows, m)
    assert list(hits) == [9]
    assert not corroborate(hits, [{'9': [0.1, 1]}, {'9': [0.8, 12]}])
    assert corroborate(hits, [{'9': [0.21, 3]}]) == hits
    y, used = use_observations(x, s, p, hits, m, 25)
    assert used == [9]
    assert np.linalg.norm(project(p[9], y[9]) - hits[9][:2]) < 4
    np.testing.assert_array_equal(y[s == 2], x[s == 2])
    s[:8] = 1
    assert not associates(x, s, p, u, d, 25, rows, m)


def test_elliptical_shadow_is_not_a_round_reflection():
    im = np.full((220, 240, 3), 195, np.uint8)
    cv.ellipse(im, (122, 118), (12, 5), 0, 0, 360, (102, 102, 102), -1)
    result = spots(im, np.array([120.0, 50.0]), 22)
    patches = patch_observations({'7': [None, 22, result]}, False)
    assert len(patches) == 1
    np.testing.assert_allclose(patches[0, :3], [7, 2, 68], atol=1)
    assert not len(patch_observations({'7': [None, 22, result]}, True))
    assert not spots(im * 0, np.array([120.0, 50.0]), 22)


def test_reflection_can_recover_a_short_bounce():
    _, p, x, s, d = samples(37)
    a, b = 10, 22
    true = flight(x, a, b, 1, 0, 25)
    floor = lift(true, p[a : b + 1], np.full(len(true), RADIUS))
    x[a : b + 1] = floor
    u = project(p, x)
    mirror = true.copy()
    mirror[:, 2] *= -1
    off = project(p[a : b + 1], mirror) - u[a : b + 1]
    obs = np.c_[np.arange(a, b + 1), off, true[:, 2] * 2][1:-1]
    first = {'a': 0, 'b': a, 'peak': 0.9}
    fit = continuation(x, s, p, u, d, 25, obs, first, True)
    assert fit is not None
    curve, report = fit
    assert report['b'] == b and report['kind'] == 'mirror'
    assert max(curve[:, 2]) == pytest.approx(max(true[:, 2]), abs=0.01)
    assert continuation(x, s, p, u, d, 25, obs[:2], first, True) is None
    assert continuation(x, s, p, u, d, 25, obs, first, False) is None
    s[15] = 0
    assert continuation(x, s, p, u, d, 25, obs, first, True) is None


def test_partial_flight_then_bounce_needs_both_sides():
    _, p, x, s, _ = samples(51)
    b, c, end = 21, 33, 38
    times = np.arange(c + 1)
    t = (times - b) / 25
    z = RADIUS + np.where(t < 0, -5, 2.95) * t - 0.5 * G * t * t
    x[: c + 1, 2] = z
    x[c : end + 1] = flight(x, c, end, 1, 0, 25)
    u = project(p, x)
    obs = np.c_[times, np.zeros(len(z)), 100 * z, z]
    args = (x, s, p, u, 25)
    cuts = ({'a': 0, 'b': b}, {'a': b, 'b': c})
    assert fit_pair(*args, obs[:b], *cuts) is None
    pair = fit_pair(*args, obs, *cuts)
    assert pair is not None
    result, report = pair
    assert report['touch'] == b
    np.testing.assert_allclose(result[: c + 1, 2], z, atol=0.01)


def test_stationary_object_above_player_is_not_a_lob():
    _, p, x, s, _ = samples()
    uv = project(p, x)
    ads = {i: np.array([[uv[3, 0], uv[3, 1] - 100, 0.91, 12, 12]]) for i in range(7)}
    ads[15] = np.array([[uv[15, 0], uv[15, 1] + 50, 0.7, 12, 12]])
    assert not list(coherent_groups(uv, s, ads, ads, 25))
    np.testing.assert_allclose(ground_point(p[0], uv[0]), x[0])
    path = model([0, 0, RADIUS, *x[16, :2], 1, 0.98], np.r_[x[0], x[-1]], 0, 16, 25, 25)
    np.testing.assert_allclose(path[[0, 16, 25]], x[[0, 16, 25]])
    assert min(path[:, 2]) >= RADIUS
