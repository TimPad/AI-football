"""Synthetic fixtures for triangle constraints and the knee regression pass."""

import kit_touch_knee as knee
import numpy as np
import pytest
from ball_arcstep import run
from ball_flight import RADIUS
from ball_touch import anchor, energy, fit, solve, support_plane


def plane():
    return np.array([[[0.0, 0.0, -0.1], [0.0, 0.0, 0.1], [0.0, 0.26, 0.0]]])


def test_anchor_measures_triangle_interiors_in_mm():
    distance, normal = anchor(plane(), np.array([RADIUS + 0.001, 0.12, 0.0]))
    assert distance == pytest.approx(1.0)
    np.testing.assert_allclose(normal, [1.0, 0.0, 0.0])


@pytest.mark.parametrize('start', [-1, 0, 1])
def test_cut_for_a_partial_or_interior_interval(start):
    delta = np.array([[4.0, 7.0, 6.0], [3.0, 5.0, 4.0]])
    row, lo = support_plane(2, start, 1, -0.0002, 0.75, np.array([1.0, 0.0, 0.0]), delta, 0.15)
    reference = {-1: [0.75, 0], 0: [0.25, 0.75], 1: [0, 0.25]}[start]
    np.testing.assert_allclose(row.reshape(2, 3)[:, 0], reference)
    assert lo - row @ delta.ravel() == pytest.approx(0.35)


def test_solver_keeps_the_floor_and_neighbouring_foot_clear():
    x = np.tile([RADIUS + 0.007, RADIUS, 0.0], (9, 1))
    seen = []

    def check(y):
        # Mid-interval between two samples the other boot is closer than at the anchor.
        gap = (y[4, 0] + y[5, 0]) * 0.5 - (RADIUS + 0.005)
        seen.append(gap)
        return [(4, 1, gap, 0.5, np.array([1.0, 0.0, 0.0]))] if gap < 0.000075 else []

    y = solve(x, [(4, plane())], 25, check)
    assert min(seen) < 0 and not check(y)
    assert RADIUS < y[4, 0] < x[4, 0]
    assert min(y[:, 1]) >= RADIUS
    assert np.linalg.eigvalsh(energy(len(x), 30)).min() > 0


def test_unimprovable_standoff_and_empty_selection_preserve_input():
    x = np.tile([RADIUS + 0.00015, RADIUS, 0.0], (4, 1))
    np.testing.assert_array_equal(solve(x, [(1, plane())], 30, lambda _: []), x)
    x[2] = np.nan
    np.testing.assert_array_equal(fit(None, None, None, x, None, [], [], 25), x)


def test_knee_tails_exclude_between_track_jumps():
    q = np.zeros((8, 26, 3, 4))
    q[4:, [2, 6], 0, 3] = 3.0
    a = knee.dynamics(q, [np.arange(4), np.arange(4, 8)], 25, [1.0, 10.0, 20.0])
    np.testing.assert_array_equal(a, np.zeros(13))
    assert knee.dynamics(q, [np.arange(8)], 25, [1.0])[-1] == 4


def test_only_regressed_scenes_eligible_for_damping(monkeypatch):
    m = np.zeros((20, 3), int)
    m[:, 0] = np.arange(len(m))
    w = np.zeros((20, 26, 3, 4))
    w[::2, [2, 6], 0, 3] = 0.004
    smaller = w * 0.5

    def filtered(*args, **kwargs):
        return smaller

    assert knee.recover(m, w, w, None, None, 25, None, None, [4.0]) is w
    monkeypatch.setattr(knee, 'ease', filtered)
    result = knee.recover(m, smaller, w, None, None, 25, None, None, [4.0])
    np.testing.assert_allclose(result, smaller)
    assert knee.dynamics(result, [np.arange(20)], 25, [4.0])[-1] == 0


def test_stages_cannot_be_combined():
    with pytest.raises(ValueError, match='one refinement'):
        run(None, None, None, None, None, None, None, 1, True, True)
