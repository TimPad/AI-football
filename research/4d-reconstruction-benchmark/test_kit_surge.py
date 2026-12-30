"""Synthetic turns and stance changes. No player data or footage required."""

import numpy as np
import pytest
from kit_motion import norm
from kit_surge import bridge, heading, soft_turn, stance, sweeps


def torso(yaw):
    points = np.zeros((len(yaw), 24, 3))
    axis = np.column_stack([np.cos(yaw), np.zeros(len(yaw)), -np.sin(yaw)])
    points[:, 10] = 0.21 * axis
    points[:, 18] = -0.21 * axis
    points[:, 3] = 0.1 * axis
    points[:, 7] = -0.1 * axis
    return points


@pytest.mark.parametrize('fps', [25, 30])
@pytest.mark.parametrize('sign', [-1, 1])
def test_excess_spin_across_seam(fps, sign):
    t = np.linspace(0, 1, round(0.74 * fps) + 1)
    yaw = 2.95 + sign * np.radians(378) * np.r_[np.zeros(6), t, np.ones(6)]
    y = heading(torso(yaw))
    windows = sweeps(y, fps)
    assert len(windows) == 1
    first, last = windows[0]
    result = y.copy()
    result[first : last + 1] += bridge(y, first, last, fps)
    unwrapped = np.unwrap(result)
    assert np.abs(np.diff(unwrapped)).sum() < np.radians(69)
    np.testing.assert_allclose(np.exp(1j * result[[first, last]]), np.exp(1j * y[[first, last]]), atol=1.0e-10)


def test_half_turn_and_slow_rotation_are_not_windings():
    assert not sweeps(np.linspace(0, np.pi, 13), 25)
    assert not sweeps(np.linspace(0, 2 * np.pi, 81), 25)


def test_sideways_run_does_not_force_player_to_look_forward():
    p = torso(np.linspace(2.9, 3.55, 24))
    p[:, :, 0] += np.arange(len(p))[:, None] * 0.18
    np.testing.assert_allclose(soft_turn(p, 25), 0)


def test_targeted_turn_redistributes_angular_speed():
    y = np.r_[np.zeros(12), np.linspace(0, 1.67, 6), np.full(12, 1.67)]
    result = y + soft_turn(torso(y), 25)
    assert np.max(abs(np.diff(result))) < np.max(abs(np.diff(y)))
    np.testing.assert_allclose(result[[0, -1]], y[[0, -1]], atol=0.01)


def test_sole_pressure_excludes_high_or_slow_pass():
    fps = 25
    high = np.full((17, 2), 0.12)
    high[4:8, 0] = 0.009
    step = np.zeros((17, 2, 3))
    step[:, :, 0] = 3.87 / fps
    run = np.full(len(step), 4.6)
    weight, near, goal = stance(high, step, run, fps)
    assert (weight[4:8, 0] > 1.0e5).any()
    assert not near[:, 1].any() and not weight[:, 1].any()
    assert np.all(goal <= norm(step) * fps)
    assert not stance(high, step, np.ones_like(run), fps)[0].any()
    for before, after in zip((weight, near, goal), stance(high, -step, run, fps), strict=True):
        np.testing.assert_allclose(before, after)


def test_pressure_choice_is_continuous_across_a_stride():
    from kit_surge import choose

    reference = np.zeros((22, 26, 3, 4))
    meta = np.column_stack([np.arange(22), np.zeros(22), np.repeat([1, 2], 11)]).astype(int)
    a = reference.copy()
    b = reference.copy()
    a[:, 23, 0, 3] = 0.03
    a[6, 23, 0, 3] = 0.18
    b[:, 23, 0, 3] = 0.01
    out = choose(meta, reference, a, b, 25)
    np.testing.assert_array_equal(out[:11], b[:11])
    np.testing.assert_array_equal(out[11:], a[11:])
    assert not reference.any()


def test_count_lifted_patches_and_regressions():
    from kit_surge_eval import summarize

    data = np.array([[1.1, 0.1, 1, 1, 0], [0.5, 1.3, 1, 1, 1], [1.9, 1.1, 0, 1, 1]])
    stats = summarize(data, np.zeros((2, 3), int))
    assert stats['resolved'] == stats['new'] == 1
    assert stats['before_persistent_count'] == stats['after_persistent_count'] == 2
    assert stats['after_near_floor'] == 2
    assert stats['after_shared_over'] == 1
    assert stats['before_shared_over'] == 0
    assert stats['before_run_over'] == stats['after_run_over'] == 2
