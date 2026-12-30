"""Synthetic turns, fall eligibility and contact accounting."""

import numpy as np
from kit_brace import centre, course, pressure_plan, transfer
from kit_brace_eval import drift
from kit_brace_fall import seated


def arc(fps, straight=False):
    t = np.arange(fps * 2) / fps
    p = np.zeros((len(t), 24, 3))
    p[:, :, 1] = 1.0
    p[:, 23, 0] = 4 * t if straight else 2 * np.sin(t * 2)
    p[:, 23, 2] = 0 if straight else 2 * (1 - np.cos(t * 2))
    p[:, :, :] = p[:, 23:24].copy()
    return p


def test_direction_change_detected_at_both_frame_rates():
    for fps in (25, 30):
        assert np.all(course(arc(fps), fps)[2][9:-9] > 0.7)
        assert not course(arc(fps, True), fps)[2].any()
        assert not course(np.zeros((40, 24, 3)), fps)[2].any()


def test_weight_transfer_is_translation_invariant_and_requires_load():
    p = arc(30)
    step = np.zeros((59, 2, 3))
    h = np.zeros((59, 2))
    cop = np.tile([1.0, 0.0, 2.0], (59, 2, 1))
    v = np.array([50, 0, 110])
    a = transfer(p, step, h, cop, 30)
    b = transfer(p + v, step, h, cop + v, 30)
    np.testing.assert_allclose(centre(p + v), centre(p) + v, atol=1.0e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1.0e-8)
    assert a[2][20] > 0.5
    assert not transfer(p, step, h + 0.11, cop, 30)[2].any()


def test_support_stays_on_braking_leg_and_airborne_foot_is_free():
    step = np.zeros((12, 2, 3))
    step[:, 1, 0] = 0.2
    h = np.tile([0.004, 0.11], (12, 1))
    fixed, load, _ = pressure_plan(h, step, np.full(12, 4), 25)
    assert (fixed[:, 0] > 0.95).all()
    assert not load[:, 1].any()
    assert load.shape == (13, 2)


def test_recovery_of_a_missing_plant_does_not_freeze_whole_stride():
    step = np.zeros((22, 2, 3))
    step[:, :, 0] = 0.14
    fixed, _, _ = pressure_plan(np.full((22, 2), 0.012), step, np.full(22, 4), 30)
    assert 0 < np.sum(fixed > 0.6) < 22


def test_raising_sliding_sole_does_not_improve_same_point_measure():
    a = np.zeros((5, 3, 2))
    a[:, 0, :] = np.arange(5)[:, None] * 0.08
    b = a.copy()
    b[:, 1, :] = 0.08
    stats = drift(a, b, np.ones(4, bool), 25)
    assert stats['old'] == stats['released'] == stats['paired'] == 4
    assert stats['fixed_low'] == stats['new'] == 0
    b[:] = 0
    stats = drift(a, b, np.ones(4, bool), 25)
    assert stats['fixed_low'] == 4 and stats['paired_sum'] == 0


def test_swing_fall_requires_low_seat_and_a_bracing_arm():
    p = np.zeros((50, 24, 3))
    p[:, :, 1] = 0.9
    p[16:, 23, 1] = 0.21
    p[:, [1, 5], 1] = 0.13
    p[14:21, 5, 1] = 0.55
    assert not list(seated(p, 25))
    p[18:, 16, 1] = 0.07
    assert list(seated(p, 25)) == [(16, 1)]
    p[14:21, 1, 1] = 0.45
    assert not list(seated(p, 25))
