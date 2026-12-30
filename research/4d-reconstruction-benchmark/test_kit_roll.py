"""Synthetic tests for stance handoff and low goalkeeper poses."""

import numpy as np
from kit_motion import norm
from kit_roll import absorb, contact_profile, step_fit
from kit_roll_keeper import floor_phase


def test_anchor_overrules_swing_and_drops_in_air():
    foot = np.zeros((17, 3, 2))
    foot[:, 1, 1] = 0.012
    foot[5:13, 0] = np.arange(1, 9)[:, None] * 0.21
    foot[13:, 0] = foot[12, 0]
    foot[8:11, 1] += 0.15
    floor, slide, weight, lift, anchor = contact_profile(foot, 25)
    assert np.all(anchor[:5] == 1)
    assert np.all(anchor[7:11] == 0)
    assert np.all(weight[8:10] == 0)
    assert weight[3] > weight[5]
    assert np.max(lift[:5]) < 0.001 and lift[9] > 0.025
    assert (floor[8:11] > 0.10).all()
    np.testing.assert_allclose(slide[6], [0.21, 0, 0])


def test_roll_requires_split_overhead_reach_and_low_head():
    p = np.zeros((70, 26, 3))
    raw = np.zeros((70, 17, 3))
    p[:, 23, 1] = 0.9
    p[23:, 23, 1] = 0.22
    p[:, 14, 1] = 0.88
    p[37:, 14, 1] = 0.32
    p[21, 16, 1] = 1.20
    assert floor_phase(p, raw, 30) is None
    p[21, 5, 0] = 1.1
    assert floor_phase(p, raw, 30) == ('roll', 23, 69)
    p[21, 16, 1] = 0.92
    assert floor_phase(p, raw, 30) is None


def test_dont_bridge_visible_standup_or_long_gap():
    p = np.zeros((80, 26, 3))
    p[:, 23, 1] = 0.96
    p[12:, 23, 1] = 0.24
    p[32:49, 23, 1] = 0.73
    raw = np.zeros((80, 17, 3))
    assert floor_phase(p, raw, 25) == ('side', 12, 79)
    raw[:, 0, 2] = 0.87
    raw[::5] = 0
    assert floor_phase(p, raw, 25) is None
    raw[:] = 0
    p[32:70, 23, 1] = 0.71
    assert floor_phase(p, raw, 25) is None


def test_no_stance_edit_at_kick_or_floor_contact():
    w = np.tile(np.eye(4)[:3], (30, 26, 1, 1))
    w[:, 23, 1, 3] = 0.92
    w[:, 14, 1, 3] = 1.54
    w[:, [8, 16], 1, 3] = 0.84
    orig = w.copy()
    assert not step_fit(w, None, None, np.tile([0.17, 1.0], (30, 1)), None, 30)
    np.testing.assert_array_equal(w, orig)
    w[:, 16, 1, 3] = 0.11
    assert not step_fit(w, None, None, np.ones((30, 2)), None, 30)


def test_lumbar_correction_keeps_chain_lengths_and_head_rotation():
    w = np.tile(np.eye(4)[:3], (25, 26, 1, 1))
    w[:, 22, 1, 3] = 0.96
    w[:, 21, 1, 3] = 1.09
    w[:, 20, 1, 3] = 1.22
    w[:, 14, 1, 3] = 1.56
    out = w.copy()
    out[:, 8:23, 0, 3] = np.where(np.arange(25) % 2, 0.025, -0.025)[:, None]
    x = out[:, 20, 0, 3].copy()
    absorb(w, out, np.ones(25), 25)
    for i, j in [(22, 21), (21, 20), (20, 14), (20, 8)]:
        np.testing.assert_allclose(
            norm(w[:, i, :, 3] - w[:, j, :, 3]), norm(out[:, i, :, 3] - out[:, j, :, 3]), atol=1e-8
        )
    np.testing.assert_array_equal(out[:, 8:21, :, :3], w[:, 8:21, :, :3])
    assert np.std(out[:, 20, 0, 3]) < np.std(x) * 0.25


def test_forefoot_guard_rejects_new_crossing_during_ball_contact():
    from kit_roll import toe_guard

    # The correction is blocked by the kick. Retain the verified input when
    # it would otherwise introduce a collision between the forefeet.
    old = np.tile(np.eye(4)[:3], (12, 26, 1, 1))
    old[:, 0, 0, 3] = 0.21
    new = old.copy()
    new[5, 0, 0, 3] = 0.08
    from types import SimpleNamespace

    model = SimpleNamespace(bones=[0], inv=np.eye(4)[None])
    pair = [(np.array([0]), np.array([[0], [0], [0], [1.0]]))] * 2
    toe_guard(new, old, model, pair, np.zeros((len(new), 3)), 25, np.zeros((len(new), 2)), None)
    np.testing.assert_array_equal(new, old)
