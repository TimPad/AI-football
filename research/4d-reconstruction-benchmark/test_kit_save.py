"""Synthetic tests for running, camera-facing cues and goalkeeper recovery."""

from types import SimpleNamespace

import numpy as np
from kit_dive import bridge_knee, falls, follow_pair, surface_heights
from kit_motion import norm
from kit_save import sprint, turn_head


def matrices(n):
    w = np.tile(np.eye(4)[:3], (n, 26, 1, 1))
    w[:, 23, 1, 3] = 0.96
    w[:, 14, 1, 3] = 1.57
    w[:, 15, 1, 3] = 1.50
    w[:, 10, 0, 3] = 0.21
    w[:, 18, 0, 3] = -0.21
    w[:, [8, 16], 1, 3] = 0.86
    return w


def test_only_low_goalkeepers_trigger_dive():
    w = matrices(93)
    meta = np.zeros((len(w), 4), int)
    meta[:, 3] = 2
    assert not falls(meta, w, 25).any()
    w[43:47, 23, 1, 3] = 0.22
    mask = falls(meta, w, 25)
    assert mask[0] == mask[-1] == 0
    assert mask[40] > 0.8 and mask[44] > 0.99 and mask[50] > 0.8
    meta[:, 3] = 1
    assert not falls(meta, w, 25).any()


def test_pair_through_occlusion_recovers_positions_and_confidence():
    n = 21
    guide = np.tile([[-0.40, 0], [0.40, 0]], (n, 1, 1))
    guide[:, :, 1] = np.linspace(0, 0.35, n)[:, None]
    obs = guide.copy()
    obs[6:14] = obs[6:14, ::-1]
    weight = np.tile([0.7, 0.9], (n, 1))
    weight[5] = 0
    obs[5] = 0
    obs[10, 0] = obs[10, 1]
    result, reliability = follow_pair(obs, weight, guide)
    visible = np.ones(n, bool)
    visible[[5, 10]] = False
    np.testing.assert_array_equal(result[visible], guide[visible])
    np.testing.assert_allclose(reliability[8], [0.9, 0.7])
    assert not reliability[5].any()
    assert np.count_nonzero(reliability[10]) == 1
    assert reliability[10].max() == 0.9


def test_short_fold_corrected_only_between_compatible_endpoints():
    n = 23
    pose = np.zeros((n, 12, 3))
    pose[:, 8:10, 1] = -0.4
    pose[:, 10:, 1] = -0.8
    pose[10, 10, 1] = 0
    pose[1, 11, 1] = 0
    old = pose.copy()
    bridge_knee(pose, np.zeros(n, bool), 25)
    np.testing.assert_array_equal(pose, old)
    bridge_knee(pose, np.ones(n, bool), 25)
    np.testing.assert_array_equal(pose[:, 7::2], old[:, 7::2])
    np.testing.assert_allclose(pose[:, 10, 1], -0.8)
    np.testing.assert_allclose(norm(pose[:, 8:] - pose[:, 6:10]), 0.4)


def test_hand_floor_includes_deformed_fingers_and_skin_weights():
    w = matrices(2)
    w[:, 8, 1, 3] = 0.02
    w[:, 9, 1, 3] = 0.06
    model = SimpleNamespace(inv=np.tile(np.eye(4), (2, 1, 1)), bones=[8, 9])
    mesh = np.zeros((1, 29))
    mesh[0, 10] = 1
    mesh[0, 13:15] = [0.75, 0.25]
    mesh[0, 18] = -0.04
    bends = np.zeros((2, 4))
    bends[1, 0] = 1
    np.testing.assert_allclose(surface_heights(w, model, mesh, bends, [[8]])[:, 0], [0.03, -0.01])


def test_running_correction_skips_stationary_and_ball_contact():
    w = matrices(41)
    before = w.copy()
    sprint(w, None, None, np.ones((41, 2)), None, 25)
    np.testing.assert_array_equal(w, before)
    w[:, :24, 2, 3] += np.arange(41)[:, None] * 0.16
    before = w.copy()
    sprint(w, None, None, np.tile([0.14, 1.0], (41, 1)), None, 25)
    np.testing.assert_array_equal(w, before)


def test_head_uses_screen_side_and_ignores_floor_pose():
    n = 21
    w = matrices(n)
    camera = np.tile([[100, 0, 0, 300], [0, -100, 0, 500], [0, 0, 0, 1.0]], (n, 1, 1))
    face = np.zeros((n, 5, 3))
    face[:, :, 0] = [310, 312, 307, 304, 296]
    face[:, :, 1] = [333, 330, 330, 333, 333]
    face[:, :, 2] = 0.87
    parents = {
        21: 22,
        20: 21,
        11: 20,
        19: 20,
        15: 20,
        14: 15,
        12: 14,
        13: 14,
        10: 11,
        9: 10,
        8: 9,
        18: 19,
        17: 18,
        16: 17,
    }
    model = SimpleNamespace(inv=np.eye(4)[None], bones=[14], parent=parents)
    old = w.copy()
    turn_head(w, model, camera, face * 0, 25)
    np.testing.assert_array_equal(w, old)
    face[10] = 0
    turn_head(w, model, camera, face, 25)
    assert w[10, 14, 0, 2] > 0.6
    for j, k in parents.items():
        np.testing.assert_allclose(norm(w[:, j, :, 3] - w[:, k, :, 3]), norm(old[:, j, :, 3] - old[:, k, :, 3]))
    w[:, 23, 1, 3] = 0.18
    old = w.copy()
    turn_head(w, model, camera, face, 25)
    np.testing.assert_array_equal(w, old)


def test_running_keeps_reference_patch_even_when_boot_is_lifted():
    from kit_save_eval import running

    n = 5
    w = matrices(n)
    w[:, 23, 0, 3] = np.arange(n) * 0.14
    ref = np.zeros((n, 3, 2))
    ref[:, 1, 1] = 0.01
    before = ref.copy()
    after = ref.copy()
    before[:, 0, 0] = np.arange(n) * 0.08
    after[:, 0, 0] = np.arange(n) * 0.02
    after[2, 1, 0] = 0.08
    rows = running([w] * 3, [before, after, ref], np.arange(n), 25)
    np.testing.assert_allclose(rows[:, :2], [[2, 0.5]] * 4)
    np.testing.assert_array_equal(rows[:, 2], [0, 1, 1, 0])
    np.testing.assert_array_equal(rows[:, 4], [1, 0, 0, 1])
