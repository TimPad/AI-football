"""Only synthetic tracks and poses. No archive or character assets."""

import numpy as np
from kit_motion import phase_path, protect, recover, safe_track, segments, spin, stabilize, toward


def test_support_penalty_keeps_a_planted_patch_still():
    t = np.arange(20.0)
    p = np.stack([t * 0.023, t * 0, t * 0], axis=1)
    w = np.zeros(19)
    w[4:15] = 110
    result = stabilize(p, w, 0.35)
    assert np.ptp(result[4:15, 0]) < 0.05
    assert abs(result[9:11, 0].mean() - p[9:11, 0].mean()) < 1.0e-10
    np.testing.assert_allclose(stabilize(p, 0, 0.4), p, atol=1.0e-8)


def test_phase_stays_causal_across_wrap_and_missing_observations():
    truth = np.arange(15) * 3 + 26
    cost = np.ones((len(truth), 30))
    cost[np.arange(len(truth)), truth % 30] = 0
    cost[4:10] = 0
    phase = phase_path(cost, np.full(len(truth), 3.0))
    assert np.min(np.diff(phase)) > 1.8
    np.testing.assert_allclose(phase[3:-3], truth[3:-3], atol=0.1)


def test_no_bridge_after_missing_actor_or_cut():
    meta = np.array([[0, 1, 7], [0, 2, 8], [1, 1, 7], [3, 1, 7], [4, 1, 7]])
    world = np.zeros((5, 26, 4, 4))
    world[4, 23, 0, 3] = 2.0
    assert [s.tolist() for s in segments(meta, world)] == [[0, 2], [3], [4], [1]]


def test_real_contact_is_frozen_without_lag():
    contact = np.ones(17)
    contact[8] = 0
    gain = protect(contact, 25)
    assert gain[8] == 0 and gain[3] == 1
    np.testing.assert_allclose(gain, gain[::-1])
    assert np.all(np.diff(gain[8:]) >= 0)


def test_rotation_takes_short_path_at_yaw_boundary():
    a, b = spin(np.deg2rad([[0, 176.0, 0], [0, -174.0, 0]]))
    halfway = toward(a[None], b[None], np.array([0.5]))[0]
    assert halfway[0, 0] < -0.999
    np.testing.assert_allclose(halfway.T @ halfway, np.eye(3), atol=1.0e-9)


def test_recovery_keeps_confirmed_joints_and_rejects_neighbour(tmp_path):
    uv = np.zeros((2, 17, 3))
    good = np.zeros((2, 17), bool)
    good[0, 9] = True
    uv[0, 9] = [1, 2, 1]
    obs = np.ones((2, 17, 3))
    obs[0, :, :2] = 0
    obs[0, 13] = [2, 4, 1]
    obs[1, :, 0] = 95
    file = tmp_path / 'missing.npz'
    np.savez(file, idx=np.array([0, 1]), uv=obs)
    cam = np.broadcast_to(np.diag([100, 100, 1, 1])[:3], (2, 3, 4)).copy()
    assert recover(uv, good, cam, np.array([[0.0, 0.0, 1.0]] * 2), file) == 3
    assert good[0, 12] and not good[1].any()
    assert uv[0, 9].tolist() == [1, 2, 1]


def test_no_new_boot_contact_or_single_frame_replacement():
    w = np.tile(np.eye(4), (12, 26, 1, 1))
    alt = w.copy()
    alt[5, 1, 0, 3] = 1.01
    ball = np.tile([1.0, 0, 0], (12, 1))
    assert safe_track(w, alt, ball, None, 25) is w


def test_forefoot_clearance_prefers_moving_the_foot_in_the_air():
    from kit_motion import separate

    axis = np.tile([1.0, 0.0, 0.0], (18, 1))
    v, w = separate([0.038 * axis, -0.038 * axis], [np.zeros(18), np.full(18, 0.09)], axis, 1.0)
    assert np.all(v[:, 0] > 0) and np.all(w[:, 0] < 0)
    assert np.all(abs(w[:, 0]) > abs(v[:, 0]))
    assert np.all(0.076 + v[:, 0] - w[:, 0] > 0.135)
    np.testing.assert_array_equal(v[:, 1:], 0.0)
