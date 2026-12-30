"""Synthetic checks of phase, ball timing, turn speed and contact tracking."""

import numpy as np
from kit_impact import arc, estimate, pixels, shot_windows
from kit_motion import norm, spin
from kit_stride import cap_turns, logs, patch_data, untwist
from kit_turns import winding


def test_turn_over_wrap_uses_short_path_and_pins_contact():
    angles = np.deg2rad([150, 155, 165, 179, -178, -175, -110, -100, -90, -85, -82, -80])
    r = spin(angles[:, None] * [0, 1, 0])[:, None]
    locked = np.zeros(len(r), bool)
    locked[[0, 1, -1]] = True
    after = cap_turns(r, np.deg2rad(22.0), locked) @ r
    turns = np.rad2deg(norm(logs(after[1:] @ after[:-1].swapaxes(-1, -2))))
    np.testing.assert_allclose(after[locked], r[locked], atol=1.0e-10)
    assert turns.max() < 23
    # The correction for the later 65° jump spreads into adjacent frames.
    # Check winding over the entire track and the isolated wrap independently.
    np.testing.assert_allclose(turns.sum(), 130.0, atol=1.0e-7)
    short = r[3:5]
    np.testing.assert_allclose(cap_turns(short, np.deg2rad(22.0), np.zeros(2, bool)) @ short, short, atol=1.0e-10)
    np.testing.assert_allclose(np.linalg.det(after), 1.0, atol=1e-10)


def test_full_turn_requires_free_run_and_visible_ball():
    n = 48
    yaw = np.clip((np.arange(n) - 12) / 17, 0, 1) * 2.34 * np.pi
    w = np.zeros((n, 26, 3))
    w[:, 10] = np.stack([np.cos(yaw), np.zeros(n), -np.sin(yaw)], axis=1)
    w[:, 23, 0] = np.arange(n) * 0.1
    w[:, 23, 1] = 1.0
    ball = np.tile([8.0, 0.105, 9.0], (n, 1))
    assert winding(w, ball, 25) is not None
    ball[18] = [100, 100, 100]
    assert winding(w, ball, 25) is None
    ball[18] = [1.8, 0.105, 0.05]
    assert winding(w, ball, 25) is None
    w[:, 23, 0] = 0
    ball[18] = [8.0, 0.105, 9.0]
    assert winding(w, ball, 25) is None


def test_twist_cannot_change_joint_locations():
    w = np.tile(np.eye(4)[:3], (20, 26, 1, 1))
    w[:, 8, 1, 3] = -0.2
    w[10, 8:10, :, :3] = spin(np.array([0.0, 1.4, 0.0]))
    fixed = untwist(w.copy())
    np.testing.assert_array_equal(w[:, :, :, 3], fixed[:, :, :, 3])
    assert abs(logs(fixed[10, 9, :, :3])[1]) < 1.1


def test_sole_velocity_does_not_jump_when_pivot_changes():
    xyz = np.zeros((3, 3, 2))
    xyz[:, 0, 1] = 0.19
    xyz[:, 1, :] = [[0, 0.03], [0, 0], [0.04, 0]]
    index, _, slide = patch_data(xyz)
    np.testing.assert_array_equal(index, [0, 1])
    np.testing.assert_allclose(slide, 0)


def test_shot_retiming_requires_local_evidence_and_recovers_subframe_hit():
    p = np.array([0.0, 0.105, 1.0])
    q = np.array([4.5, 0.105, 3.8])
    cam = np.tile([[110.0, 0, 20.0, 800.0], [0.0, -130.0, -30.0, 650.0], [0.0, 0.0, 0.0, 1.0]], (10, 1, 1))
    for lift in [0.0, 1.0]:
        truth = arc(p, q, len(cam), 25, 0.41, 0.054, lift)
        obs = dict(enumerate(pixels(cam, truth)))
        assert estimate(p, q, cam, {i: obs[i] for i in [3, 4, 5]}, 25) is None
        fitted, lag = estimate(p, q, cam, obs, 25)
        np.testing.assert_allclose(fitted, truth, atol=1.0e-5)
        assert abs(lag - 0.41) < 1.0e-5
        np.testing.assert_allclose(fitted[[0, -1]], [p, q])
        assert (np.diff(fitted[:, 0]) > 0).all()


def test_no_shift_for_a_rolling_ball_or_an_unrelated_detection():
    ball = np.tile([1.0, 0.105, 3.0], (22, 1))
    ball[6:, 0] += np.arange(1, 17) * 0.58
    cam = np.tile([[120.0, 0, 0.0, 0.0], [0.0, 0.0, 110.0, 0.0], [0.0, 0.0, 0.0, 1.0]], (len(ball), 1, 1))
    states = [{'st': 1} for _ in ball]
    states[5]['st'] = states[15]['st'] = 2

    def windows(x):
        return list(shot_windows(ball, cam, states, {'6': [[x, 330, 0.7]]}, 25))

    assert not windows(300)
    (event,) = windows(120)
    assert event[:2] == (6, 15)
    ball[:, 0] = np.arange(len(ball)) * 0.05 + 1.0
    assert not windows(120)


def test_original_velocity_does_not_ignore_lifted_sliding_sole():
    from kit_balance_eval import sole_speed

    before = np.zeros((2, 3, 1))
    after = before.copy()
    after[1, :, 0] = [0.06, 0.04, 0.0]
    ids = np.array([[0], [1]])
    assert sole_speed(before, after, ids, 25).shape == (2, 0)
    fixed = sole_speed(before, after, ids, 25, original_only=True)
    np.testing.assert_allclose(fixed, [[0], [1.5]])
