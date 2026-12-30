"""Only synthetic contact, pivot and support fixtures."""

from types import SimpleNamespace

import kit_relay
import numpy as np
import pytest
from kit_motion import UP, norm, spin
from kit_relay import Support, offsets, unwind
from kit_surge import heading, sweeps


@pytest.mark.parametrize('fps', [25, 30])
def test_swing_clearance_and_stance(fps):
    height = np.full((17, 2), 0.014)
    height[:, 1] = 0.055
    step = np.zeros((17, 2, 3))
    step[:, :, 0] = 3.75 / fps
    step[3:5, 0, 0] = 0.12 / fps
    run = np.full(len(step), 4.0)
    weight, near, goal = Support.stance(height, step, run, fps, firm=True)
    assert (weight[3:5, 0] > 1.0e8).all()
    assert not near[:, 1].any() and not weight[:, 1].any()
    assert (goal <= norm(step) * fps).all()
    assert weight[7:, 0].max() > 1.0e6
    other = Support.stance(height[:, ::-1], -step[:, ::-1], run, fps, firm=True)
    for result, swapped in zip([weight, near, goal], other, strict=True):
        np.testing.assert_allclose(result, swapped[:, ::-1])


def test_ball_correction_preserves_height_and_does_not_move_ball(monkeypatch):
    x = np.zeros((1, 26, 3, 4))
    x[:, 1, 0, 3] = 0.1
    y = x.copy()
    y[:, 1, 0, 3] = 0.165
    ball = np.zeros((1, 3))

    def point(pose, model, mesh, j, center):
        return norm(pose[j, :, 3] - center) - 0.105

    monkeypatch.setattr(kit_relay, 'boot_clearance', point)
    delta = offsets(y, x, np.array([[0.15, 1.0]]), ball, None, None)
    assert abs(delta[0, 0, 0] + 0.058) < 0.00025
    assert not delta[:, :, 1:].any()
    assert not delta[:, 1].any()
    assert not ball.any()


@pytest.mark.parametrize('sign', [-1, 1])
def test_pivot_anchors_and_femur_length(sign):
    angle = sign * np.r_[np.zeros(6), np.linspace(0, 2 * np.pi, 25), np.full(6, 2 * np.pi)]
    n = len(angle)
    model = SimpleNamespace(bones=list(range(24)), inv=np.repeat(np.eye(4)[None], 24, axis=0))
    rot = spin(angle[:, None] * UP)
    w = np.zeros((n, 26, 3, 4))
    w[:, :24, :, :3] = rot[:, None]
    p = w[:, :, :, 3]
    for j in (23, 22, 14):
        p[:, j, 1] = {23: 0.95, 22: 1.04, 14: 1.7}[j]
    for s, foot, chest in [(1, 1, 10), (-1, 5, 18)]:
        p[:, chest] = rot @ np.array([0.22 * s, 1.5, 0])
        p[:, foot + 2] = rot @ np.array([0.105 * s, 0.93, 0])
        p[:, foot + 1] = rot @ np.array([0.105 * s, 0.5, 0.18])
        p[:, foot] = rot @ np.array([0.105 * s, 0.10, 0])
        p[:, foot - 1] = rot @ np.array([0.105 * s, 0.03, 0.13])
    spans = sweeps(heading(p), 25)
    assert len(spans) == 1
    y = unwind(w, spans, model, 25, np.full((n, 3), 100.0))
    assert np.isfinite(y).all()
    q = y[:, :, :, 3]
    assert not sweeps(heading(q), 25)
    np.testing.assert_array_equal(w[[0, -1]], y[[0, -1]])
    for a, b in [(3, 2), (2, 1), (1, 0), (7, 6), (6, 5), (5, 4)]:
        np.testing.assert_allclose(norm(q[:, a] - q[:, b]), norm(p[:, a] - p[:, b]), atol=1.0e-7)


@pytest.mark.parametrize('fps', [25, 30])
def test_residual_slip_reduces_and_does_not_move_protected_frames(fps):
    from kit_relay import settle

    step = np.zeros((21, 3))
    step[10, 0] = 1.4 / fps
    guard = np.ones(22)
    guard[:6] = 0
    run = np.full(21, 3.8)
    height = np.full(21, 0.008)
    height[:8] = height[13:] = 0.08
    d = settle(step, height, run, guard, fps)
    np.testing.assert_array_equal(d[:6], 0)
    assert norm(d).max() <= 0.057001
    assert (norm(step + np.diff(d, axis=0)) * fps)[10] < 0.7
    assert not settle(step, height + 0.06, run, guard, fps).any()
    assert not settle(step, height, run * 0.1, guard, fps).any()


def test_knee_swivel_preserves_support_and_reduces_acceleration():
    from kit_relay import swivel

    n = 21
    w = np.zeros((n, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    p = w[:, :, :, 3]
    for j in [1, 5]:
        p[:, j + 2, 1] = 1.0
        p[:, j + 1, 1] = 0.55
        p[:, j + 1, 2] = 0.12
        p[7:14:2, j + 1, 0] = 0.025
        p[:, j, 1] = 0.1
    old = p.copy()
    guard = np.ones(n)
    guard[:4] = 0
    swivel(w, guard, 25)
    np.testing.assert_array_equal(p[:4], old[:4])
    for j in (1, 5):
        np.testing.assert_array_equal(p[:, [j, j + 2]], old[:, [j, j + 2]])
        for t in (j, j + 2):
            np.testing.assert_allclose(norm(p[:, j + 1] - p[:, t]), norm(old[:, j + 1] - old[:, t]), atol=1.0e-9)
        assert np.linalg.norm(np.diff(p[:, j + 1], 2, axis=0)) < np.linalg.norm(np.diff(old[:, j + 1], 2, axis=0))


@pytest.mark.parametrize('speed,active', [(4.6, True), (1.2, False)])
def test_collapsed_running_start_preserves_feet_and_bone_lengths(speed, active):
    from kit_relay import running_knees

    w = np.zeros((32, 26, 3, 4))
    p = w[:, :, :, 3]
    w[:, :, :, :3] = np.eye(3)
    p[:, :, 2] = np.arange(len(w))[:, None] * speed / 25
    p[:, 23, 1] = 0.58
    for j in (1, 5):
        p[:, j + 2, 1] = 0.58
        p[:, j + 1, 1] = 0.16
        p[:, j + 1, 2] -= 0.18
        p[:, j, 1] = 0.13
        p[:, j, 2] += 0.26
    ref = w.copy()
    running_knees(w, 25, np.ones(len(w)))
    for j in (1, 5):
        np.testing.assert_array_equal(w[:, j - 1 : j + 1], ref[:, j - 1 : j + 1])
        for h in (j, j + 2):
            np.testing.assert_allclose(
                norm(p[:, h] - p[:, j + 1]), norm(ref[:, h, :, 3] - ref[:, j + 1, :, 3]), atol=1.0e-9
            )
    if active:
        assert p[:, 2, 1].min() > 0.3
    else:
        np.testing.assert_array_equal(w, ref)
