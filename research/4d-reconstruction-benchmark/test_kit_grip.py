"""Synthetic contact sequences only. No match data or models are needed."""

import numpy as np
from kit_grip import image_targets, schedule, solve
from kit_motion import norm
from kit_pose_solver import ENDS, projection


def test_recover_missing_support_between_slow_steps():
    fps = 25
    high = np.full((25, 2), 0.11)
    velocity = np.full((25, 2, 3), 0.0)
    velocity[:, :, 0] = 4.6 / fps
    for i, side in [(2, 0), (9, 1), (16, 0), (23, 1)]:
        high[i - 1 : i + 2, side] = 0.009
        velocity[i - 1 : i + 2, side, 0] = 2.15 / fps
    on = schedule(high, velocity, np.full(len(high), 3.7), fps)
    assert not on[high > 0.05].any()
    assert not on.all(1).any()
    for i, side in [(2, 0), (9, 1), (16, 0), (23, 1)]:
        assert on[i - 1 : i + 2, side].any()


def test_no_extra_plant_for_slow_runner_or_airborne_foot():
    high = np.full((40, 2), 0.004)
    step = np.zeros((40, 2, 3))
    step[:, :, 0] = 0.115
    assert not schedule(high, step, np.ones(40), 25).any()
    assert not schedule(high + 0.10, step, np.full(40, 4.0), 25).any()
    assert not schedule(high, step * 4, np.full(40, 4.0), 25).any()


def example():
    body = np.array(
        [[0.2, 1.4, 0], [0.2, 1.1, 0.07], [0.28, 0.97, 0.26], [0.12, 0.91, 0], [0.15, 0.49, 0.11], [0.16, 0.09, 0]]
    )
    base = np.tile(np.stack([body, body * [-1, 1, 1]], axis=1).reshape(1, 12, 3), (20, 1, 1))
    cam = np.tile([[115, 0, 0, 110], [0, -115, 0, 210], [0, 0, 0, 1.0]], (20, 1, 1))
    cam[:, 0, 3] += np.linspace(0, 200, 20)
    return base, cam


def test_masked_frame_cannot_steer_image_fit():
    base, cam = example()
    xy, _ = projection(base, cam)
    observed = xy + [1.0, 2.0]
    ok = np.ones(observed.shape[:2], bool)
    ok[::5] = False
    observed[::5] = [221.0, 190.0]
    pred, _ = image_targets(base, cam, observed, ok, 25)
    np.testing.assert_allclose(pred, xy + [1.0, 2.0])


def test_pinned_pose_fixed_length_and_stance():
    base, cam = example()
    uv, _ = projection(base, cam)
    uv[:, 4] += np.array([6, 0])
    evidence = (uv, np.ones((len(uv), 12)))
    floor = np.zeros((20, 2))
    velocity = np.zeros((19, 2, 3))
    velocity[7:11, 0, 0] = 0.004
    contact = (floor, velocity, np.full((19, 2), 1.0e7), np.ones((19, 2)), floor, np.full_like(floor, 16000.0))
    gain = np.ones(20)
    gain[:2] = 0
    q, _ = solve(base, cam, evidence, contact, gain, 25, np.ones((20, 2)))
    np.testing.assert_allclose(base[:2], q[:2], atol=1.0e-10)
    np.testing.assert_allclose(norm(q[:, ENDS] - q[:, ENDS - 2]), norm(base[:, ENDS] - base[:, ENDS - 2]), atol=1.0e-9)
    assert np.max(abs(np.diff(q[:, 10:, 0], axis=0) + velocity[:, :, 0])) < 0.0002
    assert np.median(norm(projection(q, cam)[0][:, 4] - uv[:, 4])) < 3.0


def test_sustained_sliding_support_alternates_and_keeps_a_release():
    fps = 25
    high = np.full((38, 2), 0.012)
    step = np.zeros((38, 2, 3))
    step[:, :, 0] = 3.4 / fps
    on = schedule(high, step, np.full(38, 3.8), fps)
    assert on.sum(0).min() >= 4
    assert (on.sum(1) <= 1).all()
    assert (~on.any(1)).sum() > 4


def test_stride_recovery_is_invariant_to_direction_of_travel():
    fps = 30
    rng = np.random.default_rng(16)
    high = rng.uniform(0, 0.034, (73, 2))
    velocity = rng.uniform(0.012, 0.14, (73, 2, 3))
    velocity[:, :, 1] = 0
    run = np.full(len(high), 4.0)
    a = schedule(high, velocity, run, fps)
    b = schedule(high, velocity * [-1.0, 1.0, -1.0], run, fps)
    np.testing.assert_array_equal(a, b)
    assert a.any()


def test_same_sole_patch_measured_even_after_liftoff():
    from kit_save_eval import running

    n = 5
    pose = np.zeros((n, 26, 3, 4))
    pose[:, 23, 0, 3] = np.arange(n) * 0.15
    before = np.zeros((n, 3, 2))
    before[:, 1, 1] = 0.01
    before[:, 0, 0] = np.arange(n) * 0.04
    after = before.copy()
    after[2, 1, 0] = 0.07
    after[:, 0, 0] = np.arange(n) * 0.05
    # The other vertex sits still at floor level. Reselecting the contact
    # would conceal the faster motion of the original point.
    result = running([pose] * 3, [before, after, before], np.arange(n), 25)
    np.testing.assert_allclose(result[:, 0], 1)
    np.testing.assert_allclose(result[:, 1], 1.25)
    np.testing.assert_array_equal(result[:, 2], [0, 1, 1, 0])
    np.testing.assert_array_equal(result[:, 4], [1, 0, 0, 1])
