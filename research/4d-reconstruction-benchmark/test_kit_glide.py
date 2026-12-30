"""Synthetic fixtures only, without footage or fitted tracks."""

import numpy as np
import pytest
from kit_axis import limit
from kit_glide import arc, observations, support_plan
from kit_motion import UP, norm, spin
from kit_pose_solver import projection


@pytest.mark.parametrize('fps', [25, 30])
def test_loaded_sole_and_flight(fps):
    n = 21
    speed = np.array([0.18, 7.8])
    step = np.zeros((n - 1, 2, 3))
    step[:, :, 0] = speed / fps
    run = np.full(n - 1, 4.35)
    ground = np.full((n, 2), 0.006)
    lock, near, swing, firm = support_plan(ground[:-1], step, run, fps)
    assert np.min(lock[:, 0]) > 1.0e7
    assert np.max(lock[:, 1]) < 1.0e4
    guard = np.ones_like(ground)
    guard[4:8] = 0.0
    goal = arc(swing, firm, ground, guard, fps)
    assert not goal[:, 0].any()
    assert not goal[4:8].any()
    assert 0.03 < goal[14, 1] < 0.10
    for field, other in zip(
        (lock, near, swing, firm), support_plan(ground[:-1], -step[:, ::-1], run, fps), strict=True
    ):
        np.testing.assert_allclose(field, other[:, ::-1])
    assert not support_plan(ground[:-1], step, run * 0.15, fps)[2].any()


def test_masked_frame_cannot_move_a_joint():
    n = 23
    base = np.zeros((n, 12, 3))
    base[:, :, 2] = 5.0
    cam = np.tile(np.diag([300.0, 300.0, 1.0])[:, :], (n, 1, 1))
    cam = np.pad(cam, ((0, 0), (0, 0), (0, 1)))
    cam[:, 0, 3] = np.arange(n) * 15.0
    xy, _ = projection(base, cam)
    valid = np.ones((n, 12), bool)
    valid[::5] = False
    valid[:, 2] = False
    points = xy + np.array([3.0, -4.0])
    expected = observations(base, cam, points, valid, 25)
    points[~valid] = np.nan
    got = observations(base, cam, points, valid, 25)
    np.testing.assert_allclose(expected[0], got[0])
    np.testing.assert_allclose(got[0][10, 0], xy[10, 0] + [3.0, -4.0])
    np.testing.assert_array_equal(got[1][:, 2], 0.0)


def test_pinned_pose_limits_its_neighbour_without_rotating_contact_frame():
    from types import SimpleNamespace

    w = np.zeros((6, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    w[:, 2, :, :3] = spin(np.radians([0.0, 0.0, 0.0, 43.0, 47.0, 52.0])[:, None] * UP)
    w[:, 1, 1, 3] = -0.41
    fixed = np.arange(len(w)) < 3
    saved = w[fixed].copy()
    model = SimpleNamespace(bones=[2, 1], parent={1: 2})
    limit(w, model, 25, np.ones((6, 2)), pinned=fixed)
    np.testing.assert_allclose(w[fixed], saved, atol=1.0e-10)
    r = w[:, 2, :, :3]
    assert np.max(np.abs(np.diff(np.arctan2(r[:, 0, 2], r[:, 0, 0])))) < np.radians(27.2)


def test_speed_and_lift_are_tracked_separately():
    from kit_glide_eval import events

    old = np.zeros((4, 3, 1))
    old[:, 0, 0] = [0.0, 0.11, 0.22, 0.33]
    moved = old.copy()
    moved[1, 0, 0] = 0.001
    moved[3, 1, 0] = 0.045
    summary = events(old, moved, np.full(3, 4.0), 25)
    assert summary['before_slide'] == 3
    assert summary['after_slide'] == 1
    assert summary['same_vertex_over'] == 2
    assert summary['resolved_on_ground'] == 1
    assert summary['resolved_off_ground'] == 1
    assert summary['new_slide'] == 0


def test_separate_shoulder_motion_preserves_arm_lengths_and_hips():
    from kit_glide import shoulders

    w = np.zeros((29, 26, 3, 4))
    w[:, :, :, :3] = np.eye(3)
    p = w[:, :, :, 3]
    p[:, :, 2] = 5.0
    for j, s in [(10, 1), (18, -1)]:
        p[:, j + 1, 0] = 0.05 * s
        p[:, j, 0] = 0.19 * s
        p[:, j - 1, 0] = 0.32 * s
        p[:, j - 1, 1] = -0.27
        p[:, j - 2, 0] = 0.40 * s
        p[:, j - 2, 1] = -0.48
    ref = p.copy()
    cam = np.pad(np.tile(np.diag([300.0, 300.0, 1.0]), (len(w), 1, 1)), ((0, 0), (0, 0), (0, 1)))
    xy = projection(p[:, [10, 18]], cam)[0]
    xy[:, 0, 1] += 3.0
    guard = np.ones(len(w))
    guard[:3] = 0.0
    shoulders(w, cam, xy, np.ones((len(w), 2)), guard, 25)
    np.testing.assert_allclose(p[:3], ref[:3], atol=1.0e-10)
    np.testing.assert_allclose(p[:, [3, 7, 18, 23]], ref[:, [3, 7, 18, 23]], atol=1.0e-10)
    assert p[10, 10, 1] > 0.005
    for j in [8, 9, 10]:
        np.testing.assert_allclose(norm(p[:, j + 1] - p[:, j]), norm(ref[:, j + 1] - ref[:, j]), atol=1.0e-9)
