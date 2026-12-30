"""Synthetic tests for masked evaluation, contact selection and relative motion."""

import numpy as np
import pytest
from ball_bridge import bridge, recover
from ball_duet import run
from ball_flight import RADIUS, G, project
from ball_joint import Terms
from ball_link import Shoes, disambiguate, infer
from ball_modes import ballistic, court, forecast, rolling
from ball_modes_eval import samples
from ball_sweep import chord, sweep
from scipy.sparse.linalg import spsolve


def scene(n=36):
    camera = np.array([[700, 0, 320, 3200], [0, 700, 240, 2400], [0, 0, 1, 10]], float)
    cam = np.repeat(camera[None], n, axis=0)
    t = np.arange(n) / 25
    x = np.c_[2 * t, t * 0.4, np.full(n, RADIUS)]
    return cam, x, project(cam, x)


def test_court_respects_ball_radius_and_invalid_rays():
    cam, x, uv = scene()
    uv[1] = np.nan
    cam[0] = 0
    xy = court(cam, uv)
    assert np.isnan(xy[:2]).all()
    np.testing.assert_allclose(xy[2:], x[2:, :2], atol=1.0e-10)


def test_roll_stops_instead_of_reversing():
    path = rolling(np.zeros(2), np.array([2.0, 0.0]), np.arange(6), friction=1.0)
    np.testing.assert_allclose(path[:, 0], [0, 1.5, 2, 2, 2, 2])
    np.testing.assert_allclose(path[:, 2], RADIUS)


def test_rebound_crosses_floor_between_two_samples():
    t0 = np.sqrt(2 / G)
    t = np.array([0.0, t0 - 0.01, t0, t0 + 0.01, 3])
    path = ballistic(np.array([0.0, 0.0, 1 + RADIUS, 2.0, 0.0, 0.0]), t)
    np.testing.assert_allclose(path[:, 0], 2 * t)
    assert path[1, 2] > path[3, 2] > RADIUS
    np.testing.assert_allclose(path[[0, 2, 4], 2], [1 + RADIUS, RADIUS, RADIUS])


def test_forecast_does_not_read_future_measurements():
    cam, _, uv = scene()

    def series():
        return [r for r in samples(cam, uv, 25) if r['frame'] == 11]

    original = series()
    uv[12:] += 300
    changed = series()
    assert len(original) == 4
    for a, b in zip(original, changed, strict=True):
        assert a['forecast'] != b['forecast']
        assert all(a[k] == b[k] for k in ('mode', 'px_0', 'px_1', 'px_2', 'px_3'))


def test_forecast_needs_evidence_and_retains_alternatives():
    cam, _, uv = scene()
    assert not forecast(cam[:1], uv[:1], 25, 5)
    with pytest.raises(ValueError):
        forecast(cam, uv, 25, 0)
    paths = forecast(cam, uv, 25, 10)
    assert {'roll', 'carry', 'deflect'} <= {p.kind for p in paths}
    assert all(p.x.shape == (10, 3) and np.isfinite(p.x).all() for p in paths)


def test_short_gap_and_incomplete_endpoints():
    cam, x, uv = scene()
    hidden, kind, strength = bridge(cam[:8], uv[:8], cam[13:], uv[13:], 25, 5)
    assert kind == 'line' and strength == 0
    np.testing.assert_allclose(hidden, x[8:13])
    uv[13] = np.nan
    assert bridge(cam[:8], uv[:8], cam[13:], uv[13:], 25, 5) is None


def test_gap_prior_preserves_flags_and_excludes_both_hidden_pixels_and_free_flight():
    cam, x, uv = scene()
    st = np.full(len(x), 2)
    st[10:20] = 1
    st[:2] = 0
    old = st.copy()

    def recover_as(mode):
        return recover(x, st, cam, uv, np.full(len(x), mode), np.full(len(x), 1.0), 25)

    y, q, records = recover_as('roll')
    assert records[0]['used'] and q[10:20].min() > 0
    uv[10:20] = 1.0e3
    np.testing.assert_array_equal(y, recover_as('roll')[0])
    assert not recover_as('flight')[1].any()
    assert not q[st != 1].any()
    np.testing.assert_array_equal(st, old)


def test_chord_finds_a_missed_midframe_crossing_and_handles_stationary_boot():
    a = np.array([[[-1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
    b = a.copy()
    b[0, 0, 0] = 1
    gap, u, axis = chord(a, b)
    np.testing.assert_allclose(gap, [-RADIUS, 1.0 - RADIUS])
    np.testing.assert_allclose(u, [0.5, 0])
    assert np.isfinite(axis).all()


def test_sweep_pairs_only_consecutive_frames_of_same_boot():
    boots = Shoes(
        np.array([2, 3, 3, 3, 5]),
        np.arange(5),
        np.array([0, 1, 0, 0, 0]),
        np.array([6, 6, 9, 6, 6]),
        np.zeros((5, 1, 3)),
        np.zeros((5, 3)),
        {},
    )
    i, j, *_ = sweep(boots, np.ones((6, 3)))
    assert i.tolist() == [0] and j.tolist() == [3]


def test_overlap_rejects_nearest_stationary_bystander():
    cam, x, _ = scene(11)
    x[:, :2] = 0.0
    x[5:, 0] = np.arange(6) * 0.24
    boots = Shoes(
        np.array([5, 5]),
        np.arange(2),
        np.zeros(2, int),
        np.array([7, 9]),
        x[5] + np.array([[[-0.104, 0, 0]], [[-0.13, 0, 0]]]),
        np.array([[0, 0, 0], [4, 0, 0]]),
        {},
    )
    flags = np.full(len(x), 2)
    flags[0] = 0
    mode, events, _ = infer(x, flags, boots, 25)
    assert mode[0] == 'missing' and events == {5: 0}
    chosen, amb = disambiguate(x, cam, boots, events, mode, 25)
    assert not chosen and mode[5] == 'unclear'
    assert amb == [dict(frame=5, near=7, alternatives=[9])]
    boots.velocity[0, 0] = 5
    assert disambiguate(x, cam, boots, events, mode, 25) == ({5: 0}, [])


def test_sparse_terms_share_displacement_according_to_confidence():
    t = Terms(2)
    t.point(np.arange(2), 0, np.array([1.0, 3.0]))
    t.add(np.array([[0, 1]]), [1, -1], 1.0, 6.0)
    t.point(np.array([1]), 99.0, 0.0)
    v = spsolve(*t.system())
    np.testing.assert_allclose(v, [2 / 3, -2 / 9])


def test_run_refuses_existing_output_and_repeated_keys(tmp_path):
    p = tmp_path / 'shadow57'
    p.mkdir()
    (p / 'index.json').write_text('{"k": []}')
    with pytest.raises(ValueError):
        run(tmp_path, None, None, None, p, ['k', 'k'], 1)
    with pytest.raises(FileExistsError):
        run(tmp_path, None, None, None, p, ['k'], 1)
