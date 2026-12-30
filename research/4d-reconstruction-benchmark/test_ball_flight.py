"""Only generated trajectories and patches. No replay data required."""

import numpy as np
import pytest
from ball_flight import RADIUS, G, detect, project, refine
from ball_observations import detours, retrack


def samples(n=26):
    t = np.linspace(0, 1, n)
    camera = np.c_[18 + t, 23.7 + 0.2 * t, 6.2 + 0.05 * t]
    # World to pinhole camera, looking in the negative Y direction.
    r = np.array([[1.0, 0, 0], [0, 0, -1], [0, -1, 0]])
    k = np.array([[820, 0, 960], [0, 820, 320], [0, 0, 1]])
    p = np.repeat(np.c_[k @ r, np.zeros(3)][None], n, axis=0)
    p[:, :, 3] = -camera @ (k @ r).T
    pos = np.c_[17 + 9 * t, 9 + 1.1 * t, np.full(n, RADIUS)]
    return camera, p, pos, np.full(n, 2), np.full(n, 4.0)


def lob(n=26):
    camera, p, true, st, dist = samples(n)
    t = np.linspace(0, 1, n)
    true[:, 2] += G * 0.5 * t * (1 - t) * ((n - 1) / 25) ** 2
    # The detector sees the projection of a flight but the old reconstruction
    # places every point on the same low plane.
    floor = camera + (true - camera) * ((RADIUS - camera[:, 2:]) / (true[:, 2:] - camera[:, 2:]))
    return true, (floor, st, p, project(p, true), dist, 25)


def test_recover_lob_with_moving_camera():
    true, args = lob()
    pred, spans, _ = refine(*args)
    assert [(s['a'], s['b']) for s in spans] == [(0, 25)]
    np.testing.assert_allclose(pred, true, atol=0.025)
    np.testing.assert_allclose(pred[[0, -1]], args[0][[0, -1]], atol=1e-10)
    assert np.max(np.diff(pred[:, 2], n=2)) < 0


def test_missing_detections_cannot_certify_a_lob():
    _, args = lob()
    args[1][2:-2] = 1
    assert detect(*args) == []
    args[1][:] = 2
    args[3][2:-2] = np.nan
    assert detect(*args) == []


def test_unmeasured_gap_and_existing_high_ball_are_untouched():
    _, p, x, s, d = samples()
    x[10:12] = np.nan
    s[10:12] = 0
    x[14:21, 2] = [0.3, 0.5, 0.67, 0.7, 0.62, 0.48, 0.3]
    pred, spans, _ = refine(x, s, p, project(p, x), d, 25)
    assert not spans
    np.testing.assert_allclose(pred, x, equal_nan=True)


def test_floor_sliding_does_not_create_height():
    _, p, x, s, d = samples(40)
    pred, spans, _ = refine(x, s, p, project(p, x), d, 25)
    assert not spans
    np.testing.assert_allclose(pred, x)
    x[7:31, 1] += np.tile([0.03, -0.03], 12)
    pred, spans, _ = refine(x, s, p, project(p, x), d, 25)
    assert not spans and pred[:, 2].max() < 0.18
    assert np.abs(np.diff(pred[:, 1], n=2)).sum() < 0.55 * np.abs(np.diff(x[:, 1], n=2)).sum()


@pytest.mark.parametrize('near', [True, False])
def test_sustained_redirection_survives_even_if_player_is_not_tracked(near):
    _, p, x, s, d = samples(31)
    x[16:, :2] = x[15, :2] + np.arange(1, 16)[:, None] * [-0.24, 0.14]
    if near:
        d[15] = 0.15
    pred, spans, protected = refine(x, s, p, project(p, x), d, 25)
    assert not spans and protected[15]
    np.testing.assert_allclose(pred[14:17], x[14:17])


def test_net_and_contact():
    _, p, x, s, d = samples()
    x[:8, 0] = -0.3
    x[12:16, 1] += np.array([0.21, -0.19, 0.24, -0.11])
    d[12:16] = 0.15
    pred, _, _ = refine(x, s, p, project(p, x), d, 25)
    np.testing.assert_allclose(pred[d < 0.4], x[d < 0.4])
    np.testing.assert_allclose(pred[:8], x[:8])


def test_suspicious_island_alone_is_not_enough_to_move_ball():
    _, p, x, s, d = samples(17)
    s[3:15] = 1
    s[7:10] = 2
    x[7:10, 1] += 2
    assert list(detours(x, s, d, 25)) == [(2, 7, 10, 15)]
    u = project(p, x)
    trial, _, _, repairs = retrack(x, s, p, u, d, 25, lambda a, b: [np.zeros((2, 2))] * (b - a + 1))
    np.testing.assert_allclose(trial, x)
    assert not repairs


def test_bad_clock_is_rejected():
    _, args = lob()
    with pytest.raises(ValueError, match='clock'):
        refine(*args[:-1], 0)


def test_followup_hop_uses_shared_touchdown_and_decreasing_apex():
    camera, p, true, st, dist = samples(41)
    true[:, 0] = 16 + 0.28 * np.arange(41)
    for a, b in [(0, 25), (25, 40)]:
        t = np.linspace(0, 1, b - a + 1)
        true[a : b + 1, 2] += G * 0.5 * t * (1 - t) * ((b - a) / 25) ** 2
    floor = camera + (true - camera) * ((RADIUS - camera[:, 2:]) / (true[:, 2:] - camera[:, 2:]))
    pred, spans, _ = refine(floor, st, p, project(p, true), dist, 25)
    assert [(s['a'], s['b']) for s in spans] == [(0, 25), (25, 40)]
    assert spans[0]['peak'] > spans[1]['peak']
    np.testing.assert_allclose(pred[25], true[25], atol=1e-6)


def test_artificial_gap_does_not_change_ground_truth():
    _, p, x, s, d = samples(32)
    s[:] = 0
    x[:] = np.nan
    y, arcs, lock = refine(x, s, p, project(p, x), d, 25)
    assert not arcs and lock.all() and np.isnan(y).all()


def test_flow_rejects_glare_and_leaves_the_input_unchanged():
    # A high-contrast patch rolls across a blank surface and disappears.
    # An unrelated low-texture patch is mistaken for the ball in frames 7-9.
    pytest.importorskip('cv2')
    n = 17
    p = np.repeat(np.array([[[100.0, 0, 0, 0], [0, 100, -25.0, 0], [0, 0, 0, 1]]]), n, axis=0)
    x = np.c_[1.0 + 0.025 * np.arange(n), np.full(n, 1.8), np.full(n, RADIUS)]
    x[7:10, 1] += 1.2
    st = np.full(n, 2)
    st[3:15] = 1
    st[7:10] = 2
    uv = project(p, x)
    images = []
    texture = np.random.default_rng(42).integers(0, 255, (25, 25), dtype=np.uint8)
    for i in range(n):
        im = np.full((360, 480), 155, np.uint8)
        cx = round(100 + 2.5 * i)
        if i <= 10:
            im[165:190, cx - 12 : cx + 13] = texture
        images.append(im)
    track, _, _, fixes = retrack(x, st, p, uv, np.full(n, 4.0), 25, lambda a, b: images[a : b + 1])
    assert len(fixes) == 1
    np.testing.assert_allclose(x[7:10, 1], 3)
    np.testing.assert_allclose(track[7:10, 1], 1.8, atol=0.03)
