"""Only synthetic limbs, tracks and packed matrices."""

import base64

import numpy as np
import pytest
from ball_arcstep import contact_ids
from ball_continuous import clearances, corners, packing_margin, resolve
from ball_flight import RADIUS, norm, project
from ball_link import Shoes
from ball_pack_check import decode, distances
from ball_sweep import sweep
from kit_arc_knee import adjust, bend


def camera(n):
    return np.repeat(
        np.array([[[700.0, 0.0, 320.0, 3200.0], [0.0, 700.0, 240.0, 2400.0], [0.0, 0.0, 1.0, 10.0]]]), n, axis=0
    )


def boot(t, points):
    n = len(t)
    return Shoes(
        np.array(t), np.arange(n), np.zeros(n, int), np.full(n, 4), np.array(points)[:, None, :], np.zeros((n, 3)), {}
    )


def test_corner_gradient_matches_finite_differences():
    p = np.array([[0.0, 0.0, 2.0], [0.6, 0.1, 2.0], [0.65, 0.3, 1.0], [0.2, 0.7, 1.0]])
    limit = np.full(2, 0.3)
    val, g = corners(p, limit)
    assert val > 0
    for i, axis in enumerate(np.eye(p.size).reshape(-1, *p.shape)):
        d = 1.0e-6 * axis
        numeric = (corners(p + d, limit)[0] - corners(p - d, limit)[0]) / (2.0e-6)
        np.testing.assert_allclose(g.ravel()[i], numeric, atol=1.0e-7)


def test_interior_collision_normal_accounts_for_both_endpoint_velocities():
    p = np.array([[[-1.0, 0.04, 0.0]], [[3.0, 0.04, 0.0]]])
    sampled, _, minimum, l, r = clearances(p, np.array([0]), np.array([1]))
    assert (sampled > 0).all() and minimum[0] < 0
    np.testing.assert_allclose(l, [[0, 0.75, 0]], atol=1.0e-6)
    np.testing.assert_allclose(r, [[0, 0.25, 0]], atol=1.0e-6)


def test_resolve_interior_hit_with_clear_endpoints():
    n = 16
    x = np.tile([0.0, 0.0, RADIUS], (n, 1))
    cam = camera(n)
    shoe = boot([6, 7], [[-0.25, 0.09, RADIUS], [0.25, 0.09, RADIUS]])
    old = x.copy()
    y = resolve(x, np.full(n, 2), cam, project(cam, x), shoe, np.zeros(2, bool), np.zeros(n, bool), 25)
    np.testing.assert_array_equal(x, old)
    assert sweep(shoe, x)[2][0] < -0.01 and sweep(shoe, y)[2][0] > 0
    np.testing.assert_allclose(y[[0, -1]], old[[0, -1]])
    assert np.min(y[:, 2]) >= RADIUS


def test_rounding_margin_preserves_visibility():
    x = np.tile([0.0, 0.0, RADIUS], (5, 1))
    x[0] = np.nan
    shoe = boot([2, 3], [[0.18, RADIUS, RADIUS], [-0.18, RADIUS, RADIUS]])
    z = packing_margin(x, shoe)
    assert sweep(shoe, z)[2][0] >= 0.000149
    assert np.isnan(z[0]).all()
    np.testing.assert_array_equal(packing_margin(z, shoe), z)


def test_event_lookup_uses_track_side_and_time():
    shoe = boot([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    e = dict(track=4, frame=2, side=0)
    assert contact_ids(shoe, [e]) == [1]
    with pytest.raises(ValueError):
        contact_ids(shoe, [dict(e, track=1)])


def test_stance_orbit_and_free_flex_preserve_both_lengths():
    a = np.tile([0.0, 1.0, 0.0], (3, 1))
    b = np.tile([0.1, 0.55, 0.01], (3, 1))
    c = np.tile([0.0, 0.1, 0.0], (3, 1))
    b[2] = [0.0, 0.55, 0.0]
    mid, end = bend(a, b, c, np.array([[0.02, 0.0], [0.02, -0.018], [0.02, 0.0]]))
    assert norm(mid[0] - b[0]) > 0.01 and norm(end[1] - c[1]) > 0.001
    np.testing.assert_array_equal(end[[0, 2]], c[[0, 2]])
    np.testing.assert_allclose(norm(a - mid), norm(a - b))
    np.testing.assert_allclose(norm(mid - end), norm(b - c))


def test_knee_filter_damps_jitter_without_moving_boot():
    n = 24
    w = np.tile(np.eye(4)[:3], (n, 4, 1, 1))
    p = w[:, :, :, 3]
    p[:, 3] = [0.0, 1.0, 0.0]
    p[:, 2] = [0.13, 0.55, 0.0]
    p[:, 2, 2] = 0.013 * (-1.0) ** np.arange(n)
    p[:, 1] = [0.0, 0.1, 0.0]
    p[:, 0] = [0.0, 0.0, 0.15]
    before = p.copy()
    adjust(w, 1, np.zeros(n), camera(n), 25)
    np.testing.assert_allclose(p[:, :2], before[:, :2])
    np.testing.assert_allclose(norm(p[:, 2] - p[:, 3]), norm(before[:, 2] - before[:, 3]))
    assert np.linalg.norm(np.diff(p[:, 2], 2, axis=0)) < 0.5 * np.linalg.norm(np.diff(before[:, 2], 2, axis=0))


def test_packed_decode_preserves_slot_order_and_axis_mapping():
    raw = np.zeros((2, 24, 3, 4), dtype='<i2')
    raw[0, 2, 1, 0] = -4096
    bits = raw.reshape(2, -1).view('u1').T.copy()
    a, b = [0] * 54, [0] * 54
    a[0], b[0] = 1, 2
    b[24:30] = [1000, 2000, 3000] * 2
    scene = dict(motion=base64.b64encode(bits.tobytes()), frames=[dict(people=[b, a], b=[1, 2, 3])])
    skin, x = decode(scene, np.array([[0, 1, 9, 0], [0, 2, 8, 0]]))
    np.testing.assert_array_equal(x, [[1.0, 3.0, 2.0]])
    assert skin[1, 2, 1, 0] == -0.5
    np.testing.assert_array_equal(skin[1, 0, :, 3], [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(skin[0, 0, :, 3], 0.0)


def test_packed_sweep_does_not_join_tracks_or_missing_frames():
    meta = np.array([[0, 1, 8], [1, 1, 9], [2, 1, 9], [4, 1, 9]])
    skin = np.tile(np.eye(4)[:3], (4, 1, 1, 1))
    ball = np.full((5, 3), 0.0)
    ball[1:3, 0] = [-2.0, 2.0]
    vertex = (np.array([0]), np.array([[0.0], [0.0], [0.0], [1.0]]))
    g, h = distances(meta, skin, ball, vertex)
    assert g[1] > 1.0 and g[2] > 1.0
    assert h[1] == -RADIUS and np.isnan(h[[0, 2, 3]]).all()
    ball[2] = np.nan
    assert np.isnan(distances(meta, skin, ball, vertex)[1]).all()
