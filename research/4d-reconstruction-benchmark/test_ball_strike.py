"""Synthetic tests for the contact pass. No match files needed."""

import kit_arc_knee as knee
import numpy as np
import pytest
from ball_flight import RADIUS, project
from ball_strike import guidance, guided
from ball_sweep import sweep
from test_ball_arcstep import boot, camera


def track():
    ref = np.tile([0.0, 0.0, RADIUS], (14, 1))
    x = ref.copy()
    x[5:7, 2] = 0.235
    cam = camera(len(ref))
    st = np.full(len(ref), 2)
    st[5:7] = 1
    uv = project(cam, ref)
    uv[5:7] = np.nan
    return x, st, ref, cam, uv


def test_height_hint_only_inside_short_occlusion():
    x, st, ref, cam, uv = track()
    shoe = boot([5, 6], [[0.13, 0, RADIUS]] * 2)
    hint = guidance(x, st, ref, cam, uv, shoe, [], 25)
    np.testing.assert_array_equal(np.flatnonzero(hint.strength), [5, 6])
    np.testing.assert_allclose(hint.height, ref[:, 2])
    out = guided(x, st, cam, uv, shoe, hint, hint.contacts, 25)
    assert np.min(out[:, 2]) >= RADIUS
    assert (out[5:7, 2] < x[5:7, 2] - 0.04).all()
    assert sweep(shoe, out)[2].min() > 0


@pytest.mark.parametrize('case', ['flight', 'long', 'edge', 'far', 'missing', 'disagree', 'measured', 'no_peak'])
def test_height_hint_rejects_unsupported_dips(case):
    x, st, ref, cam, uv = track()
    shoe = boot([5, 6], [[0.13 if case != 'far' else 0.5, 0, RADIUS]] * 2)
    if case == 'flight':
        ref[5:7, 2] = 0.21
    if case == 'long':
        st[4:10] = 1
    if case == 'edge':
        st[:5] = 1
    if case == 'missing':
        uv[4] = np.nan
    if case == 'disagree':
        uv[7] += 30
    if case == 'measured':
        st[:] = 2
    if case == 'no_peak':
        x[5:7, 2] = 0.121
    hint = guidance(x, st, ref, cam, uv, shoe, [], 25)
    assert not hint.strength.any()
    np.testing.assert_array_equal(guided(x, st, cam, uv, shoe, hint, hint.contacts, 25), x)


def test_close_gap_with_positive_swept_clearance():
    _, _, x, cam, _ = track()
    uv = project(cam, x)
    st = np.full(len(x), 2)
    shoe = boot([5, 6, 7], [[0.12, 0, RADIUS]] * 3)
    hint = guidance(x, st, x, cam, uv, shoe, [1], 25)
    y = guided(x, st, cam, uv, shoe, hint, hint.contacts, 25)
    assert 0 < shoe.closest(y)[0][1] < 0.005
    assert sweep(shoe, y)[2].min() > 0
    np.testing.assert_array_equal(y[[0, -1]], x[[0, -1]])


def test_knee_cost_skips_discontinuities():
    p = np.zeros((8, 24, 3, 4))
    p[4:, [2, 6], 0, 3] = 2.0
    assert knee.motion_cost(p, [np.arange(8)], 25).max() > 0
    assert knee.motion_cost(p, [np.arange(4), np.arange(4, 8)], 25).max() == 0


def test_balancing_discards_spiky_filter(monkeypatch):
    m = np.zeros((24, 3), int)
    m[:, 0] = np.arange(len(m))
    w = np.zeros((len(m), 24, 3, 4))
    w[::2, [2, 6], 0, 3] = 0.004
    bad = w.copy()
    bad[12, [2, 6], 0, 3] = 0.25
    good = w * 0.80
    bank = iter([bad, good])
    monkeypatch.setattr(knee, 'ease', lambda *args, **kwargs: next(bank))
    result = knee.balanced(m, w, None, None, 25, None, None)
    np.testing.assert_array_equal(result, good)


def test_triangle_midface_contact_when_every_vertex_is_clear():
    from ball_surface import closest, swept
    from ball_sweep import chord

    # The boot facet passes the ball with its normal along the z axis.
    face = np.array([[[-0.025, -0.02, RADIUS - 0.0002], [0.025, -0.02, RADIUS - 0.0002], [0, 0.02, RADIUS - 0.0002]]])
    a, b = face - [0.15, 0.0, 0.0], face + [0.27, 0.0, 0.0]
    assert chord(a, b)[0].min() > 0.0
    assert np.linalg.norm(closest(a)) > RADIUS and np.linalg.norm(closest(b)) > RADIUS
    gap, t, n = swept(a, b)
    assert gap[0] == pytest.approx(-0.0002, abs=2.0e-6)
    assert 0.30 < t[0] < 0.42
    np.testing.assert_allclose(n, [[0.0, 0.0, 1.0]], atol=1.0e-6)
    np.testing.assert_allclose(closest(face[:, ::-1]), closest(face))


def test_triangle_bound_includes_edge_and_zero_length_cases():
    from ball_surface import closest, swept

    p = np.array([[[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], [[0.0, 0.0, 2.0]] * 3])
    np.testing.assert_allclose(closest(p), [[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    np.testing.assert_allclose(swept(p, p)[0], [1.0 - RADIUS, 2.0 - RADIUS])


def test_protect_converts_vertical_axis_and_moves_both_endpoints(monkeypatch):
    from types import SimpleNamespace

    import ball_surface as surface

    q = np.zeros((2, 1, 3, 4))
    model = SimpleNamespace(inv=np.eye(4)[None], bones=[0])
    x = np.array([[1.0, 2.0, 0.18], [1.0, 2.0, 0.19]])

    def hits(m, s, y, mesh, margin):
        assert np.all(y[:, 2] == 2.0)
        if y[0, 1] < 0.1801:
            yield 0, 1, 0, 1, -0.00015, 0.4, np.array([0.0, 1.0, 0.0])

    monkeypatch.setattr(surface, 'encoded_skin', lambda *args: q)
    monkeypatch.setattr(surface, 'inspect', hits)
    y = surface.protect(None, q, model, x, None)
    np.testing.assert_allclose(y, x + [0.0, 0.0, 0.00031])


def test_tighten_uses_face_interior_and_keeps_unselected_frames(monkeypatch):
    import ball_surface as surface

    meta = np.array([[0, 1, 7], [1, 1, 7]])
    x = np.array([[0.106, 1.0, 0.2], [0.106, 1.0, 0.2]])
    y = x.copy()
    y[:, 0] += 0.0002
    pts = np.array([[[0.0, 0.0, 0.0], [0.18, 0.18, 0.22], [0.98, 1.02, 1.0]]])
    monkeypatch.setattr(surface, 'encoded_skin', lambda q, model: q)
    monkeypatch.setattr(surface, 'shoe', lambda s, b: pts)
    monkeypatch.setattr(surface, 'surface_basis', lambda *a, **kw: [None, None])
    monkeypatch.setattr(surface, 'faces_for', lambda mesh: [np.array([[0, 1, 2]])] * 2)
    result = surface.tighten(meta, x, x, None, x, y, None, [dict(frame=1, track=7, side=0)])
    np.testing.assert_array_equal(result[0], y[0])
    assert RADIUS < result[1, 0] < x[1, 0]
    np.testing.assert_array_equal(result[1, 1:], y[1, 1:])
