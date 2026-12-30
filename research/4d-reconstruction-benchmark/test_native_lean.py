"""Synthetic fixtures only. Coordinates approximate the Man Base A pose."""

import numpy as np
import pytest
from native_lean import surface, taper


def test_taper_keeps_height_hands_head_and_support():
    pts = np.array(
        [
            [0.15, 0.01, 0.16],
            [0.125, 0.155, 0.05],
            [0.505, 0.88, 0.042],
            [0.45, 0.98, 0.05],
            [0.08, 1.59, 0.065],
            [0, 1.8, -0.012],
        ]
    )
    np.testing.assert_array_equal(taper(pts), pts)
    p = np.array([[0.164, 1.075, 0.12], [0.195, 0.87, -0.123], [0.27, 1.40, 0.01]])
    q = taper(p)
    np.testing.assert_array_equal(p[:, 1], q[:, 1])
    waist, hip, shoulder = q[:, 0] / p[:, 0]
    assert 0.8 < waist < hip < shoulder < 1
    assert np.all(q[:2, 2] * np.sign(p[:2, 2]) < abs(p[:2, 2]))
    np.testing.assert_allclose(taper(-p * [1, -1, -1]), -q * [1, -1, -1])


def test_limb_tapers_around_its_axis_instead_of_sliding_inward():
    p = np.array([[0.079, 0.36, -0.065], [0.221, 0.36, -0.065], [0.347, 1.116, -0.035], [0.385, 1.116, -0.035]])
    q = taper(p)
    for i in [0, 2]:
        assert q[i, 0] > p[i, 0] and q[i + 1, 0] < p[i + 1, 0]
        np.testing.assert_allclose(q[i : i + 2].mean(0), p[i : i + 2].mean(0), atol=1.0e-6)


def test_normal_transport_preserves_orthogonality_and_split_seams():
    p = np.array([[0.12, 1.06, 0.1], [0.12, 1.06, 0.1], [0.245, 1.259, -0.06], [0.162, 0.662, 0.071]])
    n = np.eye(3)[[0, 1, 2, 1]]
    q, after, det = surface(p, n, 1.0)
    assert np.all(det > 0.4)
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1)
    np.testing.assert_array_equal(q[0], q[1])
    assert not np.allclose(after[0], after[1])
    tangent = np.roll(n, 1, axis=1)
    v = (taper(p + 1.0e-6 * tangent) - taper(p - 1.0e-6 * tangent)) / 2.0e-6
    np.testing.assert_allclose((v * after).sum(1), 0, atol=1.0e-6)


def test_morph_endpoints_and_intermediate_positions():
    p = np.random.default_rng(42).uniform([-0.4, 0, -0.17], [0.4, 1.8, 0.17], size=(200, 3))
    np.testing.assert_array_equal(taper(p, 0), p)
    np.testing.assert_allclose(taper(p, 0.65), 0.35 * p + 0.65 * taper(p))
    with pytest.raises(ValueError):
        taper(p, 1.05)
