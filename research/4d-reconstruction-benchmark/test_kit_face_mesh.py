"""Synthetic tests for the local face refinement, without real avatar files."""

from collections import Counter

import numpy as np
from kit_face_mesh import blend_rows, face_depth, refine


def patch():
    v = np.zeros((4, 29), dtype='<f4')
    v[:, :3] = [
        [0.020, 1.656, 0.066],
        [0.052, 1.656, 0.066],
        [0.052, 1.682, 0.066],
        [0.020, 1.682, 0.066],
    ]
    v[:, 5] = 1
    v[:, 9] = 3
    v[:, 13] = 1
    v[:, 17:] = np.arange(48).reshape(4, 12)
    return v, np.array([[0, 1, 2], [2, 3, 0]], dtype='<u2')


def test_shared_edges_and_projected_area():
    vertices, faces = patch()
    v, f = refine(vertices, faces)
    assert len(v) > len(vertices) and len(f) > len(faces)
    assert f.max() == len(v) - 1
    xy = v[f, :2].astype(float)
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    areas = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    assert np.all(areas > 0)
    np.testing.assert_allclose(areas.sum(), 0.032 * 0.026, rtol=1e-5)
    counts = Counter(tuple(sorted((i, j))) for face in f for i, j in zip(face, np.roll(face, 1), strict=True))
    for (i, j), count in counts.items():
        assert count in (1, 2)
        if count == 1:
            assert any(v[i, d] == v[j, d] and v[i, d] in (vertices[:, d].min(), vertices[:, d].max()) for d in (0, 1))


def test_unchanged_rig_and_valid_new_normals():
    vertices, faces = patch()
    original = vertices.copy()
    v, f = refine(vertices, faces)
    assert np.array_equal(vertices, original)
    assert np.array_equal(v[:4, 9:], original[:, 9:])
    assert v.dtype == np.dtype('<f4') and f.dtype == np.dtype('<u2')
    np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1, atol=1e-6)
    assert (v[:, 5] > 0).all()
    np.testing.assert_allclose(v[:, 13:17].sum(axis=1), 1)


def test_weights_combined_by_joint_before_truncation():
    v, _ = patch()
    v[0, 9:13] = [4, 3, 7, 9]
    v[1, 9:13] = [3, 7, 4, 5]
    v[0, 13:17] = [0.5, 0.3, 0.15, 0.05]
    v[1, 13:17] = [0.5, 0.2, 0.2, 0.1]
    row = blend_rows(v[:1], v[1:2])[0]
    np.testing.assert_array_equal(row[9:13], [3, 4, 7, 5])
    np.testing.assert_allclose(row[13:17], np.array([0.8, 0.7, 0.35, 0.1]) / 1.95, rtol=1e-6)
    np.testing.assert_array_equal(row[17:], (v[0, 17:] + v[1, 17:]) / 2)


def test_back_of_head_and_body_untouched():
    v, f = patch()
    for y, z in [(1.665, -0.07), (0.65, 0.07)]:
        v[:, 1:3] = [y, z]
        out, indices = refine(v, f)
        assert np.array_equal(v, out) and np.array_equal(f, indices)


def test_eye_socket_lids_and_nose_relief():
    x, y = np.meshgrid(np.linspace(0, 51, 61), np.linspace(1600, 1695, 90))
    depth = face_depth(x, y)
    assert np.isfinite(depth).all()
    np.testing.assert_allclose(depth, face_depth(-x, y))
    assert face_depth(0.0, 1642.0) > face_depth(13.0, 1637.0) > face_depth(18.0, 1637.0)
    assert face_depth(8.6, 1633.7) < min(face_depth(4.0, 1633.7), face_depth(13.0, 1633.7))
    assert face_depth(31.5, 1669.0) < face_depth(31.5, 1687.0)
    assert face_depth(31.5, 1675.0) > face_depth(31.5, 1678.0)
