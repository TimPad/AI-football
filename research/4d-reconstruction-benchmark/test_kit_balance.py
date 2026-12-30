"""Synthetic fixtures only. No local matches or rig files."""

import numpy as np
from kit_balance import repair_low_knees, shoe, surface_basis
from kit_motion import norm
from kit_plant import candidates
from kit_pose_solver import ENDS, D, band_solve, jacobian, projection, retract


def test_block_solver_matches_dense_normal_equations():
    rng = np.random.default_rng(42)
    n, d = 7, 4
    factors = np.zeros((n * d, n * d))
    for i in range(n):
        rows = slice(i * d, (i + 1) * d)
        count = min(n - i, 3) * d
        factors[rows, i * d : i * d + count] = rng.normal(size=(d, count))
    dense = factors.T @ factors + np.eye(n * d)
    b = rng.normal(size=(n, d))
    blocks = dense.reshape(n, d, n, d)
    diag, one, two = (blocks[np.arange(lag, n), :, np.arange(n - lag), :] for lag in (0, 1, 2))
    got = band_solve(diag, one, two, b)
    np.testing.assert_allclose(dense @ got.ravel(), b.ravel(), atol=1.0e-10)


def test_tangent_update_preserves_bone_lengths_and_reprojection_derivative():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(3, 12, 3))
    step = rng.normal(size=(3, D))
    after, _ = retract(q, step * 0.1)

    def lengths(x):
        return norm(x[:, ENDS] - x[:, ENDS - 2])

    np.testing.assert_allclose(lengths(q), lengths(after), atol=1.0e-10)
    cam = np.tile([[850.0, 0.0, 300.0, 3000.0], [0.0, 850.0, 220.0, 2200.0], [0.0, 0.0, 1.0, 10.0]], (3, 1, 1))
    xy, J = projection(q, cam)
    dxy = (J @ jacobian(q) @ step[:, None, :, None])[..., 0]
    eps = 1.0e-6
    pos = projection(retract(q, step * eps)[0], cam)[0]
    neg = projection(retract(q, -step * eps)[0], cam)[0]
    np.testing.assert_allclose((pos - neg) / (2 * eps), dxy, atol=1.0e-6)
    np.testing.assert_allclose((pos + neg) / 2, xy, atol=1.0e-6)


def test_sole_uses_joint_weights_of_visible_vertices(tmp_path):
    mesh = np.zeros((2, 29), dtype='<f4')
    mesh[:, 0] = [0.12, -0.12]
    mesh[:, 9:11] = [0, 1]
    mesh[:, 13:15] = [0.25, 0.75]
    path = tmp_path / 'shoe.bin'
    mesh.tofile(path)
    skin = np.tile(np.eye(4)[:3], (2, 24, 1, 1))
    skin[1, 1, 0, 3] = 0.1
    for side, basis in enumerate(surface_basis(path)):
        pos = shoe(skin, basis)
        np.testing.assert_allclose(pos[:, 0, 0], mesh[side, 0] + np.array([0.0, 0.075]))


def test_isolated_knee_flip_respects_ankle_and_contact():
    w = np.tile(np.eye(4)[:3], (5, 26, 1, 1))
    w[:, 3, :, 3] = [0, 0.55, 0]
    w[:, 2, :, 3] = [0.15, 0.35, 0]
    w[2, 2, 0, 3] = -0.15
    w[:, 1, :, 3] = [0, 0.15, 0]
    ball = np.full((5, 3), 10.0)
    fixed = repair_low_knees(w, ball, 25)
    np.testing.assert_allclose(fixed[2, 2, :, 3], w[1, 2, :, 3], atol=1.0e-12)
    np.testing.assert_array_equal(fixed[:, 1], w[:, 1])
    np.testing.assert_array_equal(fixed[:, 3, :, 3], w[:, 3, :, 3])
    np.testing.assert_allclose(np.linalg.det(fixed[:, 2:4, :, :3]), 1.0, atol=1e-10)
    ball[2] = [0, 0.1, 0]
    np.testing.assert_array_equal(repair_low_knees(w, ball, 25), w)


def test_reassign_kick_requires_consistent_ankle_and_ball_impulse():
    n = 22
    w = np.tile(np.eye(4)[:3], (n, 26, 1, 1))
    w[:, 1, 0, 3] = 1.0
    w[:, 5, 1, 3] = 0.14
    w[13, 5, 0, 3] = 0.69
    ball = np.tile([0.0, 0.105, 0.0], (n, 1))
    ball[11:, 0] = 0.6 * np.arange(1, n - 10)
    cam = np.tile(np.eye(4)[[0, 2, 3]], (n, 1, 1))
    uv = np.zeros((n, 12, 2))
    uv[:, 11, 0] = -0.35
    good = np.ones((n, 12), bool)

    def events():
        return list(candidates(w, cam, uv, good, ball, 25))

    (event,) = events()
    assert event[:2] == (10, 1)
    np.testing.assert_allclose(event[2], [-0.35, 0.0])
    good[8:11] = False
    assert not events()
    good[:] = True
    uv[9, 11, 0] = 0
    assert not events()
    uv[9, 11, 0] = -0.35
    ball[:, 0] = 0
    assert not events()


def test_lifted_or_changing_contact_vertex_cannot_count_as_less_sliding():
    from kit_balance_eval import sole_speed

    a = np.zeros((3, 3, 2))
    b = a.copy()
    a[:, 0, 0] = [0.0, 0.04, 0.08]
    b[:, 0, 0] = [0.0, 0.01, 0.02]
    b[2, 1, 0] = 0.035
    # Second vertex passes close to the floor, but never for both frames.
    a[1, 1, 1] = 0.05
    speed = sole_speed(a, b, np.array([[0, 1], [1, 2]]), 25)
    np.testing.assert_allclose(speed, [[1.0], [0.25]])
