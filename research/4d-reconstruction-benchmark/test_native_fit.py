"""Synthetic tests only. No private skeleton, recording, or detector files."""

import numpy as np
from native_fit import PRIOR, fit_lengths, split
from native_reach_fit import refine
from native_series import groups


def setup_body(n=80):
    p = np.zeros((n, 13, 3))
    for j, d in enumerate([1.0, -1.0]):
        p[:, j + 1] = [0.20 * d, 1.43, 0]
        p[:, j + 3] = [0.29 * d, 1.16, 0.06]
        p[:, j + 5] = [0.35 * d, 0.99, 0.24]
        p[:, j + 7] = [0.11 * d, 0.92, 0]
        p[:, j + 9] = [0.11 * d, 0.49, 0.08]
        p[:, j + 11] = [0.11 * d, 0.055, 0.01]
    p[:, 0] = [0.0, 1.61, 0.0]
    return p


def test_time_split_and_rejected_points_do_not_affect_estimate():
    p = setup_body()
    pixels = p[:, :, :2] * 160.0
    labels = pixels.copy()
    valid = np.ones(labels.shape[:2], bool)
    train = ~split(np.arange(len(p)))
    valid[3:9] = False
    a, counts = fit_lengths(p, pixels, labels, valid, train)
    labels[~train] = 1.0e5
    labels[3:9] *= 4
    b, newcounts = fit_lengths(p, pixels, labels, valid, train)
    assert counts == newcounts
    np.testing.assert_array_equal(a, b)
    labels = pixels.copy()
    labels[:, 1:3, 0] *= 1.09
    c, _ = fit_lengths(p, pixels, labels, valid, train)
    assert c[0] > a[0]


def test_sparse_observations_retain_prior():
    p = setup_body(3)
    u = p[:, :, :2] * 100.0
    # No accepted observations provide length evidence.
    a, c = fit_lengths(p, u, u, np.zeros((3, 13), bool), np.ones(3, bool))
    assert not any(c)
    np.testing.assert_array_equal(a, PRIOR)


def test_same_slot_after_actor_or_kit_change_is_separate():
    meta = np.array([[0, 1, 1, 0], [1, 1, 2, 0], [2, 1, 2, 1], [3, 4, 2, 1]])
    assert [ix.tolist() for ix in groups(meta)] == [[0], [1], [2, 3]]


def test_refinement_preserves_length_and_protected_poses():
    obs = setup_body(12)
    start = np.broadcast_to(np.eye(4), (12, 26, 4, 4)).copy()
    for b, j in [(10, 1), (9, 3), (8, 5), (18, 2), (17, 4), (16, 6)]:
        start[:, b, :3, 3] = obs[:, j]
    start[:, 20, :3, 3] = [0.0, 1.36, 0.0]
    src = obs.copy()
    src[:, 5:7, 1] += 0.06
    P = np.broadcast_to(np.column_stack([np.eye(3), [0, 0, 8]]), (12, 3, 4))
    protected = np.arange(12) == 4
    meta = np.column_stack([np.arange(12), np.ones((12, 3), int)])
    result = refine(start.copy(), meta, obs, src, protected, P)
    assert np.abs(result - start).max() > 1.0e-5
    np.testing.assert_allclose(result[4], start[4], atol=1.0e-9)
    for a, b in [(10, 9), (9, 8), (18, 17), (17, 16)]:

        def lengths(x, a=a, b=b):
            return np.linalg.norm(x[:, a, :3, 3] - x[:, b, :3, 3], axis=1)

        np.testing.assert_allclose(lengths(result), lengths(start), atol=1.0e-10)
