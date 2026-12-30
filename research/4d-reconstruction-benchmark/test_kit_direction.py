"""Synthetic tests with no private models, poses or images."""

import numpy as np
import pytest
from kit_direction import contact_plan, merged_windows, pathway, rot, tensor
from kit_direction_obs import FLIP


@pytest.mark.parametrize('angle', [2.13, -2.13])
def test_depth_sign_survives_gap_and_pan(angle):
    fps = 25
    # Camera moves past the angle wrap. The player's heading stays fixed.
    front = np.linspace(-0.24, 0.24, 36)
    offset = angle - front
    measured = np.stack([np.cos(offset)] * 2 + [np.sin(offset)] * 5, axis=1)
    trust = np.ones_like(measured)
    measured[18, 2:] *= -1
    trust[12:16] = 0
    inferred = pathway(front, measured, trust, fps)
    assert np.max(abs(np.angle(np.exp(1j * (inferred - angle))))) < 0.13
    assert np.max(abs(np.diff(inferred))) < 0.12


def test_missing_direction_does_not_choose_temporal_spin():
    front = np.zeros(25)
    measured = np.zeros((25, 7))
    assert np.ptp(pathway(front, measured, measured, 25)) == 0


def test_offsets_and_chirality():
    assert np.array_equal(np.array(FLIP)[FLIP], np.arange(23))
    assert FLIP[17:] == [20, 21, 22, 17, 18, 19]
    for axis in range(3):
        q = rot(tensor(np.linspace(-4.0, 4.0, 11)), axis).numpy()
        np.testing.assert_allclose(np.linalg.det(q), 1, atol=1.0e-10)
        np.testing.assert_allclose(q @ q.transpose(0, 2, 1), np.tile(np.eye(3), (11, 1, 1)), atol=1.0e-10)


def test_window_merger_preserves_holes():
    assert list(merged_windows([])) == []
    assert list(merged_windows([(0, 23), (17, 26), (30, 40), (31, 38)])) == [(0, 26), (30, 40)]


def test_loaded_foot_and_moving_foot():
    still = np.zeros((30, 3, 2))
    still[:, 1, 0] = 0.003
    still[:, 1, 1] = 0.04
    swing = still.copy()
    swing[:, 0, :] = 0.12 * np.arange(len(still))[:, None]
    grip, lift, indices = contact_plan([tensor(x) for x in (still, swing)], 25)
    assert grip[:, 0].min() > 0.99 and grip[:, 1].max() < 0.01
    assert lift[:, 1].min() > 0.035 and lift[:, 0].max() < 0.001
    assert indices[0].sum() == 0
