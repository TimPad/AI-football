"""Synthetic fixtures only, without portraits or participant metadata."""

import numpy as np
import pytest
from kit_facial import frame_candidates, propose, suggestions
from kit_pack import appearance


def test_bad_angles_and_occlusion_do_not_vote():
    front = np.array([[80, 44, 0.96], [83, 40, 0.92], [77, 40, 0.92], [87, 41, 0.85], [73, 41, 0.85]])
    samples = np.tile(front, (5, 1, 1))
    samples[1, 1:3] = front[[2, 1]]
    samples[2, 0, 2] = 0.02
    centers = np.tile([80, 44], (5, 1))
    centers[3, 0] += 50
    ok, *_ = frame_candidates(samples, np.array([100, 100, 100, 100, 40]), centers)
    assert ok.tolist() == [True, False, False, False, False]


def test_facial_hair_is_not_inferred_from_a_single_dark_frame():
    samples = np.zeros((5, 6))
    samples[:, 3] = 120
    images = np.full((5, 80, 80, 3), 160, np.uint8)
    images[1, 46:64] = 30
    assert propose(samples, images) == (0, 0, 5)
    assert propose(samples[:2], images[:2]) == (0, 0, 0)
    images[:, 52:64] = 20
    assert propose(samples, images) == (3, 0, 5)
    images[:, 46:51] = 40
    assert propose(samples, images) == (3, 1, 5)


def test_one_slot_must_not_pool_two_tracks(tmp_path):
    np.savez(
        tmp_path / 'k.npz', samples=[[1, 0, 80, 110, 0, 3], [1, 1, 90, 120, 0, 4]], images=np.zeros((2, 80, 80, 3))
    )
    with pytest.raises(ValueError, match='multiple tracks'):
        suggestions(tmp_path, ['k'])


def test_legacy_and_tagged_looks_are_independent():
    style = {'base': 'SrrkW', 'tagged': 'RcckK', 'hair': 0x211D19}
    old = appearance(style, 'base')
    assert len(old) == 10
    style['facial'] = {'tagged': [0, 2]}
    assert appearance(style, 'base') == old
    assert appearance(style, 'tagged')[10:] == [0, 2]
    style['facial']['base'] = [2, 0]
    assert appearance(style, 'base') == old + [2, 0]


@pytest.mark.parametrize('bad', [[0, 3], [4, 1], [-1, 0], [1], [2, False], [0.2, 0], ['file', 1], None])
def test_bad_facial_codes_cannot_enter_the_pack(bad):
    with pytest.raises(ValueError):
        appearance({'base': 'SrrkW', 'hair': 0, 'facial': {'base': bad}}, 'base')
