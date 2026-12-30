"""Synthetic tests only. No participants, clips or fitted meshes needed."""

import base64

import numpy as np
import pytest
from kit_pack import compress
from track_kit import code, color, infer, track_groups, unpack, vote


def test_crossing_keeps_linked_kit_even_if_team_classifier_changes():
    ids = np.array([[0, 1, 1, 0], [0, 2, 2, 1], [1, 1, 2, 0], [1, 2, 1, 1]])
    groups = track_groups(ids, [{'tags': {'1': 0}}, {'tags': {'2': 0}}])
    assert groups.tolist() == [0, 1, 1, 0]


def test_two_confirmed_players_can_use_the_same_slot_sequentially():
    ids = np.array([[i, 3, 7, 0] for i in range(6)])
    frames = [{'tags': {'3': 1}}, {'tags': {'3': 1}}, {}, {}, {'tags': {'3': 4}}, {'tags': {'3': 4}}]
    assert track_groups(ids, frames).tolist() == [0, 0, 0, 1, 1, 1]


def test_low_and_high_socks_serialize_independently():
    low = unpack('Swrrw')
    high = unpack('SwrrW')
    assert low[4] == high[4] and low[5] == 0 and high[5] == 1
    assert {unpack(s + 'wrrw')[0] for s in 'BRSL'} == {0, 1, 2, 3}


def test_occlusion_gets_less_weight_than_clear_samples():
    colors = np.array([[209, 12, 30], [2, 4, 8], [219, 17, 28]])
    assert color(colors).tolist() == ['r', 'k', 'r']
    assert vote([(colors, np.ones(3, bool))], np.arange(3), np.array([0.8, 0.11, 0.73]))[0] == 'r'


def test_segment_inference_separates_shorts_and_sock_height():
    crops = np.full((4, 240, 160, 3), [12, 15, 20], dtype='u1')
    crops[:, 50:111] = [206, 12, 28]
    crops[:, 119:150] = [21, 43, 161]
    crops[:, 160:215] = [228, 229, 226]
    uv = np.zeros((4, 17, 2))
    uv[:, :] = [80, 40]
    for i, y in enumerate([60, 83, 98, 116, 158, 200]):
        uv[:, 1 + 2 * i : 3 + 2 * i] = [[66, y], [94, y]]
    s = dict(crops=crops, uv=uv, score=np.ones(4), valid=np.ones((4, 17), bool))
    assert code(infer(s, np.zeros(4, int))[0])[1:] == 'rrbW'
    crops[:, 160:190] = [178, 128, 100]
    assert code(infer(s, np.zeros(4, int))[0])[1:] == 'rrbw'


def test_browser_matrix_layout_and_bounds():
    rng = np.random.default_rng(42)
    origins = rng.normal(size=(6, 3))
    matrices = rng.uniform(-1.3, 1.3, (6, 24, 3, 4))
    matrices[:, :, :, 3] += origins[:, None]
    raw = np.frombuffer(base64.b64decode(compress(matrices, origins)), 'u1').reshape(576, 6)
    signed = raw[::2].astype(int) + 256 * raw[1::2].view('i1').astype(int)
    decoded = signed.T.reshape(6, 24, 3, 4) / 8192
    decoded[:, :, :, 3] += origins[:, None]
    np.testing.assert_allclose(matrices, decoded, atol=0.5 / 8192)
    matrices[0, 0, 0, 0] = 4.2
    with pytest.raises(ValueError):
        compress(matrices, origins)
