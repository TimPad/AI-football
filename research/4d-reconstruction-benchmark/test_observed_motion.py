"""Synthetic tests for the pre-stride replay path. No footage or character assets."""

import numpy as np
import pytest
from observed_motion import fit_sleeves, norm, restore, support_offsets, windows


def scene(n=14):
    ids = np.column_stack([np.arange(n), np.ones((n, 2), int)])
    source = np.zeros((n, 17, 3))
    source[:, 0, 2] = 1.7
    for s, sign in enumerate([1, -1]):
        source[:, 1 + s] = [sign * 0.2, 0, 1.43]
        source[:, 3 + s] = [sign * 0.09, 0.03, 1.15]
        source[:, 5 + s] = [sign * 0.09, 0.13, 0.9]
        source[:, 7 + s] = [sign * 0.11, 0, 0.92]
        source[:, 9 + s] = [sign * 0.11, 0.14, 0.53]
        source[:, 11 + s] = [sign * 0.11, 0, 0.11]
        source[:, 13 + s] = [sign * 0.11, -0.06, 0.04]
        source[:, 15 + s] = [sign * 0.11, 0.17, 0.04]
    generated = source.copy()
    generated[:, 9:, 1] += 0.14
    generated[:, :9, 1] += 3
    return dict(
        source=source,
        generated=generated,
        ids=ids,
        actor=ids[:, 1].copy(),
        valid=np.ones((n, 17), bool),
        ball=np.full((n, 3), np.nan),
        fps=25,
        protected=np.zeros(n, bool),
    )


def test_keep_sampled_and_intermediate_frames():
    take = scene()
    take['valid'][1::3] = False
    take['valid'][2::3] = False
    out, w = restore(**take)
    assert not w.any()
    np.testing.assert_array_equal(out, take['source'])


@pytest.mark.parametrize('joint', [9, 11, 13, 15])
def test_one_landmark_keeps_the_whole_leg(joint):
    take = scene()
    take['valid'][:, 9::2] = False
    take['valid'][5, joint] = True
    out, w = restore(**take)
    assert w[5, 0] == 0 and 0 < w[4, 0] < w[3, 0]
    assert w[-1, 0] == 1 and not w[:, 1].any()
    assert not np.array_equal(out[0, 11], take['source'][0, 11])
    np.testing.assert_array_equal(out[5], take['source'][5])
    np.testing.assert_array_equal(out[:, 10::2], take['source'][:, 10::2])
    np.testing.assert_array_equal(out[:, :9], take['source'][:, :9])
    for start in [7, 9]:
        np.testing.assert_allclose(
            norm(out[:, start] - out[:, start + 2]), norm(take['source'][:, start] - take['source'][:, start + 2])
        )


def test_protected_falls_and_ball_override_missing_leg():
    take = scene()
    take['valid'][:] = False
    take['protected'][3:5] = True
    take['ball'][8] = take['source'][8, 15]
    take['source'][10, 7:9, 2] = 0.44
    out, w = restore(**take)
    mask = [3, 4, 8, 10]
    assert not w[mask].any()
    assert w[0].min() > 0
    np.testing.assert_array_equal(out[mask], take['source'][mask])


@pytest.mark.parametrize('kind', ['slot', 'actor', 'team', 'jump', 'time'])
def test_boundary_does_not_link_two_short_gaps(kind):
    take = scene(4)
    take['valid'][:] = False
    if kind == 'jump':
        take['source'][2:, :, 0] += 2
    elif kind == 'actor':
        take['actor'][2:] += 1
    else:
        take['ids'][2:, ['time', 'slot', 'team'].index(kind)] += 1
    assert not restore(**take)[1].any()


def test_detector_cadence():
    assert not windows(np.ones(3, bool), 30).any()
    assert windows(np.ones(3, bool), 25).min() == 1
    assert windows(np.ones(4, bool), 30).min() == 1


def test_sleeve_clearance_keeps_lengths_and_only_adjusts_arms():
    p = scene()['source']
    out = fit_sleeves(p)
    assert out[0, 3, 0] > p[0, 3, 0]
    np.testing.assert_array_equal(out[:, 7:], p[:, 7:])
    np.testing.assert_array_equal(out[:, :3], p[:, :3])
    np.testing.assert_allclose(norm(out[:, 1:5] - out[:, 3:7]), norm(p[:, 1:5] - p[:, 3:7]))


def test_optional_support_is_bounded_and_excludes_flight():
    shoe = np.zeros((15, 2, 3))
    shoe[:, :, 0] = np.arange(15)[:, None] * 0.01
    free = np.ones(15, bool)
    free[7] = False
    off = support_offsets(shoe, 25, free)
    assert not off[7].any() and norm(off).max() <= 0.0650001
    assert np.abs(np.diff(shoe[:7, 0, 0] + off[:7, 0])).mean() < 0.001
    shoe[:, :, 1] = 0.07
    assert not support_offsets(shoe, 25, free).any()
