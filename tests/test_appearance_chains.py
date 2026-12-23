"""Only synthetic kit, tracking and roster data."""

from copy import deepcopy

import numpy as np
import pytest

from aifootball.analytics.appearance_chains import (
    continuity_alert,
    distant_neighbors,
    frame_similarity,
    fuse,
    gallery,
    outfit,
    pool_embeddings,
    rank,
    rare_uniform_review,
    suggest,
    uniform_candidate,
    uniform_signature,
    uniform_support,
    veto,
)


def crop(boot):
    images = np.full((6, 128, 64, 3), 120, np.uint8)
    images[:, 16:52, 14:50] = (20, 250, 100)
    images[:, 55:80, 14:50] = (245, 30, 10)
    images[:, 106:121, 12:52] = boot
    return images


def track(i, start, side='A', raw=None):
    return dict(track_id=i, team=side, intervals=[[start, start + 1]], role='player', split_from=raw)


def test_separate_shoes_from_uniform_and_reject_malformed_crops():
    kit, red = outfit(crop((0, 0, 255)))
    also, blue = outfit(crop((255, 0, 0)))
    assert np.allclose(kit, also)
    assert red @ blue < 0.4
    with pytest.raises(ValueError):
        outfit(crop((0, 0, 0))[:0])


def test_single_example_requires_both_colours_on_every_part():
    images = crop((10, 20, 30))
    sig = uniform_signature(images)
    assert sig and uniform_signature(np.zeros_like(images)) is None
    t = {1: track(1, 0), 2: track(2, 70), 3: track(3, 110)}
    zones = {i: uniform_support(images, sig) for i in t}
    assert uniform_candidate([2, 3], 1, t, zones)
    zones[3][:, 1] = 0
    assert not uniform_candidate([2, 3], 1, t, zones)
    assert not uniform_candidate([2], 1, t, zones, gap=80)


def test_time_buffer_for_whole_chain_and_raw_siblings():
    t = [
        track(0, 0),
        track(1, 100),
        track(2, 300, 'B'),
        track(3, 270),
        track(4, 240, raw=1),
        track(5, 130),
        track(6, 320),
    ]
    refs = dict.fromkeys(range(7), 'a')
    assert gallery([0, 1], t, refs, blocked={6}) == {'a': [3]}
    assert not gallery([1, 2], t, refs)


def test_outlier_duplicate_and_tie_cannot_win_alone():
    scores = np.ones((7, 7))
    lk = {i: i for i in range(7)}
    groups = {'a': [1, 1, 1], 'b': [4, 5, 6]}
    assert rank([0], groups, lk, scores) is None
    groups['a'] = [1, 2, 3]
    assert not rank([0], groups, lk, scores).unanimous
    scores[0, 2:4] = 0.1
    assert rank([0], groups, lk, scores).owner == 'b'
    scores[0, 3] = np.nan
    with pytest.raises(ValueError):
        rank([0], groups, lk, scores)


def test_suggest_excludes_auto_for_training_and_preserves_input():
    people = {1: 'p', 2: 'p', 3: 'p', 4: 'q', 5: 'q', 6: 'q'}
    tracks = [track(i, 200 + i if i else 0) for i in range(9)]
    tracks[7] = track(7, 1)
    tracks[8] = track(8, 0)
    review = dict(tracks=tracks, groups=[dict(track_ids=[0, 7])])
    before = deepcopy(review)
    lookup = {i: i for i in range(9)}
    scores = np.zeros((9, 9), dtype=float)
    scores[:, 1:4] = 0.91
    looks = np.ones((9, 1))

    def run():
        return suggest(review, people, {'p': 'A', 'q': 'A'}, lookup, scores, looks, looks, trusted=people)

    (result,) = run()
    assert result.match.owner == 'p' and result.free == (0, 7) and result.blocked is None
    assert review == before and len(people) == 6
    review['manual_hybrid'] = {'A': {'auto': {'1': 'p'}}}
    assert run()[0].blocked == 'insufficient'
    review['manual_hybrid'] = {}
    review['groups'].append(dict(track_ids=[8]))
    assert [s.blocked for s in run()] == ['collision', 'collision']
    review['manual_group_breaks'] = [[7, 6]]
    assert run()[0].blocked == 'protected'


def test_safety_and_half_open_intervals():
    t = {0: track(0, 0), 1: track(1, 1), 2: track(2, 1.5)}
    assert veto([0, 1], t, {0: None}, 'a') == 'conflict'
    assert veto([0, 1], t, {0: 'b'}, 'a') == 'conflict'
    assert veto([0, 1], t, {2: 'a'}, 'a') == 'overlap'
    assert veto([1, 2], t, {}, 'a') == 'overlap'
    assert veto([0, 1], t, {0: 'a'}, 'a') is None


def test_anonymous_matches_require_distant_same_side():
    t = {i: track(i, i * 100, 'B' if i == 4 else 'A') for i in range(5)}
    scores = np.ones((5, 5))
    result = list(distant_neighbors([[0, 1], [2, 3], [4]], t, {i: i for i in t}, scores))
    assert result == [(0, 1, 1.0, 1), (1, 0, 1.0, 1)]


def test_review_changes_and_ignore_boundary_clipping():
    times = np.arange(9) * 0.25
    boxes = np.tile([22, 22, 82, 132], (9, 1))
    scores = np.ones(9)
    scores[2:5] = 0.3
    assert continuity_alert(times, boxes, scores, width=240, height=400) == 'interior'
    boxes[3, 0] = 0
    assert continuity_alert(times, boxes, scores, width=240, height=400) is None
    boxes[-1, 3] = 260
    scores[-1] = 0.15
    assert continuity_alert(times, boxes, scores, width=240, height=400) == 'endpoint'
    with pytest.raises(ValueError):
        continuity_alert(times[::-1], boxes, scores, width=240, height=400)


def test_same_team_centering_with_sparse_samples():
    rows = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    team = np.array(['a', 'a', 'b', 'b'])
    emb = pool_embeddings(rows, np.arange(3), np.ones(3), team)
    assert np.allclose(emb[0], -emb[1]) and not emb[2:].any()
    v = emb @ emb.T
    assert np.isfinite(fuse(v, v, v, emb, emb, team)).all()
    with pytest.raises(ValueError):
        fuse(v[:-1], v, v, emb, emb, team)


def test_rare_uniform_is_review_only_with_one_label_and_unique_kit():
    tracks = {i: track(i, i * 80) for i in range(11)}
    groups = [[i, i + 1] for i in range(1, 11, 2)]
    images = crop((80, 45, 95))
    panels = {i: images if i < 3 else np.zeros_like(images) for i in tracks}
    assert rare_uniform_review(groups, tracks, {0: 'p'}, 0, panels.get) == [(1, 2)]
    assert not rare_uniform_review(groups, tracks, {0: 'p'}, 0, panels.get, protected=[1])
    assert not rare_uniform_review(groups, tracks, {0: 'p', 9: 'q'}, 0, panels.get)
    assert not rare_uniform_review(groups, tracks, {0: 'p'}, 0, lambda _: images)
    assert np.allclose(frame_similarity(images, images), 1)
