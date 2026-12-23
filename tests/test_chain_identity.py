from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from scripts.prepare_chain_video import targets
from scripts.review_chain_identity import evaluate

from aifootball.analytics.chain_identity import (
    Evidence,
    Similarity,
    block_reason,
    chain_number,
    changes_kit,
    cluster,
    describe,
    identify,
    jersey,
    same_box_seam,
    visible_lineup,
)


def tracks(n=7):
    return {i: dict(track_id=i, team='A', role='player', intervals=[[i, i + 0.9]]) for i in range(1, n + 1)}


def metric(n=7):
    f = {i: Evidence(np.eye(4)) for i in range(1, n + 1)}
    return Similarity(f, {i: i - 1 for i in f}, np.ones((n, n)) * 0.9)


def detection(i):
    return np.array([[i, 1, 1, 51, 101], [i + 0.04, 2, 2, 52, 102]])


def fixture():
    doc = dict(tracks=list(tracks().values()), groups=[dict(track_ids=[1, 2]), dict(track_ids=[3, 4])])
    run = dict(id='child', tracks=doc, absent_players=[], side_map_verified=True, side_map={'A': 'home', 'B': 'away'})
    return dict(
        run=run,
        protected=[],
        ass={str(i): dict(player_id='stable') for i in [5, 6, 7]},
        context=dict(rosters=[dict(side='home', player_id='stable', shirt_number='19')]),
    )


def test_number_needs_repeated_distinct_frames():
    assert jersey([(1, 6, 1)] * 6 + [(2, 6, 0.3)]) == (None, False)
    assert jersey([(i, 0, 1) for i in range(3)]) == (0, False)
    assert jersey([(i, n, 1) for i, n in enumerate([8, 8, 8, 1, 1, 1])]) == (None, True)
    f = {i: Evidence(np.eye(4), reads=((0, 11, 1),)) for i in [1, 2, 3]}
    assert chain_number([1, 2, 3], f) == (11, False)
    f[1] = Evidence(np.eye(4), number=11)
    f[2] = Evidence(np.eye(4), number=20)
    assert chain_number([1, 2, 3], f) == (None, True)


def test_timing_and_overlap_require_same_subject():
    a = detection(1)
    assert same_box_seam(a, a)
    assert not same_box_seam(a, detection(2))
    assert not same_box_seam(a, a + [0, 90, 0, 90, 0])
    t = tracks()
    t[2]['intervals'] = [[1.8, 2.1]]
    assert block_reason([1, 2], t, {}, set(), metric().features, {1: a, 2: detection(2)}) == 'collision'


def test_frame_selection_includes_edges_and_rejects_repeated_tracks():
    boxes = {1: detection(1), 2: detection(2)}
    _, info = targets(boxes, [[1, 2]], 1920, 1080)
    assert info[1]['ts'] == [1, 1.04] and info[2]['chain'] == 1
    with pytest.raises(ValueError):
        targets(boxes, [[1, 2], [2, 1]], 1920, 1080)


def test_clothes_can_change_inside_one_fragment():
    imgs = np.zeros((40, 128, 64, 3), np.uint8)
    imgs[12:22, 16:78, :, 2] = 255
    assert changes_kit(describe(imgs, np.ones(40)).colors)
    assert not changes_kit(describe(imgs[:10], np.ones(10)).colors)
    with pytest.raises(ValueError):
        describe(imgs, np.ones(3))


def test_same_number_does_not_override_appearance_or_timing():
    profiles = [
        dict(player='A', score=0.97, weakest=0.1, collision=False, number_conflict=False, samples=6, keeper=False)
    ]
    assert identify(profiles) == (None, 'weak')
    profiles[0].update(weakest=0.9, collision=True)
    assert identify(profiles + [dict(profiles[0], player='B', collision=False)]) == (None, 'simultaneous')


def test_clustering_cannot_bridge_concurrent_groups_or_conflicting_numbers():
    t = tracks()
    m = metric()
    c = {1: [1, 2], 3: [3, 4], 5: [5, 6]}
    assert cluster(c, t, m) == [(1, 3, 5)]
    t[5]['intervals'] = [[1, 1.9]]
    assert len(cluster(c, t, m)) == 2
    m.features[1] = Evidence(np.eye(4), number=1)
    m.features[5] = Evidence(np.eye(4), number=5)
    assert len(cluster(c, tracks(), m)) == 2
    t[3]['team'] = t[4]['team'] = 'B'
    assert len(cluster(c, t, m)) == 3


def test_no_bridge_over_low_similarity():
    m = metric()
    for i, j in product((1, 2), (5, 6)):
        m.matrix[i - 1, j - 1] = m.matrix[j - 1, i - 1] = 0
    assert len(cluster({1: [1, 2], 3: [3, 4], 5: [5, 6]}, tracks(), m)) == 2


def test_visual_lineup_counts_distinct_ids_not_boxes():
    t = tracks()
    boxes = {i: detection(1) for i in t}
    for v in t.values():
        v['intervals'] = [[1, 2]]
    owners = {i: str(i) for i in range(2, 8)}
    owners[7] = '2'
    assert visible_lineup([1], t, owners, boxes) == (5, 2)
    boxes[5] = detection(1.3)
    assert visible_lineup([1], t, owners, boxes) == (4, 0)


def test_respects_previous_reviews_and_roster_without_mutating_snapshot():
    state = fixture()
    before = deepcopy(state)
    boxes = {i: detection(i) for i in tracks()}

    def propose():
        return evaluate(state, [[1, 2]], boxes, metric())['rows'][1]

    assert propose()['proposal'] == 'stable'
    assert state == before
    state['run']['absent_players'] = ['stable']
    assert propose()['proposal'] is None
    state['run']['absent_players'] = []
    state['context']['rosters'][0]['side'] = 'away'
    assert propose()['proposal'] is None
    state['context']['rosters'][0]['side'] = 'home'
    state['run']['tracks']['manual_hybrid'] = {'A': dict(auto=state['ass'], review=[])}
    assert propose()['reason'] == 'no_reference'
    state['protected'] = [2]
    assert propose()['reason'] == 'prior_decision'
    state['protected'] = []
    state['ass']['2'] = dict(player_id=None)
    assert propose()['reason'] == 'prior_decision'


def test_conflicting_predictions_are_both_withheld():
    state = fixture()
    state['run']['tracks']['tracks'][2]['intervals'] = [[1.2, 1.9]]
    r = evaluate(state, [[1, 2], [3, 4]], {i: detection(i) for i in tracks()}, metric())
    assert all(v['reason'] == 'duplicate_candidate' and not v['proposal'] for v in r['rows'].values())
    with pytest.raises(ValueError):
        evaluate(state, [[1, 2], [1, 2]], {}, metric())


def test_number_and_split_parent_veto():
    state = fixture()
    m = metric()
    m.features[1] = Evidence(np.eye(4), number=18)
    boxes = {i: detection(i) for i in tracks()}
    assert evaluate(state, [[1, 2]], boxes, m)['rows'][1]['reason'] == 'number_conflict'
    for row in state['run']['tracks']['tracks']:
        row['split_from'] = 11
    assert evaluate(state, [[1, 2]], boxes, m)['rows'][1]['reason'] == 'no_reference'
