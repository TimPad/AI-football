"""Synthetic regressions for IMM fallback, protected groups and marginal player-time."""

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest
from scripts.eval_imm_cascade import differences, load_gallery
from scripts.eval_motion_links import CUTOFF

from aifootball.analytics.imm_cascade import Support, boundary_support, candidates, cascade, chain_conflicts


def pair(i, j, csrt=0, imm=1, label='free'):
    return dict(g='g', a=i, b=j, key=f'{i}-{j}', sim=0.65, CSRT=csrt, IMM=imm, label=label)


def review():
    return dict(
        tracks=[dict(track_id=i, team='A', role='player', intervals=[[i, i + 0.75]]) for i in range(1, 8)],
        groups=[],
    )


def snapshot():
    return dict(run=dict(tracks=review()), ass={}, protected=[])


def good(_):
    return Support(0.35, 0.93, 0.76, 0.81)


def test_primary_has_priority_even_if_control_and_second_choice_not_promoted():
    rows = [pair(1, 3, 1, 0, 'yes'), pair(1, 4), pair(2, 4, imm=0.75), pair(3, 5)]
    proposals, controls, held = cascade(rows, snapshot(), good, CUTOFF)
    assert controls['guarded'] == {'1-3'}
    assert proposals['guarded'] == {'3-5'}
    assert held == {'1-4': 'rival'}
    assert not proposals['csrt']


def test_gap_may_have_one_incoming_and_one_outgoing_link():
    data = snapshot()
    data['ass'] = {'1': {'player_id': 'p'}}
    rows = [pair(1, 2, 1, 0, 'anchor'), pair(2, 3), pair(4, 5, label='veto'), pair(6, 7, label='known')]
    original = deepcopy(data)
    proposals, _, _ = cascade(rows, data, lambda _: Support(0.8, 0.9, 0.7, 0.8), CUTOFF)
    assert proposals['guarded'] == {'1-2', '2-3'}
    assert proposals['tight'] == proposals['csrt'] == {'1-2'}
    assert data == original


def test_conflicting_anchors_through_existing_group_quarantine_both_ends():
    data = snapshot()
    data['ass'] = {'1': {'player_id': 'p'}, '5': {'player_id': 'q'}}
    data['run']['tracks']['groups'] = [{'track_ids': [2, 3, 4]}]
    rows = [pair(1, 2, label='anchor'), pair(4, 5, label='anchor')]
    for order in [rows, rows[::-1]]:
        proposals, _, held = cascade(order, data, good, CUTOFF)
        assert not proposals['guarded']
        assert held == {'1-2': 'conflict', '4-5': 'conflict'}
    rows[0]['CSRT'] = 1
    assert cascade(rows, data, good, CUTOFF)[0]['guarded'] == {'1-2'}


def test_only_overlapping_proposals_for_same_player_are_blocked():
    r = review()
    r['tracks'][3]['intervals'] = [[2.3, 2.8]]
    rows = [pair(1, 2), pair(4, 5), pair(6, 7)]
    assert chain_conflicts(rows, r, {1: 'x', 5: 'x'}, set()) == {'1-2': 'overlap', '4-5': 'overlap'}
    assert not chain_conflicts(rows, r, {1: 'x', 5: 'y'}, set())
    assert not chain_conflicts(rows[:1], r, {4: None}, set())
    assert chain_conflicts(rows[:1], r, {4: 'x', 1: 'x'}, set()) == {'1-2': 'overlap'}


def test_no_crossing_manual_split_or_excluded_track():
    r = review()
    rows = [pair(1, 2), pair(2, 3)]
    assert set(chain_conflicts(rows, r, {}, [2]).values()) == {'protected'}
    assert set(chain_conflicts(rows, r, {3: None}, []).values()) == {'protected'}
    r['manual_group_breaks'] = [[3, 4]]
    assert set(chain_conflicts(rows, r, {}, []).values()) == {'protected'}
    r['tracks'][2]['split_from'] = 1
    assert set(chain_conflicts(rows, r, {}, []).values()) == {'split'}


def test_missing_tracker_colour_change_and_insufficient_gallery():
    red = np.full((6, 128, 64, 3), [0, 0, 180], dtype=np.uint8)
    mixed = red.copy()
    mixed[3:] = [0, 180, 0]
    obs = dict(fwd=[0, None], rev=[0, 0.2])
    assert boundary_support(obs, red, red).reject() is None
    assert boundary_support(obs, red, mixed).reject() == 'change'
    assert boundary_support(obs, mixed, red).reject() == 'outfit'
    assert boundary_support(obs, red, red[:2]).reject() == 'outfit'
    assert boundary_support(dict(obs, rev=[0, np.nan]), red, red).reject() == 'distance'
    assert boundary_support(dict(obs, rev=[0, 0.0]), red, red).reject() is None


def test_invalid_or_empty_candidates():
    a = pair(1, 2)
    assert not any(candidates([], CUTOFF))
    for b in (a, dict(a, g='other', key='other')):
        with pytest.raises(ValueError):
            candidates([a, b], CUTOFF)


def test_net_seconds_include_losses_and_do_not_credit_a_second_anchor_twice():
    grades = {k: ['ok'] for k in 'abcd'} | {'e': ['wrong']}
    shared = dict(g='s', track=1, full=4.0, live=2.5)
    credits = dict(a=shared, b=shared, c=dict(shared, g='h'), d=dict(shared, track=2, full=3, live=1))
    out = differences(set('abde'), set('ac'), grades, credits)
    assert (out['added_ok'], out['added_wrong'], out['lost_ok']) == (2, 1, 1)
    assert out['delta_fragments'] == 0
    assert out['delta_seconds'] == -1 and out['delta_in_possession'] == -1.5


def test_gallery_must_belong_to_current_interval(tmp_path):
    (tmp_path / 'crops').mkdir()
    assert cv2.imwrite(str(tmp_path / 'crops/g1.jpg'), np.zeros((384, 64, 3), dtype=np.uint8))
    ts = tmp_path / 'g-times.json'
    ts.write_text(json.dumps({'1': [1.0, 1.3, 1.4]}))
    assert load_gallery(tmp_path, 'g', snapshot())(1).shape == (3, 128, 64, 3)
    for invalid in ([1.0, 1.3, 1.9], [1.2, 1.1, 1.4], [1.0, 1.1]):
        ts.write_text(json.dumps({'1': invalid}))
        with pytest.raises(ValueError):
            load_gallery(tmp_path, 'g', snapshot())(1)
