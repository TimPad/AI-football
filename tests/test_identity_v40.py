"""Automatic label reconciliation on synthetic, unannotated observations."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.boundary_repair import local_identities
from aifootball.perception.label_continuity import recover_labels
from test_identity_v38 import describe, frame, segment


def pair(start=21, *, tie=False):
    data = frame(segment(1, 0, 20), segment(2, start, 50), segment(9, 0, 50), *([segment(3, start, 50)] if tie else []))
    right = pl.col('track_id').is_in([2, 3])
    return data.with_columns(
        team=pl.when(right).then(pl.lit('B')).otherwise('team'),
        raw_track_id=pl.when(right).then(1).otherwise('raw_track_id'),
        split_reason=pl.when(right & (pl.col('frame_id') == start))
        .then(pl.lit('appearance'))
        .otherwise('split_reason'),
    )


def run(rows, venue, *, reverse=False, previous=None, boundaries=None, people=None):
    if people is None:
        people = np.where(rows['track_id'].to_numpy() == 9, 2, 1)
    _, features, witnesses, kit = describe(rows, people)
    result, log = recover_labels(
        rows.reverse() if reverse else rows, venue, features, witnesses, kit, boundaries or [], previous or []
    )
    json.dumps(log, allow_nan=False)
    return result, log


def test_repeated_source_with_strong_independent_support(venue):
    data = pair()
    rows, log = run(data, venue)
    again, second = run(data, venue, reverse=True)
    assert rows.equals(again) and log == second
    (e,) = log
    assert e['reason'] == 'accepted' and e['evidence'] == 'source_consensus'
    assert e['cost'] == pytest.approx(sum(e['components'].values()))
    assert e['teams'] == ['A', 'B'] and e['team'] == 'B'
    assert set(rows['track_id']) == {1, 9}
    assert set(rows.filter(pl.col('track_id') == 1)['team']) == {'B'}
    assert rows.drop('team', 'track_id').equals(data.drop('team', 'track_id'))


@pytest.mark.parametrize(
    'block', ['overlap', 'bench', 'speed', 'role', 'different', 'tie', 'split', 'alias', 'missing', 'time', 'occluded']
)
def test_impossible_or_ambiguous_pairs_are_not_changed(venue, block):
    data = pair(18 if block == 'overlap' else 24 if block == 'time' else 21, tie=block == 'tie')
    right = pl.col('track_id') == 2
    params = {}
    if block == 'bench':
        venue = replace(venue, bench=(9.0, 11.0, 10.0))
    if block == 'speed':
        data = data.with_columns(foot_x=pl.when(right).then(300.0).otherwise('foot_x'))
    if block == 'role':
        data = data.with_columns(role=pl.when(right).then(pl.lit('goalkeeper')).otherwise('role'))
    if block == 'time':
        data = data.with_columns(split_reason=pl.when(right).then(pl.lit('time')).otherwise('split_reason'))
    if block == 'occluded':
        data = data.with_columns(visibility=pl.when(right).then(pl.lit('occluded')).otherwise('visibility'))
    if block == 'different':
        params['people'] = data['track_id'].to_numpy()
    if block == 'split':
        params['previous'] = [dict(reason='accepted', action='split', result=[1, 4])]
    if block == 'alias':
        params['boundaries'] = [dict(reason='accepted', identity_link=[1, 9])]
    if block == 'missing':
        rows, log = recover_labels(data, venue, None, {}, None, [], [])
        assert rows.equals(data) and not log
        return
    rows, log = run(data, venue, **params)
    assert rows.equals(data)
    assert all(e['reason'] != 'accepted' for e in log)
    if block == 'tie':
        assert {e['reason'] for e in log} == {'ambiguous', 'competing'}


def test_missing_feet_allow_only_a_visual_link(venue):
    first = (pl.col('frame_id') == 21) & (pl.col('track_id') == 2)
    data = pair().with_columns(
        foot_y=pl.when(first).then(80.0).otherwise('foot_y'),
        visibility=pl.when(first).then(pl.lit('occluded')).otherwise('visibility'),
    )
    people = np.where(data['track_id'].to_numpy() == 9, 2, 1)
    people[data.select(first).to_series().to_numpy()] = 2
    _, features, witnesses, kit = describe(data, people)
    witnesses = {str(k): np.ones(len(data), int) for k in range(4)}
    rows, log = recover_labels(data, venue, features, witnesses, kit, [], [])
    (e,) = log
    assert e['motion_break'] and e['bracket']['frames'] == [19, 22]
    assert e['profile_cosine'] == 1 and e['samples'] == [20, 28]
    assert local_identities(log) == {2: 1}
    assert rows['track_id'].equals(data['track_id'])


def test_no_bridge_through_an_unknown_player_between_opponents(venue):
    data = frame(segment(1, 0, 20), segment(2, 21, 32), segment(3, 33, 55))
    mid = pl.col('track_id') == 2
    data = data.with_columns(
        raw_track_id=pl.lit(1),
        team=pl.when(mid).then(None).when(pl.col('track_id') == 3).then(pl.lit('B')).otherwise('team'),
        role=pl.when(mid).then(pl.lit('unknown')).otherwise('role'),
    )
    rows, log = run(data, venue)
    assert rows.equals(data)
    assert {(e['source'], e['target']): e['reason'] for e in log} == {
        (1, 2): 'chain_labels',
        (1, 3): 'unresolved_label',
        (2, 3): 'chain_labels',
    }


def test_scale_change_cannot_link_a_short_unknown_to_a_different_player(venue):
    from aifootball.perception.label_continuity import _evidence

    e = dict(
        roles=['unknown', 'player'],
        gap_s=0.4,
        head_shift=0.2,
        witnesses=[],
        profile_cosine=0.82,
        profile_kit=[8, 18],
        cover=[9],
        samples=[3, 40],
        length=[7, 69],
        distance_m=1.0,
        error_m=1.0,
        same_raw=False,
        step=[0.4, 1.0, 0.2],
        border=None,
        provisional=False,
        scene_support=6,
        height_ratio=1.1,
    )
    assert _evidence(e) == 'partial_profile'
    assert _evidence(dict(e, height_ratio=2.4)) is None
    assert _evidence(dict(e, cover=[], exiting_cover=None)) is None


def test_truncated_exit_needs_preceding_anchor(venue):
    from types import SimpleNamespace

    from aifootball.perception.label_continuity import _apply

    data = pair()
    ids = data['track_id'].to_numpy()
    view = SimpleNamespace(seq={i: np.flatnonzero(ids == i) for i in (1, 2)}, raw=ids)
    edge = dict(source=1, target=2, cost=0.21, team='A', role='player', action='join', evidence='bottom_exit')
    assert _apply(view, data, {(1, 2): edge}).equals(data)
    assert edge['reason'] == 'missing_bracket'


@pytest.mark.parametrize(
    'near_goal, n_refs, expected', [(True, 8, 'keeper_return'), (False, 8, 'field_kit'), (False, 3, 'uncertain_keeper')]
)
def test_keeper_role_requires_depth_or_independent_field_kit(venue, near_goal, n_refs, expected):
    data = frame(segment(1, 0, 30), segment(2, 35, 570), *(segment(k, 0, 90) for k in range(3, 3 + n_refs)))
    keeper = pl.col('track_id') == 2
    data = data.with_columns(
        team=pl.when(keeper).then(pl.lit('B')).otherwise('team'),
        role=pl.when(keeper).then(pl.lit('goalkeeper')).otherwise('role'),
        foot_x=pl.lit(30.0 if near_goal else 90.0),
    )
    out, log = run(data, venue, people=np.ones(len(data), int))
    (e,) = log
    if expected == 'uncertain_keeper':
        assert out.equals(data) and e['reason'] == expected
    else:
        assert e['reason'] == 'accepted' and e['evidence'] == expected
        assert e['role'] == ('goalkeeper' if near_goal else 'player')
        assert e['team'] == ('B' if near_goal else 'A')


def test_conflicting_local_gallery_vetoes_unknown_even_when_motion_matches(venue):
    data = frame(segment(1, 0, 15), segment(2, 25, 90), *(segment(k, 0, 90) for k in range(3, 11)))
    unknown = pl.col('track_id') == 1
    data = data.with_columns(
        team=pl.when(unknown).then(None).when(pl.col('track_id') == 2).then(pl.lit('B')).otherwise('team'),
        role=pl.when(unknown).then(pl.lit('unknown')).otherwise('role'),
    )
    rows, log = run(data, venue, people=np.ones(len(data), int))
    (e,) = log
    assert rows.equals(data) and e['reason'] == 'opposing_votes'
    assert e['team_votes'] == [{'A': 8}, {'A': 8}]
