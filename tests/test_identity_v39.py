"""Automatic continuity decisions on synthetic tracks, with no review or roster data."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.boundary_repair import local_identities, with_visual_ids
from aifootball.perception.continuity import reconcile
from test_identity_v38 import describe, frame, segment


def pair(start=24):
    return frame(segment(1, 0, 20), segment(2, start, 50), segment(9, 0, 50))


def run(data, venue, *, reverse=False, previous=(), people=None):
    if people is None:
        people = np.where(data['track_id'].to_numpy() == 9, 2, 1)
    _, features, witnesses, kit = describe(data, people)
    rows, log = reconcile(data.reverse() if reverse else data, venue, features, witnesses, kit, previous)
    json.dumps(log, allow_nan=False)
    return rows, log


def test_recovery_is_deterministic_with_sparse_source_indices(venue):
    data = pair().filter(pl.col('frame_id') != 3)
    original = pair()
    _, features, witnesses, kit = describe(original, np.where(original['track_id'].to_numpy() == 9, 2, 1))
    rows, log = reconcile(data, venue, features, witnesses, kit, [])
    again, second = reconcile(data.reverse(), venue, features, witnesses, kit, [])
    assert rows.equals(again) and log == second
    assert set(rows['track_id']) == {1, 9}
    assert rows.drop('track_id').equals(data.drop('track_id'))
    (e,) = log
    assert e['reason'] == 'accepted' and e['action'] == 'join'
    assert e['cost'] == pytest.approx(sum(e['components'].values()))
    assert e['witnesses'] == ['0', '1', '2', '3']


@pytest.mark.parametrize(
    'block', ['team', 'goalkeeper', 'referee', 'overlap', 'bench', 'speed', 'reserved', 'missing', 'tie']
)
def test_impossible_or_ambiguous_pairs_are_not_joined(venue, block):
    data = pair(18 if block == 'overlap' else 24)
    right = pl.col('track_id') == 2
    previous = []
    if block == 'team':
        data = data.with_columns(team=pl.when(right).then(pl.lit('B')).otherwise('team'))
    if block in ('goalkeeper', 'referee'):
        data = data.with_columns(role=pl.when(right).then(pl.lit(block)).otherwise('role'))
    if block == 'bench':
        venue = replace(venue, bench=(9.0, 11.0, 10.0))
    if block == 'speed':
        data = data.with_columns(foot_x=pl.when(right).then(300.0).otherwise('foot_x'))
    if block == 'reserved':
        previous = [dict(reason='accepted', result_ids=[1])]
    if block == 'missing':
        assert reconcile(data, venue, None, {}, None, [])[1] == []
        return
    if block == 'tie':
        data = frame(segment(1, 0, 20), segment(2, 24, 50), segment(3, 24, 50), segment(9, 0, 50))
    rows, log = run(data, venue, previous=previous)
    assert rows.equals(data)
    assert not any(e['reason'] == 'accepted' for e in log)
    if block == 'tie':
        assert any(e['reason'] == 'ambiguous' for e in log)


def test_same_raw_loss_of_feet_keeps_physical_ids(venue):
    data = pair(21)
    first = pl.col('frame_id') == 21
    right = pl.col('track_id') == 2
    data = data.with_columns(
        raw_track_id=pl.when(right).then(1).otherwise('raw_track_id'),
        y2=pl.when(first & right).then(80.0).otherwise('y2'),
        foot_y=pl.when(first & right).then(80.0).otherwise('foot_y'),
        visibility=pl.when(first & right).then(pl.lit('occluded')).otherwise('visibility'),
        split_reason=pl.when(first & right).then(pl.lit('jump')).otherwise('split_reason'),
    )
    rows, log = run(data, venue)
    assert rows.equals(data)
    (e,) = log
    assert e['motion_break'] and e['anchor_step'][2] <= 0.8 and e['clean'] == [20, 25]
    assert local_identities(log) == {2: 1}
    seen = with_visual_ids(rows, {'visual_ids': local_identities(log)})
    assert set(seen['visual_id']) == {1, 9}
    assert seen.drop('visual_id').equals(data)


def test_occluded_middle_requires_both_anchors_and_one_team(venue):
    data = frame(segment(1, 0, 20), segment(2, 21, 32), segment(3, 33, 55))
    mid = pl.col('track_id') == 2
    data = data.with_columns(
        raw_track_id=pl.lit(1),
        y2=pl.when(mid).then(80.0).otherwise('y2'),
        foot_y=pl.when(mid).then(80.0).otherwise('foot_y'),
        visibility=pl.when(mid).then(pl.lit('occluded')).otherwise('visibility'),
        split_reason=pl.when(pl.col('frame_id').is_in([21, 33])).then(pl.lit('jump')).otherwise('split_reason'),
        role=pl.when(mid).then(pl.lit('unknown')).otherwise('role'),
        team=pl.when(mid).then(None).otherwise('team'),
    )
    rows, log = run(data, venue)
    assert local_identities(log) == {2: 1, 3: 1}
    assert set(rows['track_id']) == {1, 2, 3} and set(rows['team']) == {'A'}
    assert (
        not with_visual_ids(rows, {'visual_ids': local_identities(log)})
        .select('visual_id', 'frame_id')
        .is_duplicated()
        .any()
    )
    wrong = data.with_columns(team=pl.when(pl.col('track_id') == 3).then(pl.lit('B')).otherwise('team'))
    assert run(wrong, venue)[0].equals(wrong)
    assert not local_identities(run(wrong, venue)[1])


def test_truncated_different_entries_split_without_losing_source(venue):
    data = frame(segment(1, 0, 25), segment(1, 39, 65))
    right = pl.col('frame_id') >= 39
    data = data.with_columns(
        raw_track_id=pl.when(right).then(2).otherwise('raw_track_id'),
        x1=pl.when(right).then(240.0).otherwise(10.0),
        x2=pl.when(right).then(290.0).otherwise(60.0),
        y1=pl.lit(92.0),
        y2=pl.lit(100.0),
        visibility=pl.when(pl.col('frame_id') == 24).then(pl.lit('occluded')).otherwise('visibility'),
    )
    people = data['raw_track_id'].to_numpy()
    rows, log = run(data, replace(venue, frame_width=400, frame_height=100), people=people)
    (e,) = log
    assert e['reason'] == 'accepted' and e['evidence'] == 'bottom_crop'
    assert rows['track_id'].n_unique() == rows['fragment_id'].n_unique() == 2
    assert rows['raw_track_id'].equals(data['raw_track_id'])
    assert rows['split_reason'].drop_nulls().to_list() == ['continuity_conflict']


def test_orthogonal_reid_is_not_missing_evidence(venue):
    data = pair(21).with_columns(
        raw_track_id=pl.when(pl.col('track_id') == 2).then(1).otherwise('raw_track_id'),
        split_reason=pl.when(pl.col('frame_id') == 21).then(pl.lit('jump')).otherwise('split_reason'),
    )
    person = data['track_id'].to_numpy()
    _, features, _, _ = describe(data, person)
    _, _, witnesses, kit = describe(data, np.where(person == 9, 2, 1))
    out, journal = reconcile(data, venue, features, witnesses, kit, [])
    assert out.equals(data)
    (event,) = journal
    assert event['cosine'] == 0 and event['reason'] == 'insufficient_evidence'


def test_unknown_does_not_connect_opposing_teams(venue):
    data = frame(segment(1, 0, 20), segment(2, 24, 44), segment(3, 48, 68), segment(9, 0, 70))
    middle = pl.col('track_id') == 2
    data = data.with_columns(
        team=pl.when(middle).then(None).when(pl.col('track_id') == 3).then(pl.lit('B')).otherwise('team'),
        role=pl.when(middle).then(pl.lit('unknown')).otherwise('role'),
    )
    rows, journal = run(data, venue)
    assert rows.equals(data)
    assert [e['reason'] for e in journal] == ['chain_labels', 'chain_labels']


def test_long_stationary_gap_cannot_bypass_shirt_check(venue):
    data = frame(segment(1, 0, 40), segment(2, 61, 110), *(segment(k, 0, 110) for k in range(3, 9)))
    ids = data['track_id'].to_numpy()
    _, features, _, kit = describe(data, np.where(ids == 2, 1, ids))
    # Same position, similar embedding, different shirts. The shorter stationary
    # fallback must not override the long pause policy.
    kit[ids == 2, 0, :, 0] += 52
    features.vectors[ids == 2, 1:3] = [0.8, 0.6]
    witnesses = {str(k): ids for k in range(4)}
    rows, journal = reconcile(data, venue, features, witnesses, kit, [])
    assert rows.equals(data)
    (event,) = journal
    assert event['reason'] == 'insufficient_evidence'
