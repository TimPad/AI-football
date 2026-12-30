"""Automatic goal ownership, independent role references and exclusivity."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import Features
from aifootball.perception.camera_motion import static_registration
from aifootball.perception.keeper_roles import _Ends, _exclusive, _Gallery, _Path, resolve_goalkeepers
from aifootball.perception.kit_samples import SHAPE
from aifootball.state.project import exclude_duplicates


def _match(change=True):
    # A and B exchange ends across an edit without a two-minute empty interval.
    # In each 30 s window the camera captures a different five-second attack.
    rows = []
    for period in range(12):
        flip = change and period >= 6
        for frame in range(period * 750, period * 750 + 130):
            for tid, team, x in [
                (1, 'A', 100.0),
                (2, 'A', 140.0),
                (3, 'B', 260.0),
                (4, 'B', 290.0),
                (10 + period, 'A', 10.0),
            ]:
                role = 'goalkeeper' if tid >= 10 and tid != 12 else 'player'
                label = 'B' if flip and role == 'goalkeeper' else team
                rows.append((frame, frame / 25, tid, tid, label, role, 400.0 - x if flip else x, 100.0, True, 'clean'))
    t = pl.DataFrame(
        rows,
        schema=[
            'frame_id',
            'ts',
            'track_id',
            'raw_track_id',
            'team',
            'role',
            'foot_x',
            'foot_y',
            'in_pitch',
            'visibility',
        ],
        orient='row',
    ).with_row_index('_sample')
    # Deliberately non-contiguous keys into the original banks.
    t = t.with_columns(_sample=pl.col('_sample') * 2 + 1)
    n = 2 * len(t)
    take = t['_sample'].to_numpy()
    person = np.minimum(t['track_id'].to_numpy(), 5)
    index = np.full(n, -1)
    index[take] = person
    kit = np.zeros((n, *SHAPE), np.float32)
    kit[take, 0, :, 1] = person[:, None] * 35
    return t, Features(np.eye(6), index), kit, static_registration(t)


@pytest.mark.parametrize('change', [True, False])
def test_same_frame_team_direction_corrects_halves_and_recovers_short_keeper(venue, change):
    rows, f, k, r = _match(change)
    out, log = resolve_goalkeepers(rows, venue, f, k, r, [])
    assert out.drop('role', 'team').equals(rows.drop('role', 'team'))
    assert set(out.filter(pl.col('track_id') >= 10)['role']) == {'goalkeeper'}
    assert set(out.filter(pl.col('track_id') >= 10)['team']) == {'A'}
    assert {e['change_s'] for e in log} == {180 if change else None}
    assert [e['track_id'] for e in log if e['reason'] == 'repeated_keeper'] == [12]
    assert sum(e['changed'] for e in log) == (7 if change else 1)
    json.dumps(log, allow_nan=False)
    again, events = resolve_goalkeepers(rows.reverse(), venue, f, k, r.reverse(), [])
    assert again.reverse().equals(out) and events == log


@pytest.mark.parametrize('bad', ['reid', 'kit', 'occluded', 'camera', 'alias', 'no_votes', 'raw'])
def test_new_role_needs_independent_clean_evidence(venue, bad):
    t, f, k, r = _match()
    idx = t['track_id'] == 12
    locked = []
    if bad == 'reid':
        f.index[t.filter(idx)['_sample'].to_numpy()] = -1
    elif bad == 'kit':
        k[t.filter(idx)['_sample'].to_numpy()] = 0
    elif bad == 'occluded':
        t = t.with_columns(visibility=pl.when(idx).then(pl.lit('occluded')).otherwise(pl.col('visibility')))
    elif bad == 'camera':
        r = r.with_columns(status=pl.lit('weak'))
    elif bad == 'alias':
        locked = [dict(reason='edit', root=11, tracks=[11, 12])]
    elif bad == 'no_votes':
        t = t.filter(pl.col('team') != 'B')
    elif bad == 'raw':
        t = t.with_columns(raw_track_id=pl.lit(1))
    out, _ = resolve_goalkeepers(t, venue, f, k, r, locked)
    assert out.filter(pl.col('track_id') == 12).equals(t.filter(pl.col('track_id') == 12))


def test_simultaneous_or_shared_keeper_crops_cannot_supply_two_votes():
    a = _Path(1, 'A', 'player', 0, 8, {1}, 'A', 'L', 8, 1, 1, 8, 7, 0, 100, 30, np.zeros(SHAPE), np.array([1.0, 0.0]))
    b = replace(a, id=2, start=10, end=16, source={2})
    c = replace(b, id=3, source={3})
    d = replace(b, id=4, start=18, end=24)
    goals, _ = _Gallery([a, b, c, d]).evidence(a)
    assert [e['track'] for e in goals] == [2]
    assert _Ends('A', 20).team(False, 19, 21) is None


def _migration(cases):
    observations = []
    decisions = {}
    for i, (before, after, start, stop) in enumerate(cases, 1):
        observations.extend((i, frame, before, 'goalkeeper') for frame in range(start, stop))
        decisions[i] = dict(
            track_id=i,
            original_role='goalkeeper',
            original_team=before,
            team=after,
            role='goalkeeper',
            defense=after,
            reason='defended_end' if before != after else 'uncertain_end',
        )
    rows = pl.DataFrame(observations, schema=['track_id', 'frame_id', 'team', 'role'], orient='row')
    _exclusive(rows, decisions)
    return [e['team'] for e in decisions.values()]


def test_simultaneous_exchange_is_atomic_and_rejections_cascade():
    assert _migration([('A', 'B', 0, 20), ('B', 'A', 0, 20)]) == ['B', 'A']
    # The first rollback occupies B again, invalidating the second transfer.
    assert _migration([('A', 'A', 0, 10), ('B', 'A', 5, 20), ('A', 'B', 15, 30)]) == ['A', 'B', 'A']


def test_rolled_back_team_change_cannot_displace_the_only_keeper():
    rows = pl.DataFrame(
        [
            (i, f, team, 'goalkeeper')
            for i, team, first, stop in [(1, 'A', 1, 6), (2, 'B', 1, 11), (3, 'A', 6, 11)]
            for f in range(first, stop)
        ],
        schema=['track_id', 'frame_id', 'team', 'role'],
        orient='row',
    )
    decisions = {
        i: dict(
            track_id=i,
            original_team=team,
            team='A',
            defense='A',
            role='goalkeeper',
            original_role='goalkeeper',
            reason='insufficient_evidence' if i == 1 else 'defended_end',
            front_share=0.9,
        )
        for i, team in ((1, 'A'), (2, 'B'), (3, 'A'))
    }
    _exclusive(rows, decisions)
    assert decisions[1]['role'] == 'goalkeeper'
    assert decisions[2]['team'] == 'B'


@pytest.mark.parametrize('bad', ['repeated', 'foreign', 'missing', 'partial', 'labelled'])
def test_duplicate_exclusion_never_cuts_a_live_track(bad):
    t = pl.DataFrame(
        {
            'track_id': [1, 1, 2],
            'frame_id': [30, 31, 31],
            'team': [None, None, 'A'],
            'role': ['unknown', 'unknown', 'player'],
        }
    )
    good = [[1, 30], [1, 31]]
    assert exclude_duplicates(t, good).equals(t.tail(1))
    cases = {
        'repeated': good[:1] * 2,
        'foreign': [[9, 31]],
        'missing': [[1, 32], [1, 31]],
        'partial': good[:1],
        'labelled': [[2, 31]],
    }
    with pytest.raises(ValueError, match='duplicate'):
        exclude_duplicates(t, cases[bad])


@pytest.mark.parametrize(
    'frames,count,allowed', [(40, 5, False), (40, 6, True), (24, 6, True), (23, 8, False), (40, 9, True)]
)
def test_brief_keeper_can_query_but_not_vote(venue, frames, count, allowed):
    t, f, k, r = _match()
    idx = t['track_id'] == 12
    t = t.filter(~idx | (pl.col('frame_id') < 1500 + frames))
    f.index[t.filter(pl.col('track_id') == 12)['_sample'].to_numpy()[count:]] = -1
    out, log = resolve_goalkeepers(t, venue, f, k, r, [])
    assert out.filter(pl.col('track_id') == 12)['role'].unique().to_list() == (
        ['goalkeeper'] if allowed else ['player']
    )
    assert all(v['track'] != 12 for e in log for v in e['keepers'])
    assert any(e['reason'] == 'brief_keeper' for e in log) == allowed


def test_goal_lingers_do_not_override_repeated_keeper():
    rows = pl.DataFrame(
        {'track_id': [1, 1, 1, 2, 2], 'frame_id': [4, 5, 6, 5, 6], 'role': ['player'] * 5, 'team': ['A'] * 5}
    )
    decisions = {
        i: dict(
            track_id=i,
            original_role='player',
            original_team='A',
            role='goalkeeper',
            team='B',
            reason=kind,
            core_s=seconds,
            front_share=1.0,
        )
        for i, kind, seconds in [(1, 'line_keeper', 12), (2, 'repeated_keeper', 3)]
    }
    _exclusive(rows, decisions)
    assert decisions[2]['role'] == 'goalkeeper'
    assert (decisions[1]['role'], decisions[1]['team'], decisions[1]['reason']) == ('player', 'A', 'occupied_goal')


def test_mixed_ends_need_two_independent_field_votes():
    from aifootball.perception.keeper_roles import _decide, _endpoints

    n = 100
    kit = np.zeros((n, *SHAPE), np.float32)
    kit[60:] = 55
    bank = Features(np.eye(2), np.arange(n) // 60)
    ends = _endpoints(np.arange(n) * 0.04, np.arange(n), kit, bank)
    assert len(ends) == 2
    keeper = _Path(1, 'A', 'player', 0, 8, {1}, 'A', 'L', 8, 1, 1, 8, 7, 0, 100, 30, *ends[0], endpoints=ends)
    a = replace(keeper, id=2, start=10, end=18, source={2}, endpoints=())
    b = replace(a, id=3, start=20, end=28, source={3})
    field = replace(
        a,
        id=4,
        start=30,
        end=38,
        source={4},
        core_s=0,
        front=0,
        zone=0,
        line_s=0,
        midfield=1,
        kit=ends[1][0],
        embedding=ends[1][1],
    )
    other = replace(field, id=5, source={5})
    gallery = [keeper, a, b, field]
    assert _decide(_Ends('A'), gallery, [])[1]['role'] == 'goalkeeper'
    decision = _decide(_Ends('A'), [*gallery, other], [])[1]
    assert decision['reason'] == 'mixed_endpoints'
    assert decision['role'] == 'player'
    left, right = decision['endpoint_margins']
    assert left > 0 > right
    kit[60:, 1] = 0
    assert _endpoints(np.arange(n) * 0.04, np.arange(n), kit, bank) == ()
