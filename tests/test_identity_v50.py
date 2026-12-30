"""Automatic role recovery and atomic repair of two contaminated paths."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_handoff import repair_keeper_paths
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def _owner(i):
    return pl.col('track_id') == i


def _contact():
    # The field player already has a separate track for the two frames
    # immediately after the switch. Two subsequent views cover the keeper.
    rows = frame(part(1, 0, 20, 20), part(1, 20, 60, 45), part(2, 0, 22, 45), part(3, 27, 40, 20), part(4, 44, 62, 20))
    ids = rows['track_id'].to_numpy()
    f = rows['frame_id'].to_numpy()
    dup = (ids == 1) & (f >= 20) & (f < 22)
    keeper = ((ids == 1) & (f < 20)) | (ids >= 3)
    rows = rows.with_columns(
        role=pl.Series(np.where(dup, 'unknown', np.where(keeper, 'goalkeeper', 'player'))),
        team=pl.when(pl.Series(dup)).then(None).otherwise('team'),
        visibility=pl.when(pl.Series(dup)).then(pl.lit('occluded')).otherwise('visibility'),
    )
    features, kit = appearance(rows, keeper.astype(int))
    context = [
        dict(
            track_id=i,
            team='A',
            reason='contact_return',
            changed=True,
            observations=int((ids == i).sum()),
            evidence=dict(previous=1, field_track=2, cut_frame=20, prior_cosine=0.98),
        )
        for i in [3, 4]
    ]
    return rows, features, kit, context


def test_handoff_preserves_every_detection_and_both_physical_owners(court):
    rows, f, k, events = _contact()
    out, log = repair_keeper_paths(rows, court, f, k, reg(), [], [], events)
    assert_intact(rows, out)
    assert len(log) == 1 and log[0]['reason'] == 'accepted'
    json.dumps(log, allow_nan=False)
    assert [a['frames'] for a in log[0]['edges']] == [[19, 27], [39, 44], [21, 22]]
    assert log[0]['ignored'] == [[5, 20], [5, 21]]
    assert out.filter(_owner(5)).select('role', 'team').unique().rows() == [('unknown', None)]
    live = exclude_duplicates(out, log[0]['ignored'])
    assert live.filter(_owner(2))['frame_id'].to_list() == list(range(60))
    assert live.filter(_owner(1))['frame_id'].to_list() == [*range(20), *range(27, 40), *range(44, 62)]
    assert live.select('track_id', 'role').unique().sort('track_id').rows() == [(1, 'goalkeeper'), (2, 'player')]
    state = project_tracks(live, court, exclusive_keepers=True)
    assert state.filter(pl.col('interpolated'))['frame_id'].to_list() == [*range(20, 27), *range(40, 44)]
    assert not audit_steps(state, 10).jumps
    rev, again = repair_keeper_paths(rows.reverse(), court, f, k, reg().reverse(), [], [], events[::-1])
    assert rev.reverse().equals(out) and again == log
    assert repair_keeper_paths(out, court, f, k, reg(), [], [], events)[0].equals(out)


@pytest.mark.parametrize(
    'bad',
    [
        'missing',
        'team',
        'not_duplicate',
        'too_far',
        'join',
        'camera',
        'bench',
        'motion',
        'contact',
        'one_return',
        'dirty',
        'foreign',
        'overlap',
        'occupied',
        'wrong_clock',
        'projection',
    ],
)
def test_all_or_nothing(court, bad):
    t, f, k, context = _contact()
    motion = []
    contacts = []
    camera = reg()
    if bad == 'missing':
        t = t.filter(~_owner(3))
    if bad == 'team':
        t = t.with_columns(team=pl.when(_owner(2)).then(pl.lit('B')).otherwise('team'))
    if bad == 'not_duplicate':
        t = t.with_columns(x1=pl.when(_owner(2)).then(54.0).otherwise('x1'))
    if bad == 'too_far':
        t = t.with_columns(foot_x=pl.when(_owner(4)).then(150.0).otherwise('foot_x'))
    if bad == 'join':
        t = t.with_columns(foot_x=pl.when(_owner(1) & (pl.col('frame_id') == 22)).then(100.0).otherwise('foot_x'))
    if bad == 'camera':
        camera = reg(weak=[24])
    if bad == 'bench':
        court = replace(court, bench=(1, 3, 10))
    if bad == 'motion':
        motion = [dict(root=2, reason='accepted', edges=[])]
    if bad == 'contact':
        contacts = [dict(tracks=[4], reason='accepted')]
    if bad == 'one_return':
        context = context[:1]
    if bad == 'dirty':
        t = t.with_columns(visibility=pl.when(_owner(3)).then(pl.lit('occluded')).otherwise('visibility'))
    if bad == 'foreign':
        k[t.filter(_owner(3))['_sample'].to_numpy()] += 70
    if bad == 'overlap':
        t = t.with_columns(frame_id=pl.when(_owner(4)).then(pl.col('frame_id') - 6).otherwise('frame_id'))
    if bad == 'occupied':
        other = t.filter(_owner(1) & (pl.col('frame_id') == 24)).with_columns(
            track_id=pl.lit(8, dtype=pl.Int32), role=pl.lit('goalkeeper')
        )
        t = pl.concat([t, other])
    if bad == 'wrong_clock':
        t = t.with_columns(ts=pl.when(_owner(2)).then(pl.col('ts') + 0.01).otherwise('ts'))
    if bad == 'projection':
        t = t.with_columns(foot_x=pl.when(_owner(1) & (pl.col('frame_id') > 38)).then(300.0).otherwise('foot_x'))
    out, log = repair_keeper_paths(t, court, f, k, camera, motion, contacts, context)
    assert out.equals(t) and not any(e['reason'] == 'accepted' for e in log)
    assert all(not e['ignored'] for e in log)


def _tail():
    t = frame(part(1, 0, 20, 40), part(1, 24, 27, 40), part(2, 27, 32, 40))
    tail = _owner(1) & (pl.col('frame_id') >= 24)
    t = t.with_columns(
        role=pl.when(tail).then(pl.lit('player')).when(_owner(2)).then(pl.lit('unknown')).otherwise('role'),
        team=pl.when(tail).then(pl.lit('B')).when(_owner(2)).then(None).otherwise('team'),
        visibility=pl.when(tail).then(pl.lit('occluded')).otherwise('visibility'),
        split_reason=pl.when(pl.col('frame_id') == 27).then(pl.lit('jump')).otherwise('split_reason'),
        raw_track_id=pl.lit(1, dtype=pl.Int32),
    )
    f, k = appearance(t, np.ones(len(t), int))
    k[t.filter(tail)['_sample'].to_numpy()] = np.nan
    f.index[t.filter(tail)['_sample'].to_numpy()] = -1
    return t, f, k, [dict(track_id=1, changed=True, team='A', reason='distinct_kit')]


@pytest.mark.parametrize('bad', ['none', 'foreign', 'other_raw', 'no_vector', 'dirty', 'no_registration', 'conflict'])
def test_labels_do_not_bridge_a_physical_split(court, bad):
    t, f, k, events = _tail()
    camera = reg()
    if bad == 'foreign':
        k[t.filter(_owner(2))['_sample'].to_numpy()] += 30
    if bad == 'other_raw':
        t = t.with_columns(raw_track_id=pl.col('track_id'))
    if bad == 'no_vector':
        f.index[t.filter(_owner(2))['_sample'].to_numpy()] = -1
    if bad == 'dirty':
        t = t.with_columns(visibility=pl.when(_owner(2)).then(pl.lit('occluded')).otherwise('visibility'))
    if bad == 'no_registration':
        camera = reg(weak=[29])
    if bad == 'conflict':
        rival = t.filter(_owner(2)).with_columns(
            track_id=pl.lit(9, dtype=pl.Int32),
            raw_track_id=pl.lit(9, dtype=pl.Int32),
            team=pl.lit('A'),
            role=pl.lit('goalkeeper'),
        )
        t = pl.concat([t, rival])
    out, log = repair_keeper_paths(t, court, f, k, camera, [], [], events)
    assert t.drop('role', 'team').equals(out.drop('role', 'team'))
    assert out.filter(_owner(1)).select('role', 'team').unique().rows() == [('goalkeeper', 'A')]
    assert set(out.filter(_owner(2))['role']) == ({'goalkeeper'} if bad == 'none' else {'unknown'})
    assert sum(e['observations'] for e in log) == (8 if bad == 'none' else 3)
    json.dumps(log, allow_nan=False)


@pytest.mark.parametrize('bad', ['occluder', 'occupied', 'camera', 'jump', 'raw', 'weak', 'clean_field'])
def test_unsupported_tail_cannot_start_a_chain(court, bad):
    t, f, k, events = _tail()
    camera = reg()
    if bad in ('occluder', 'occupied'):
        row = t.filter(pl.col('frame_id') == 26).with_columns(
            track_id=pl.lit(8, dtype=pl.Int32),
            raw_track_id=pl.lit(8, dtype=pl.Int32),
            role=pl.lit('goalkeeper' if bad == 'occupied' else 'player'),
            team=pl.lit('A'),
        )
        t = pl.concat([t, row])
    if bad == 'camera':
        camera = reg(weak=[23])
    if bad == 'jump':
        t = t.with_columns(foot_x=pl.when(pl.col('frame_id') == 24).then(200.0).otherwise('foot_x'))
    if bad == 'raw':
        t = t.with_columns(raw_track_id=pl.when(pl.col('frame_id') == 26).then(99).otherwise('raw_track_id'))
    if bad == 'weak':
        t = t.with_columns(visibility=pl.lit('occluded'))
    if bad == 'clean_field':
        t = t.with_columns(visibility=pl.lit('clean'))
    out, log = repair_keeper_paths(t, court, f, k, camera, [], [], events)
    assert out.equals(t) and not any(e['reason'] == 'accepted' for e in log)


def test_exchange_stops_at_foreground_and_never_resumes(court):
    # The first three boxes retain the upper body, then another player
    # crosses. The keeper resumes on a different raw track.
    t = frame(part(1, 0, 30, 40), part(3, 23, 25, 40))
    num = pl.col('frame_id')
    hidden = _owner(1) & num.is_between(20, 25)
    t = t.with_columns(
        role=pl.when(hidden).then(pl.lit('player')).otherwise('role'),
        visibility=pl.when(hidden).then(pl.lit('occluded')).otherwise('visibility'),
        raw_track_id=pl.when(num >= 26).then(5).otherwise('raw_track_id'),
    )
    f, k = appearance(t, np.ones(len(t), int))
    ctx = [dict(track_id=1, team='A', reason='distinct_kit', changed=True)]
    q, log = repair_keeper_paths(t, court, f, k, reg(), [], [], ctx)
    assert q.filter(hidden)['role'].to_list() == ['goalkeeper'] * 3 + ['player'] * 3
    assert (log[0]['stop'], log[0]['first'], log[0]['last']) == ('foreground', 20, 22)
    assert q.drop('role').equals(t.drop('role'))


@pytest.mark.parametrize('bad', ['none', 'midfield', 'intervening', 'cut'])
def test_weak_pan_requires_an_empty_gap_and_a_clipped_exit(court, bad):
    x = 200 if bad == 'midfield' else 11
    t = frame(part(1, 0, 10, x), part(1, 18, 19, x))
    tail = pl.col('frame_id') == 18
    t = t.with_columns(
        role=pl.when(tail).then(pl.lit('player')).otherwise('role'),
        visibility=pl.when(tail).then(pl.lit('occluded')).otherwise('visibility'),
        x1=pl.when(tail).then(pl.col('x1') - 16).otherwise('x1'),
        x2=pl.when(tail).then(pl.col('x2') - 16).otherwise('x2'),
    )
    # The pan brings the last box to the left edge.
    t = t.with_columns(x1=pl.col('x1') + 16, x2=pl.col('x2') + 16)
    if bad == 'intervening':
        rival = t.head(1).with_columns(
            track_id=pl.lit(7, dtype=pl.Int32), frame_id=pl.lit(13, dtype=pl.Int32), ts=pl.lit(0.52)
        )
        t = pl.concat([t, rival])
    f, k = appearance(t, np.ones(len(t), int))
    ctx = [dict(track_id=1, team='A', reason='sustained_presence', changed=True)]
    out, log = repair_keeper_paths(t, court, f, k, reg(weak=range(10, 18), pan=bad != 'cut'), [], [], ctx)
    assert (out.filter(tail)['role'][0] == 'goalkeeper') == (bad == 'none')
    if bad == 'none':
        assert log[0]['weak'] == 8
