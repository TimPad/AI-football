"""Frame-level occupancy, clean contacts and motion invariants in V47."""

import json

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.metrics import compute_metrics
from aifootball.perception.keeper_intervals import _change_point, refine_keeper_intervals
from aifootball.state.smooth import smooth_tracks
from test_identity_v46 import _match


def _scene():
    rows, f, k, r = _match()
    rows = rows.with_columns(y1=pl.lit(10.0), y2=pl.lit(80.0))
    rows = rows.with_columns(foot_x=pl.when(pl.col('track_id') == 402).then(10).otherwise('foot_x'))
    return rows, f, k, r


def _propose(t, f, k, r, venue, *, locked=False):
    e = dict(track_id=402, proposal='A', reason='occupied_goal', field_margin=40, rival_margin=50)
    motion = [dict(root=402, reason='edit', tracks=[402, 999])] if locked else []
    return refine_keeper_intervals(t, venue, f, k, r, motion, [], [e])


def test_candidate_does_not_replace_incumbent_or_change_identity(venue):
    t, f, k, r = _scene()
    segment = (pl.col('track_id') == 402) & pl.col('frame_id').is_between(1560, 1599)
    rival = t.filter(segment).with_columns(
        track_id=pl.lit(930, dtype=pl.Int64), role=pl.lit('goalkeeper'), team=pl.lit('A')
    )
    t = pl.concat([t, rival])
    out, log = _propose(t, f, k, r, venue)
    assert out.drop('role', 'team').equals(t.drop('role', 'team'))
    assert out.filter(pl.col('track_id') == 930).equals(rival)
    duplicate = out.filter(segment)
    assert set(duplicate['role']) == {'unknown'} and duplicate['team'].null_count() == len(duplicate)
    assigned = out.filter((pl.col('track_id') == 402) & ~segment)
    assert set(assigned['team']) == {'A'} and set(assigned['role']) == {'goalkeeper'}
    event = next(e for e in log if e['track_id'] == 402)
    assert event['conflicts'] == [930]
    assert [(a['first'], a['last'], a['action']) for a in event['intervals']] == [
        (1500, 1559, 'assign'),
        (1600, 1659, 'assign'),
        (1560, 1599, 'abstain'),
    ]
    assert not out.filter(pl.col('role') == 'goalkeeper').select('team', 'frame_id').is_duplicated().any()
    twice, journal = _propose(t.reverse(), f, k, r.reverse(), venue)
    assert twice.reverse().equals(out) and journal == log
    json.dumps(log, allow_nan=False)
    locked, _ = _propose(t, f, k, r, venue, locked=True)
    assert locked.filter(pl.col('track_id') == 402).equals(t.filter(pl.col('track_id') == 402))


@pytest.mark.parametrize('bad', ['separate_raw', 'field', 'hidden'])
def test_blocked_field_role_requires_local_support(venue, bad):
    t, f, k, r = _scene()
    segment = (pl.col('track_id') == 402) & pl.col('frame_id').is_between(1560, 1599)
    rival = t.filter(segment).with_columns(
        track_id=pl.lit(930, dtype=pl.Int64), role=pl.lit('goalkeeper'), team=pl.lit('A')
    )
    if bad == 'field':
        keys = t.filter(segment)['_sample'].to_numpy()
        f.index[keys] = 1
        k[keys, 0, :, 1] = 150
    else:
        t = t.with_columns(visibility=pl.when(segment).then(pl.lit('occluded')).otherwise('visibility'))
        if bad == 'separate_raw':
            t = t.with_columns(raw_track_id=pl.when(segment).then(955).otherwise('raw_track_id'))
    out, _ = _propose(pl.concat([t, rival]), f, k, r, venue)
    assert out.filter(pl.col('track_id') == 930).equals(rival)
    if bad == 'hidden':
        assert set(out.filter(segment)['role']) == {'unknown'}
    else:
        assert out.filter(segment).equals(t.filter(segment))


def test_leading_unassigned_team_survives_interval_updates(venue):
    rows, f, k, r = _scene()
    unknown = rows.head(1).with_columns(
        track_id=pl.lit(955, dtype=pl.Int64), role=pl.lit('unknown'), team=pl.lit(None, dtype=pl.String)
    )
    out, journal = _propose(pl.concat([unknown, rows]), f, k, r, venue)
    assert out.head(1).equals(unknown)
    assert any(e['changed'] and e['track_id'] == 402 for e in journal)


@pytest.mark.parametrize(
    'bad', ['missing', 'weak', 'wrong_end', 'occluded', 'few', 'shared', 'no_kit', 'no_registration', 'field', 'none']
)
def test_unknown_short_requires_position_distinct_clean_shirt_and_reference_votes(venue, bad):
    t, f, k, r = _scene()
    q = pl.col('track_id') == 402
    n = 4 if bad == 'few' else 8
    t = t.filter(~q | (pl.col('frame_id') < 1500 + n)).with_columns(
        role=pl.when(q).then(pl.lit('unknown')).otherwise('role'), team=pl.when(q).then(None).otherwise('team')
    )
    keys = t.filter(q)['_sample'].to_numpy()
    f.index[keys[1:]] = -1
    if bad == 'missing':
        f.index[keys[0]] = -1
    if bad == 'weak':
        r = r.with_columns(status=pl.lit('weak'))
    if bad == 'wrong_end':
        t = t.with_columns(foot_x=pl.when(q).then(390).otherwise('foot_x'))
    if bad == 'occluded':
        t = t.with_columns(visibility=pl.when(q).then(pl.lit('occluded')).otherwise('visibility'))
    if bad == 'shared':
        t = t.with_columns(raw_track_id=pl.lit(5))
    if bad == 'no_kit':
        k = None
    if bad == 'no_registration':
        r = None
    if bad == 'field':
        k[keys, 0, :, 1] = 105
    out, events = refine_keeper_intervals(t, venue, f, k, r, [], [], [])
    if bad == 'none':
        assert set(out.filter(q)['role']) == {'goalkeeper'}
        assert set(out.filter(q)['team']) == {'A'}
        assert next(e for e in events if e['track_id'] == 402)['reason'] == 'short_at_goal'
    else:
        assert out.filter(q).equals(t.filter(q))


def test_change_point_and_sparse_features_do_not_leak_the_field_role(venue):
    t, f, k, r = _scene()
    tid = pl.col('track_id') == 402
    prefix = tid & (pl.col('frame_id') < 1560)
    keys = t.filter(prefix)['_sample'].to_numpy()
    f.index[keys] = 1
    k[keys, 0, :, 1] = 150
    t = t.with_columns(foot_x=pl.when(prefix).then(210).otherwise('foot_x'))
    out, events = refine_keeper_intervals(t, venue, f, k, r, [], [], [])
    assert out.filter(prefix).equals(t.filter(prefix))
    assert set(out.filter(tid & ~prefix)['role']) == {'goalkeeper'}
    assert next(e for e in events if e['track_id'] == 402)['reason'] == 'separated_roles'
    assert _change_point(np.ones((7, 3)), np.zeros((7, 2, 3, 3))) is None


def _positions():
    rows = [
        (n, n / 10.0, 11, 'goalkeeper' if n < 6 else 'player', 'A' if n < 6 else 'B', float(n), 2.0)
        for n in (0, 1, 3, 4, 6, 7, 8)
    ]
    rows.append((2, 0.2, 12, 'goalkeeper', 'A', 2.0, 3.0))
    return pl.DataFrame(rows, schema=['frame_id', 'ts', 'track_id', 'role', 'team', 'x_m', 'y_m'], orient='row')


def test_unknown_prefix_does_not_inherit_the_next_team():
    t = (
        _positions()
        .filter(pl.col('track_id') == 11)
        .with_columns(
            team=pl.when(pl.col('frame_id') <= 1).then(None).otherwise('team'),
            role=pl.when(pl.col('frame_id') <= 1).then(pl.lit('unknown')).otherwise('role'),
        )
    )
    state = smooth_tracks(t, exclusive_keepers=True)
    assert state.select('role', 'team').head(4).rows() == [('unknown', None)] * 3 + [('goalkeeper', 'A')]


def test_motion_unchanged_and_measured_keeper_precedes_interpolation():
    t = _positions()
    before = smooth_tracks(t)
    state = smooth_tracks(t, exclusive_keepers=True)
    assert state.drop('team', 'role').equals(before.drop('team', 'role'))
    assert state.filter(pl.col('interpolated')).select('frame_id', 'role', 'team').rows() == [
        (2, 'unknown', None),
        (5, 'unknown', None),
    ]
    assert (
        state.filter(~pl.col('interpolated')).select('frame_id', 'track_id', 'role', 'team').rows()
        == t.sort('frame_id', 'track_id').select('frame_id', 'track_id', 'role', 'team').rows()
    )
    assert not state.filter(pl.col('role') == 'goalkeeper').select('frame_id', 'team').is_duplicated().any()


def test_team_motion_does_not_cross_a_contested_interval():
    state = smooth_tracks(_positions(), exclusive_keepers=True)
    m = compute_metrics(state, 40, 20)
    assert m['tracks']['11']['distance_m'] == 8
    assert m['teams']['A']['observed_s'] == pytest.approx(0.2)
    assert m['teams']['B']['observed_s'] == pytest.approx(0.2)
    assert m['tracks']['11']['role'] == 'goalkeeper'
    assert m['tracks']['11']['team'] == 'A'


@pytest.mark.parametrize('near', [False, True])
def test_terminal_exchange_needs_two_spatially_distinct_people(venue, near):
    t, f, k, r = _scene()
    # Keeper 401 first appears in the preceding period. His automatic ID
    # later follows a field player simultaneously with the keeper candidate.
    other = t.filter((pl.col('track_id') == 102) & (pl.col('frame_id') < 1530)).with_columns(
        track_id=pl.lit(401, dtype=pl.Int64),
        raw_track_id=pl.lit(401, dtype=pl.Int64),
        role=pl.lit('goalkeeper'),
        foot_x=pl.lit(11 if near else 35, dtype=pl.Int64),
    )
    t = pl.concat([t, other])
    out, log = _propose(t, f, k, r, venue)
    event = next(e for e in log if e['track_id'] == 402)
    overlap = out.filter(pl.col('frame_id').is_between(1500, 1529))
    assert set(overlap.filter(pl.col('track_id') == 401)['role']) == {'goalkeeper' if near else 'unknown'}
    assert set(overlap.filter(pl.col('track_id') == 402)['role']) == {'unknown' if near else 'goalkeeper'}
    assert (event['reason'] == 'terminal_exchange') == (not near)
    assert t.filter(pl.col('frame_id') < 1500).equals(out.filter(pl.col('frame_id') < 1500))


@pytest.mark.parametrize('ambiguous', [False, True])
def test_no_clean_crop_requires_a_bracketed_exchange_and_two_anchors(venue, ambiguous):
    t, f, k, r = _scene()
    keeper = pl.col('track_id') == 402
    frame = pl.col('frame_id')
    # A third path is on the keeper before the occlusion and exits on a
    # field player. The hidden glimpse exactly fills the intervening hole.
    switch = t.filter(keeper & ((frame < 1504) | (frame > 1506))).with_columns(
        track_id=pl.lit(960, dtype=pl.Int64), raw_track_id=pl.lit(960, dtype=pl.Int64)
    )
    before = t.filter((pl.col('track_id') == 401) & (frame > 885)).with_columns(
        track_id=pl.lit(960, dtype=pl.Int64),
        raw_track_id=pl.lit(960, dtype=pl.Int64),
        role=pl.lit('player'),
        team=pl.lit('B'),
    )
    glimpse = t.filter(keeper & frame.is_between(1504, 1506)).with_columns(
        track_id=pl.lit(970, dtype=pl.Int64),
        raw_track_id=pl.lit(970, dtype=pl.Int64),
        role=pl.lit('unknown'),
        team=pl.lit(None, dtype=pl.String),
        visibility=pl.lit('occluded'),
    )
    t = t.filter(~(keeper & frame.is_between(1507, 1513))).with_columns(
        role=pl.when(keeper).then(pl.lit('goalkeeper')).otherwise('role'),
        team=pl.when(keeper).then(pl.lit('A')).otherwise('team'),
        foot_x=pl.when(keeper & (frame <= 1506)).then(11 if ambiguous else 20).otherwise('foot_x'),
        visibility=pl.when(keeper & (frame <= 1506)).then(pl.lit('occluded')).otherwise('visibility'),
    )
    t = pl.concat([t, switch, before, glimpse])
    out, log = refine_keeper_intervals(
        t, venue, f, k, r, [], [dict(track_id=960, original_role='player', reason='mixed_endpoints')], []
    )
    assert set(out.filter(pl.col('track_id') == 970)['role']) == {'unknown' if ambiguous else 'goalkeeper'}
    assert set(out.filter(keeper & (frame < 1504))['role']) == {'goalkeeper'}
    assert set(out.filter(keeper & frame.is_between(1504, 1506))['role']) == {'goalkeeper' if ambiguous else 'unknown'}
    if not ambiguous:
        assert next(e for e in log if e['track_id'] == 970)['evidence']['query_clean'] == 0
