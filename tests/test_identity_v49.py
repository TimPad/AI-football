"""Synthetic keeper context. No match IDs or video fixtures."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_context import resolve_keeper_context
from test_identity_v47 import _scene


def _track(i):
    return pl.col('track_id') == i


def _run(scene, venue, motion=(), roles=()):
    rows, f, k, r = scene
    out, events = resolve_keeper_context(rows, venue, f, k, r, motion, roles)
    assert rows.drop('role', 'team').equals(out.drop('role', 'team'))
    assert not out.filter(pl.col('role') == 'goalkeeper').select('team', 'frame_id').is_duplicated().any()
    assert (
        sum(i['observations'] for e in events for i in e['intervals'])
        == (~out['role'].eq_missing(rows['role']) | ~out['team'].eq_missing(rows['team'])).sum()
    )
    json.dumps(events, allow_nan=False)
    return out, events


def test_frozen_vote_preserves_owner_and_order(venue):
    t, f, k, r = _scene()
    rival = t.filter(_track(402) & pl.col('frame_id').is_between(1560, 1599)).with_columns(
        track_id=pl.lit(930, dtype=pl.Int64), role=pl.lit('goalkeeper'), team=pl.lit('A')
    )
    t = pl.concat([t, rival])
    out, log = _run((t, f, k, r), venue)
    assert out.filter(_track(930)).equals(rival)
    event = next(e for e in log if e['track_id'] == 402)
    assert event['observations'] == 120 and event['occupied'] == 40 and event['conflicts'] == [930]
    assert event['reason'] == 'distinct_kit' and 402 not in event['evidence']['references']
    assert [i['action'] for i in event['intervals']] == ['assign', 'assign', 'duplicate']
    assert set(out.filter(_track(402) & pl.col('frame_id').is_between(1560, 1599))['role']) == {'unknown'}
    reverse, again = _run((t.reverse(), f, k, r.reverse()), venue)
    assert out.equals(reverse.reverse()) and log == again
    assert _run((out, f, k, r), venue)[0].equals(out)


@pytest.mark.parametrize('bad', ['reserved', 'mixed', 'partial', 'dirty', 'invalid', 'wrong_end', 'no_reid'])
def test_fails_closed(venue, bad):
    t, f, k, r = _scene()
    motion = roles = []
    if bad == 'reserved':
        motion = [dict(root=999, tracks=[402], reason='edit')]
    if bad == 'mixed':
        roles = [dict(track_id=402, reason='mixed_endpoints')]
    if bad == 'partial':
        t = t.with_columns(
            role=pl.when(_track(402) & (pl.col('frame_id') == 1501)).then(pl.lit('unknown')).otherwise('role')
        )
    if bad == 'dirty':
        t = t.with_columns(visibility=pl.when(_track(402)).then(pl.lit('occluded')).otherwise('visibility'))
    if bad == 'invalid':
        r = r.with_columns(status=pl.lit('failed'))
    if bad == 'wrong_end':
        t = t.with_columns(foot_x=pl.when(_track(402)).then(390).otherwise('foot_x'))
    if bad == 'no_reid':
        f.index[t.filter(_track(402))['_sample'].to_numpy()] = -1
    out, _ = _run((t, f, k, r), venue, motion, roles)
    assert out.filter(_track(402)).equals(t.filter(_track(402)))


def test_no_calibration_or_features(venue):
    t, f, k, r = _scene()
    for args in [(replace(venue, H=None), f, k, r), (venue, None, k, r), (venue, f, None, r), (venue, f, k, None)]:
        out, log = resolve_keeper_context(t, *args, [], [])
        assert not log and out.equals(t)


def _jump():
    t, f, k, r = _scene()
    # Keeper sits at x=1 m. A departing field player takes over its box.
    # A two-frame duplicate at the jump is followed by two separate
    # detections of the seated keeper at its previous position.
    frame = pl.col('frame_id')
    pieces = []
    for i, low, high in [(850, 864, 883), (851, 886, 909)]:
        pieces.append(
            t.filter(_track(401) & frame.is_between(low, high)).with_columns(
                track_id=pl.lit(i, dtype=pl.Int64),
                raw_track_id=pl.lit(i, dtype=pl.Int64),
                role=pl.lit('player'),
                team=pl.lit('B'),
            )
        )
    t = t.filter(~(_track(101) & (frame > 861)))
    jump = (_track(401) | _track(101)) & (frame >= 860)
    t = t.with_columns(
        x1=pl.when(jump).then(100).otherwise('x1'),
        x2=pl.when(jump).then(145).otherwise('x2'),
        y2=pl.when(jump).then(160.0).otherwise('y2'),
        foot_x=pl.when(jump).then(120).otherwise('foot_x'),
        visibility=pl.when(_track(401) & frame.is_between(859, 862)).then(pl.lit('occluded')).otherwise('visibility'),
    )
    return pl.concat([t, *pieces]), f, k, r


def test_contact_moves_only_roles_and_removes_false_coverage(venue):
    t, f, k, r = _jump()
    out, log = _run((t, f, k, r), venue)
    assert [e['track_id'] for e in log if e['reason'] == 'contact_return'] == [850, 851]
    after = out.filter(_track(401))
    assert after['role'].to_list() == ['goalkeeper'] * 110 + ['unknown'] * 2 + ['player'] * 48
    assert after['team'].to_list() == ['A'] * 110 + [None] * 2 + ['A'] * 48
    for i in (850, 851):
        assert out.filter(_track(i)).select('role', 'team').unique().rows() == [('goalkeeper', 'A')]
    assert out.filter(
        (pl.col('frame_id') == 860) & (pl.col('role') == 'goalkeeper') & (pl.col('team') == 'A')
    ).is_empty()


@pytest.mark.parametrize('bad', ['one_view', 'no_duplicate', 'moving', 'protected', 'overlap', 'contrary'])
def test_jump_alone_cannot_displace_keeper(venue, bad):
    t, f, k, r = _jump()
    motion = []
    if bad == 'one_view':
        t = t.filter(~_track(850))
    if bad == 'no_duplicate':
        t = t.filter(~(_track(101) & (pl.col('frame_id') == 860)))
    if bad == 'moving':
        t = t.with_columns(foot_x=pl.when(_track(850)).then(50).otherwise('foot_x'))
    if bad == 'protected':
        motion = [dict(root=401, reason='motion_conflict')]
    if bad == 'overlap':
        t = t.with_columns(ts=pl.when(_track(851)).then(pl.col('ts') - 0.3).otherwise('ts'))
    if bad == 'contrary':
        f.index[t.filter(_track(851))['_sample'].to_numpy()] = 1
    out, log = _run((t, f, k, r), venue, motion)
    assert not any(e['reason'] == 'contact_return' for e in log)
    assert out.filter(_track(401)).equals(t.filter(_track(401)))


def test_occlusion_is_never_an_appearance_reference(venue):
    t, f, k, r = _scene()
    frame = pl.col('frame_id')
    center = _track(402) & frame.is_between(1541, 1551)
    t = t.with_columns(
        role=pl.when(center).then(pl.lit('unknown')).when(_track(402)).then(pl.lit('goalkeeper')).otherwise('role'),
        team=pl.when(center).then(None).when(_track(402)).then(pl.lit('A')).otherwise('team'),
        visibility=pl.when(center).then(pl.lit('occluded')).otherwise('visibility'),
        track_id=pl.when(center).then(840).when(_track(402) & (frame > 1551)).then(841).otherwise('track_id'),
    )
    corrupt = t.filter(_track(840))['_sample'].to_numpy()
    k[corrupt] = np.nan
    f.index[corrupt] = -1
    out, log = _run((t, f, k, r), venue)
    assert out.filter(_track(840)).select('team', 'role').unique().rows() == [('A', 'goalkeeper')]
    assert next(e for e in log if e['track_id'] == 840)['reason'] == 'bracketed_goal'
    t = t.filter(~_track(841))
    out, _ = _run((t, f, k, r), venue)
    assert out.filter(_track(840)).equals(t.filter(_track(840)))


def test_unseen_island_needs_same_raw_support_and_stable_feet(venue):
    t, f, k, r = _scene()
    frame = pl.col('frame_id')
    island = _track(402) & frame.is_between(1560, 1565)
    t = t.filter(~(_track(402) & (frame.is_between(1556, 1559) | frame.is_between(1566, 1569))))
    t = t.with_columns(visibility=pl.when(island).then(pl.lit('occluded')).otherwise('visibility'))
    for changed, expected in [
        (t, 'goalkeeper'),
        (t.with_columns(raw_track_id=pl.when(island).then(3030).otherwise('raw_track_id')), 'player'),
        (t.with_columns(foot_x=pl.when(island).then(30).otherwise('foot_x')), 'player'),
    ]:
        out, _ = _run((changed, f, k, r), venue)
        assert set(out.filter(island)['role']) == {expected}
        assert set(out.filter(_track(402) & ~island)['role']) == {'goalkeeper'}


def test_occluded_raw_handoff_stops_at_first_displacement(venue):
    t, f, k, r = _scene()
    frame = pl.col('frame_id')
    hidden = _track(402) & frame.is_between(1560, 1575)
    t = t.with_columns(
        visibility=pl.when(hidden).then(pl.lit('occluded')).otherwise('visibility'),
        foot_x=pl.when(hidden & (frame == 1570)).then(25).otherwise('foot_x'),
        raw_track_id=pl.when(_track(402) & (frame > 1575)).then(3030).otherwise('raw_track_id'),
    )
    out, _ = _run((t, f, k, r), venue)
    assert out.filter(hidden)['role'].to_list() == ['goalkeeper'] * 10 + ['player'] * 6
    assert set(out.filter(_track(402) & ~hidden)['role']) == {'goalkeeper'}


def test_person_in_front_is_not_a_nested_duplicate(venue):
    t, f, k, r = _scene()
    collision = _track(402) & pl.col('frame_id').is_between(1560, 1561)
    gk = t.filter(collision).with_columns(
        track_id=pl.lit(930, dtype=pl.Int64), y1=pl.lit(0.0), role=pl.lit('goalkeeper'), team=pl.lit('A')
    )
    out, _ = _run((pl.concat([t, gk]), f, k, r), venue)
    assert out.filter(collision).equals(t.filter(collision))
    assert set(out.filter(_track(402) & ~collision)['role']) == {'goalkeeper'}
