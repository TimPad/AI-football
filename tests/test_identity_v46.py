"""Frozen V46 evidence, exclusive roles and unchanged trajectory ownership."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import Features
from aifootball.perception.camera_motion import static_registration
from aifootball.perception.keeper_recovery import _Interval, _schedule, recover_keepers
from aifootball.perception.kit_samples import SHAPE


def _match():
    # Three shirt types plus a fourth for the far keeper. A goalkeeper
    # frequently comes up to midfield and is initially classified as B.
    rows = []
    for period in range(12):
        flip = period >= 6
        for frame in range(period * 750, period * 750 + 160):
            for position, (team, x) in enumerate(
                [('A', 130), ('A', 150), ('B', 250), ('B', 270), ('A', 10), ('B', 390)]
            ):
                tid = position * 100 + period
                keeper = position >= 4 and tid not in (402, 409)
                if tid in (402, 409):
                    x, team = 105, 'B'
                rows.append(
                    (
                        frame,
                        frame / 25,
                        tid,
                        tid,
                        team,
                        'goalkeeper' if keeper else 'player',
                        400 - x if flip else x,
                        100,
                        True,
                        'clean',
                        5,
                        45,
                    )
                )
    rows = pl.DataFrame(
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
            'x1',
            'x2',
        ],
        orient='row',
    ).with_row_index('_sample')
    rows = rows.with_columns(_sample=pl.col('_sample') * 2 + 1)
    n = 2 * len(rows)
    ix = rows['_sample'].to_numpy()
    person = np.array([0, 0, 1, 1, 2, 3])[rows['track_id'].to_numpy() // 100]
    index = np.full(n, -1)
    index[ix] = person
    kit = np.full((n, *SHAPE), 128, np.float32)
    kit[ix, 0, :, 1] = np.array([105, 150, 185, 65])[person, None]
    return rows, Features(np.eye(4), index), kit, static_registration(rows)


def _events(log):
    return {e['track_id']: e for e in log}


def test_both_halves_frozen_gallery_and_no_identity_changes(venue):
    t, f, k, r = _match()
    out, log = recover_keepers(t, venue, f, k, r, [], [])
    assert out.drop('role', 'team').equals(t.drop('role', 'team'))
    assert {e['track_id'] for e in log if e['changed']} == {402, 409}
    for i in (402, 409):
        event = _events(log)[i]
        assert event['defense'] == event['team'] == 'A' and event['original_team'] == 'B'
        assert event['last_share'] == 1 and event['zone_share'] == 0
        assert set(out.filter(pl.col('track_id') == i)['role']) == {'goalkeeper'}
        assert not {402, 409}.intersection(v['track'] for group in event['votes'].values() for v in group)
    json.dumps(log, allow_nan=False)
    again, events = recover_keepers(t.reverse(), venue, f, k, r.reverse(), [], [])
    assert again.reverse().equals(out) and events == log


@pytest.mark.parametrize(
    'bad',
    [
        'shared_raw',
        'missing_side',
        'weak_camera',
        'one_embedding',
        'occluded',
        'field',
        'mixed',
        'unknown',
        'half',
        'clipped',
        'no_support',
        'keeper',
        'kit',
        'reid',
    ],
)
def test_evidence_vetoes_and_locked_labels(venue, bad):
    t, f, k, r = _match()
    row = pl.col('track_id') == 402
    keys = t.filter(row)['_sample'].to_numpy()
    previous = []
    if bad == 'shared_raw':
        t = t.with_columns(raw_track_id=pl.lit(2))
    if bad == 'missing_side':
        t = t.filter(pl.col('track_id') < 500)
    if bad == 'weak_camera':
        r = r.with_columns(status=pl.lit('weak'))
    if bad == 'one_embedding':
        f.index[keys[1:]] = -1
    if bad == 'occluded':
        t = t.with_columns(visibility=pl.when(row).then(pl.lit('occluded')).otherwise('visibility'))
    if bad == 'field':
        k[keys, 0, :, 1] = 105
    if bad in ('mixed', 'keeper'):
        previous = [
            dict(
                track_id=402,
                original_role='player' if bad == 'mixed' else 'goalkeeper',
                reason='mixed_endpoints' if bad == 'mixed' else 'outfield_evidence',
            )
        ]
    if bad == 'unknown':
        t = t.with_columns(role=pl.when(row).then(pl.lit('unknown')).otherwise('role'))
    if bad == 'half':
        t = t.with_columns(foot_x=pl.when(row).then(360).otherwise('foot_x'))
    if bad == 'clipped':
        venue = replace(venue, frame_width=400, frame_height=200)
        t = t.with_columns(x1=pl.lit(0))
    if bad == 'no_support':
        t = t.filter(~pl.col('track_id').is_in([2, 102]))
    if bad == 'kit':
        k = None
    if bad == 'reid':
        f = None
    out, _ = recover_keepers(t, venue, f, k, r, [], previous)
    assert out.filter(row).equals(t.filter(row))


@pytest.mark.parametrize('mode', ['both', 'mixed', 'absent', 'protected', 'occupied'])
def test_edit_roles_are_atomic_even_when_part_is_absent_or_occluded(venue, mode):
    t, f, k, r = _match()
    q = pl.col('track_id').is_in([402, 403])
    t = t.with_columns(
        foot_x=pl.when(q).then(10).otherwise('foot_x'),
        role=pl.when(q).then(pl.lit('player')).otherwise('role'),
        team=pl.when(q).then(pl.lit('A')).otherwise('team'),
    )
    pair = dict(root=402, edges=[dict(source=402, target=403)], reason='edit')
    if mode == 'mixed':
        k[t.filter(pl.col('track_id') == 403)['_sample'].to_numpy(), 0, :, 1] = 105
    if mode == 'absent':
        t = t.filter(pl.col('track_id') != 403)
    if mode == 'protected':
        pair['reason'] = 'speed'
    if mode == 'occupied':
        # No shared detections. The gap between both parts is reserved, too.
        other = (
            t.filter(pl.col('track_id') == 401)
            .head(1)
            .with_columns(track_id=pl.lit(700, dtype=pl.Int64), ts=pl.lit(80.0), frame_id=pl.lit(2000, dtype=pl.Int64))
        )
        t = pl.concat([t, other])
    out, log = recover_keepers(t, venue, f, k, r, [pair], [])
    e = _events(log)
    if mode == 'both':
        assert all(e[i]['changed'] and e[i]['group'] == (402, 403) for i in (402, 403))
        assert set(out.filter(q)['role']) == {'goalkeeper'}
    else:
        assert out.filter(q).equals(t.filter(q))
        assert e[402]['reason'] == ('occupied_goal' if mode == 'occupied' else 'protected_identity')


def test_maximum_total_evidence_ties_and_inclusive_endpoints():
    options = [
        _Interval(1, 7, (1,), 9),
        _Interval(1, 3, (2,), 5),
        _Interval(4, 7, (3,), 5),
        _Interval(7, 8, (4,), 1),
        _Interval(4, 7, (5,), 5),
    ]
    assert _schedule(options) == _schedule(reversed(options)) == {2, 3}
    assert _schedule([]) == set()
