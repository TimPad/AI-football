"""A shot, a visible keeper and two short direct flights. No match-specific data."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.keeper_rebound import rebound_saves


def scene(left=False):
    direction = 'left' if left else 'right'
    shot = dict(
        period=1, kind='shot', team='A', direction=direction, start_ms=1000, track_id=1, on_target=False, excluded=False
    )
    times = [1.10, 1.14, 1.18, 1.24, 1.28, 1.32, 1.36]
    xs = [36.4, 36.8, 37.2, 37.6, 37.2, 36.8, 36.4]
    xs = [40 - x if left else x for x in xs]
    xy = 3 if left else 37
    raw = pl.DataFrame(
        [
            dict(frame_id=i, ts=t, cls='ball', x1=x - 0.05, x2=x + 0.05, y1=9.95, y2=10.05, conf=0.9)
            for i, (t, x) in enumerate(zip(times, xs, strict=True))
        ]
    )
    tracks = pl.DataFrame(
        [
            dict(frame_id=i, track_id=2, role='goalkeeper', team='B', x1=xy - 0.8, x2=xy + 0.8, y1=9.0, y2=11.0)
            for i in [2, 3]
        ]
    )
    state = pl.DataFrame([dict(frame_id=i, track_id=2, x_m=xy, y_m=10.0, interpolated=False) for i in [2, 3]])
    registration = pl.DataFrame(
        [dict(frame_id=i, status='ok', **{f'h{j}': v for j, v in enumerate(np.eye(3).flat)}) for i in range(7)]
    )
    index = {
        1: dict(team='A', role='player', intervals=[[0, 2]]),
        2: dict(team='B', role='goalkeeper', intervals=[[0, 2]]),
    }
    return dict(
        ledger=[shot],
        spans=[[0, 2]],
        replays=[],
        index=index,
        raw=raw,
        state=state,
        tracks=tracks,
        registration=registration,
        venue=SimpleNamespace(length_m=40, width_m=20, require_homography=lambda: np.eye(3)),
    )


@pytest.mark.parametrize('left', [False, True])
def test_direct_rebound_is_paired_once_in_either_direction(left):
    o = scene(left)
    o['ledger'].append(dict(period=1, kind='pass', start_ms=1500))
    before = deepcopy(o['ledger'])
    out = rebound_saves(**o)
    assert out[0] == before[0] | dict(on_target=True)
    save = out[1]
    assert save['kind'] == 'save' and save['evidence'] == 'rebound' and save['period'] == 1
    assert save['track_id'] == 2 and save['team'] == 'B' and save['start_ms'] == save['end_ms'] == 1210
    assert save['direction'] == ('right' if left else 'left')
    assert out[-1] == before[-1]
    assert o['ledger'] == before and out is not o['ledger']
    assert rebound_saves(**(o | dict(ledger=out))) == out


@pytest.mark.parametrize('kind', ['shot', 'shot_block', 'save'])
def test_competing_shot_or_existing_defence_vetoes_recovery(kind):
    o = scene()
    o['ledger'].append(dict(o['ledger'][0], kind=kind, start_ms=1040))
    assert rebound_saves(**o) == o['ledger']


def test_one_shot_with_two_contacts_is_ambiguous():
    o = scene()
    for key in ('tracks', 'state', 'registration', 'raw'):
        frame = o[key]
        second = frame.with_columns(pl.col('frame_id') + 7)
        if key == 'raw':
            second = second.with_columns(pl.col('ts') + 0.5)
        o[key] = pl.concat([frame, second])
    assert rebound_saves(**o) == o['ledger']


@pytest.mark.parametrize(
    'cause',
    [
        'excluded',
        'duration',
        'period',
        'replay',
        'overlap',
        'goalkeeper_interval',
        'shooter_interval',
        'wrong_team',
        'unknown_direction',
        'interpolated',
        'registration',
        'occlusion',
        'two_balls',
        'slow',
        'straight',
        'wide',
        'missing',
    ],
)
def test_direct_unambiguous_evidence_is_required(cause):
    o = scene()
    if cause == 'excluded':
        o['ledger'][0]['excluded'] = True
    if cause == 'duration':
        o['spans'] = [[0, 1.3], [1.3, 2]]
    if cause == 'period':
        o['ledger'][0]['period'] = 2
    if cause == 'replay':
        o['replays'] = [[1.19, 1.22]]
    if cause == 'overlap':
        o['tracks'] = pl.concat([o['tracks'], o['tracks'].with_columns(pl.col('track_id') + 1, role=pl.lit('player'))])
    if cause == 'goalkeeper_interval':
        o['index'][2]['intervals'] = [[0, 1.20], [1.22, 2]]
    if cause == 'shooter_interval':
        o['index'][1]['intervals'] = [[0, 0.9]]
    if cause == 'wrong_team':
        o['index'][2]['team'] = 'A'
    if cause == 'unknown_direction':
        o['ledger'][0]['direction'] = 'unknown'
    if cause == 'interpolated':
        o['state'] = o['state'].with_columns(interpolated=pl.lit(True))
    if cause == 'registration':
        o['registration'] = o['registration'].filter(pl.col('frame_id') != 1)
    if cause == 'occlusion':
        o['raw'] = o['raw'].filter(pl.col('frame_id') != 3)
    if cause == 'two_balls':
        o['raw'] = pl.concat([o['raw'], o['raw'].slice(2, 1)])
    if cause == 'slow':
        delta = pl.Series([0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        o['raw'] = o['raw'].with_columns(pl.col('x1') + delta, pl.col('x2') + delta)
    if cause == 'straight':
        delta = pl.Series([0.0, 0.0, 0.0, 0.0, 0.8, 1.6, 2.4])
        o['raw'] = o['raw'].with_columns(pl.col('x1') + delta, pl.col('x2') + delta)
    if cause == 'wide':
        delta = pl.Series([-0.8, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
        o['raw'] = o['raw'].with_columns(pl.col('y1') + delta, pl.col('y2') + delta)
    if cause == 'missing':
        o['raw'] = None
    assert rebound_saves(**o) == o['ledger']


def test_equal_timestamps_keep_input_order_across_periods():
    o = scene()
    first = dict(period=1, kind='turnover', start_ms=1000)
    last = dict(period=2, kind='save', start_ms=1210)
    shot = o['ledger'][0]
    o['ledger'] = [last, first, shot]
    out = rebound_saves(**o)
    assert out[:2] == [first, dict(shot, on_target=True)]
    assert out[2]['evidence'] == 'rebound' and out[3] == last
