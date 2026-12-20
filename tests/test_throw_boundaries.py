"""Synthetic kick-ins bounded by a measured exit and a confirmed reception."""

from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.camera_play import Stream
from aifootball.analytics.possession import BallPath
from aifootball.analytics.throw_boundaries import adjust_throws


def point(k, team, y, track=1):
    return dict(
        ts=k / 25,
        team=team,
        track_id=track,
        x_m=12.0,
        y_m=float(y),
        u=500.0,
        v=200 + 50 * y,
        dist=0.18,
        rival=1.5,
        conf=0.9,
        role='player',
        interpolated=False,
    )


def run(*, same=False, outside=True, pause=True, replay=False, receiver=True, taker=True, blocked=False):
    side = 'A' if same else 'B'
    row = dict(
        id='old',
        period=1,
        side='home',
        start=0.0,
        end=4.0,
        boundary='gap',
        contact_reason='',
        sources=['old'],
        edits=['prior'],
        actions=['left', 'right'],
    )
    snapshot = deepcopy(row)
    span = [0.0, 4.0]
    period = dict(span=span, stops=[(1, 2)] if pause else [])
    meta = dict(length=40, width=20, fps=25, replays=[(1.7, 1.9)] if replay else [])
    out = [point(k, 'A', -0.2 if outside else 0.06) for k in (22, 23, 24, 25, 26, 38)]
    received = [point(k, 'A', 4.5 + 0.08 * (k - 60), 3) for k in range(60, 79)] if receiver else []
    path = BallPath(out + received, meta, {'A': 'home', 'B': 'away'})
    placed = [point(k, side, 0.3, 2) for k in range(41, 51)]
    kick = [point(k, 'A', 0.3 + 0.42 * (k - 50), 3) for k in range(51, 61)]
    players = Stream(pl.DataFrame([dict(p, y_m=0.0 if taker else 1.0) for p in placed]), span)
    ball = Stream(pl.DataFrame(placed + kick), span)
    actions = [
        dict(id='left', kind='carry', track_id=1, start_ms=220, side='home'),
        dict(id='right', kind='carry', track_id=3, start_ms=2400, side='home'),
    ]
    if blocked:
        actions.append(dict(id='shot', kind='shot', start_ms=1700, side='home'))
    args = path, ball, players, actions, period
    result = adjust_throws([row], *args)
    assert row == snapshot
    assert adjust_throws(result, *args) == result
    return result


def test_split_and_preserve_lineage():
    left, short, right = run(outside=False)
    assert [r['v11'] for r in (left, short, right)] == ['touchline_exit', 'touchline_restart', 'touchline_return']
    assert left['end'] == 0.88 and short['start'] == 2 and short['end'] == right['start'] == 2.4
    assert short['side'] == 'away' and left['side'] == right['side'] == 'home'
    assert left['actions'] == ['left'] and right['actions'] == ['right'] and not short['actions']
    assert short['id'] != right['id']
    for r in short, right:
        assert r['split_from'] == 'old' and r['sources'] == [r['id']] and r['deflections'] == []


def test_same_side_restart_needs_clear_line_crossing():
    left, right = run(same=True, pause=False)
    assert left['end'] < right['start'] == 2 and right['side'] == left['side']


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(outside=False, pause=False),
        dict(outside=False, same=True),
        dict(replay=True),
        dict(receiver=False),
        dict(taker=False),
        dict(blocked=True),
    ],
)
def test_no_split_on_weak_or_conflicting_evidence(kwargs):
    (row,) = run(**kwargs)
    assert 'v11' not in row


def test_restore_observed_pass_up_to_receiver_without_crossing_prior_play():
    span = [0.0, 5.0]
    period = dict(span=span, stops=[(0.0, 1.3)])
    meta = dict(width=20, length=40, replays=[], fps=25)
    row = dict(id='original', start=2.0, end=3.0, side='home', contact_reason='', edits=[])
    placed = [point(k, 'A', 0.15) for k in range(16, 26)]
    moving = [point(k, 'A', 0.15 + 0.45 * (k - 25), 2) for k in range(26, 54)]
    path = BallPath(moving, meta, {'A': 'home', 'B': 'away'})
    ball = Stream(pl.DataFrame(placed + moving), span)
    players = Stream(pl.DataFrame(placed), span)
    args = path, ball, players, [], period
    (after,) = adjust_throws([row], *args)
    assert after == dict(row, start=1.0, v11='kick_in', edits=['kick_in'])
    prior = dict(row, id='other', start=0.0, end=1.5, side='away')
    assert adjust_throws([prior, row], *args) == [prior, row]
    assert adjust_throws([row], path, ball, players, [], dict(period, stops=[])) == [row]
