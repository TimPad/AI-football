"""Synthetic possession transitions with no local footage or organizer data."""

from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.transitions import transitions


def observation(i, team='A', x=None):
    return dict(
        ts=i / 10,
        frame_id=i,
        x_m=10 + i * 0.4 if x is None else x,
        y_m=10,
        track_id={'A': 1, 'B': 2, None: None}[team],
        team=team,
        interpolated=False,
    )


def episode(key, side, a, b):
    return dict(
        id=key,
        side=side,
        start=a,
        end=b,
        sources=[key],
        deflections=[],
        edits=[],
        contact_reason='',
        boundary='opponent',
        actions=[key],
    )


def run(rows, balls, players, *, stops=(), replays=(), events=(), gaps=()):
    old = deepcopy(rows)
    out = transitions(
        rows,
        balls,
        dict(length=40, width=20, replays=list(replays)),
        dict(span=[0, 5], stops=list(stops)),
        {'A': 'home', 'B': 'away'},
        events,
        pl.DataFrame([dict(p, role='player') for p in players]),
        gaps,
    )
    assert rows == old
    return out


def test_marker_does_not_inherit_the_pass_and_sources_survive():
    rows = [episode('a', 'home', 0, 1), episode('b', 'away', 1.1, 2), episode('c', 'home', 2.1, 3)]
    balls = [observation(i, 'B' if 11 <= i <= 20 else 'A') for i in range(31)]
    players = [observation(i) for i in range(31)]
    result = run(rows, balls, players)
    assert len(result) == 1
    assert result[0]['v5'] == 'challenge'
    assert result[0]['sources'] == ['a', 'c'] and result[0]['deflections'] == ['b']
    assert result[0]['end'] == 3
    assert run(rows, balls, balls) == rows
    assert len(run(rows, balls, players, replays=[[1.4, 1.8]])) == 3
    assert len(run(rows, balls, players, stops=[[0.6, 3]])) == 3
    for kind in ('save', 'shot', 'pass', 'tackle'):
        assert len(run(rows, balls, players, events=[dict(id='b', kind=kind, success=True, start_ms=1600)])) == 3


def test_move_boundary_only_for_sustained_advantage():
    rows = [episode('a', 'home', 0, 4), episode('b', 'away', 4.1, 5)]
    balls = [observation(i, 'A' if i <= 40 else 'B') for i in range(51)]
    players = [observation(i, 'A' if i < 30 else 'B') for i in range(51)]
    first, second = run(rows, balls, players)
    assert first['end'] == second['start'] == 3.0
    assert second['v5'] == 'switch'
    assert run(rows, balls, players, replays=[[3, 3.4]]) == rows
    assert run(rows, balls, players, events=[dict(id='a', kind='shot', start_ms=3500)]) == rows
    assert run(rows, balls, players[:30] + players[38:]) == rows
    assert run(rows, balls, [observation(i, 'A' if i < 21 else 'B') for i in range(51)]) == rows
    assert run(rows, balls, [*players, *balls]) == rows


def test_flight_needs_direct_observations_and_unbroken_path():
    rows = [episode('a', 'home', 0, 1), episode('b', 'home', 2, 3)]
    players = [observation(i) for i in range(31)]
    balls = players[:13] + players[18:]
    gaps = [dict(observation(i), interpolated=True, start=1.2, end=1.8) for i in range(13, 18)]
    assert run(rows, balls, players, gaps=gaps)[0]['v5'] == 'flight'
    assert run(rows, balls, players) == rows
    assert run(rows, balls, players, gaps=gaps[:-1]) == rows
    assert run(rows, gaps, players, gaps=gaps) == rows
    assert run(rows, balls, players, gaps=gaps, stops=[[1.5, 1.6]]) == rows
    assert run(rows, balls, players, gaps=gaps, events=[dict(id='z', kind='save', start_ms=1450)]) == rows
    assert run(rows, [*balls[:12], observation(12, 'B'), *balls[13:]], players, gaps=gaps) == rows


@pytest.mark.parametrize('blocker', [None, 'opponent', 'replay', 'wrong_track'])
def test_stop_at_first_touch_in_goal_area(blocker):
    rows = [dict(episode('a', 'home', 1, 1.8), contact_reason='short_contact')]
    events = [dict(id='a', kind='carry', track_id=1, direction='right', start_xy=[28, 10], end_xy=[31, 10])]
    players = [observation(i, x=24 + i * 0.4) for i in range(31)]
    balls = players[10:19] + [observation(28, 'B', x=39)]
    if blocker == 'opponent':
        balls.insert(-1, observation(22, 'B', x=33))
    elif blocker == 'wrong_track':
        balls = [dict(q, track_id=5) for q in balls]
    result = run(rows, balls, players, events=events, replays=[[2.1, 2.3]] if blocker == 'replay' else [])
    if blocker:
        assert result == rows
    else:
        assert result[0]['v5'] == 'breakaway'
        assert (result[0]['start'], result[0]['end']) == (0, 2.8)
        assert not result[0]['contact_reason']
