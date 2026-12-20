"""Synthetic keeper starts, without match data or human reference labels."""

from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.camera_play import Stream
from aifootball.analytics.keeper_boundaries import adjust_keepers
from aifootball.analytics.possession import BallPath


def point(t, u, v, d=0.46, *, x=2.0, y=10.0):
    return dict(
        ts=float(t), u=float(u), v=float(v), dist=float(d), team='B', track_id=8, x_m=float(x), y_m=float(y), conf=0.8
    )


def trial(points, *, role='goalkeeper', stop=True, replay=False, save=False, side='away', observations=()):
    period = dict(span=[0, 20], stops=[[1, 4.6]] if stop else [])
    meta = dict(length=40, width=20, fps=25, replays=[[5.1, 5.5]] if replay else [])
    path = BallPath(observations, meta, {'B': 'away', 'A': 'home'})
    players = [dict(ts=i / 25, role=role, track_id=8, team='B', x_m=3.0, y_m=10.0) for i in range(100, 220)]
    ball = Stream(pl.DataFrame(points), period['span'])
    players = Stream(pl.DataFrame(players), period['span'])
    rows = [dict(start=5.0, end=11.0, id='test', edits=['old'], side=side, sources=['one', 'two'])]
    events = [
        dict(
            start_ms=6000 if stop else 7200,
            kind='pass',
            side='away',
            direction='right',
            track_id=8,
            start_xy=[3, 10],
            end_xy=[18, 11],
        )
    ]
    if save:
        events.append(dict(start_ms=5000, side=side, kind='save', track_id=8))
    old = deepcopy(rows)
    out = adjust_keepers(rows, path, ball, players, events, period)
    assert rows == old
    assert len(out) == 1 and out[0]['end'] == 11.0 and out[0]['sources'] == ['one', 'two']
    return out[0]


def rollout(outside=False):
    holding = [point(4.9 + i * 0.04, 320, 500, x=-0.5 if outside else 1.0) for i in range(25)]
    moving = [point(5.9 + i * 0.04, 340 + i * 30, 500, d=0.4 + 0.2 * i, x=2 + i * 0.45) for i in range(13)]
    return holding + moving


def lob():
    loft = [point(5.1 + i * 0.04, 720 - i * 20, 300 + i * 20, y=-8) for i in range(6)]
    descending = [point(6 + i * 0.04, 560 - i * 20, 600, d=1.5 - i * 0.1) for i in range(5)]
    return loft + descending + [point(6.7, 400, 620), point(6.8, 400, 620)]


def test_release_after_pause_preserves_prior_edits():
    row = trial(rollout())
    assert row['v11'] == 'keeper_release' and 5.76 <= row['start'] <= 5.95
    assert row['edits'] == ['old', 'keeper_release']
    assert trial(rollout(True), role='player')['v11'] == 'keeper_release'


@pytest.mark.parametrize(
    'kwargs', [dict(stop=False), dict(role='player'), dict(replay=True), dict(save=True), dict(side='home')]
)
def test_no_release_without_keeper_and_restart_evidence(kwargs):
    assert 'v11' not in trial(rollout(), **kwargs)


def test_handling_without_departure_is_not_a_release():
    assert 'v11' not in trial(rollout()[:25])


def test_release_after_a_gap_does_not_start_at_the_wind_up():
    points = rollout()
    result = trial(points[:28] + points[32:])
    assert result['start'] == pytest.approx(6.18)


def test_high_catch_uses_short_projected_approach_to_keeper():
    row = trial(lob(), stop=False, role='player')
    assert row['edits'] == ['old', 'high_catch']
    assert row['start'] == pytest.approx(6.32)


def test_catch_needs_descent_and_follow_up_without_prior_control():
    assert 'v11' not in trial(lob()[6:], stop=False)
    assert 'v11' not in trial(lob()[:-2], stop=False)
    observations = [dict(team='B', ts=5 + i * 0.04, interpolated=False) for i in range(12)]
    assert 'v11' not in trial(lob(), stop=False, observations=observations)
