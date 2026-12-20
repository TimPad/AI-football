"""Synthetic possession cases. No videos, labels or player profiles are required."""

from copy import deepcopy
from dataclasses import replace

import polars as pl
import pytest

from aifootball.analytics.duel_control import Touch, adjudicate, resolve, shirt_hints, touches
from aifootball.analytics.possession import BallPath

SIDES = {'A': 'home', 'B': 'away'}
META = dict(length=40, width=20, replays=[])
PERIOD = dict(span=[0, 10], stops=[])


def ball(i, x=None, y=10, team=None):
    return dict(
        ts=i / 10,
        frame_id=i,
        period=1,
        x_m=x if x is not None else 10 + i * 0.2,
        y_m=y,
        team=team,
        track_id=1 if team == 'A' else 2 if team == 'B' else None,
        interpolated=False,
    )


def episode(key, side, a, b):
    return dict(
        id=key,
        period=1,
        start=a,
        end=b,
        side=side,
        boundary='gap',
        sources=[key],
        deflections=[],
        edits=[],
        contact_reason='',
        actions=[key],
    )


def seen(i, side='home', track=1, **kwargs):
    x = 10 + i * 0.2
    return replace(Touch(i / 10, track, side, 0.3, 0.85, x, 10, x + 0.3, 10, False, True, 'away'), **kwargs)


def run(rows, obs, points=(), *, events=(), stops=(), replays=(), state=None):
    before = deepcopy(rows)
    events = [dict({'side': 'home', 'direction': 'right'}, **e) for e in events]
    path = BallPath(points, dict(META, replays=list(replays)), SIDES)
    result = adjudicate(rows, path, dict(PERIOD, stops=list(stops)), events, obs, state)
    assert rows == before
    assert all(r['start'] < r['end'] for r in result)
    assert all(l['end'] <= r['start'] for l, r in zip(result, result[1:]))
    return result


def test_local_colour_uses_separated_kits_and_rejects_flashes():
    def shirts(n, dark=10):
        return pl.DataFrame(
            [
                dict(ts=f / 30, frame_id=f, track_id=k, role='player', team=t, torso_l=lum, torso_a=130, torso_b=120)
                for f in range(40)
                for k, t, lum in [(1, 'A', dark if 10 <= f < 10 + n else 140), (2, 'B', dark)]
            ]
        )

    assert shirt_hints(shirts(12), SIDES)[(15, 1)] == 'away'
    assert shirt_hints(shirts(1), SIDES)[(10, 1)] == 'home'
    assert not shirt_hints(shirts(12, 120), SIDES)
    assert not shirt_hints(None, SIDES)
    assert not shirt_hints(shirts(12).filter(pl.col('team') == 'A'), SIDES)


def test_second_teammate_is_not_an_opponent_and_no_interpolated_votes():
    path = BallPath([ball(1), dict(ball(2), interpolated=True)], META, SIDES)
    players = pl.DataFrame(
        [
            dict(ball(i, x=10.4 + k * 0.1, team='A' if k < 3 else 'B'), role='player', track_id=k, interpolated=k == 3)
            for i in [1, 2]
            for k in [1, 2, 3]
        ]
    )
    result = list(touches(path, players, {}))
    assert len(result) == 1 and not result[0].crowded
    assert not list(touches(path, players.with_columns(interpolated=pl.lit(True)), {}))


def test_pressed_dribbler_keeps_control_with_markers_stale_assignment():
    rows = [episode('a', 'home', 0, 1), episode('b', 'away', 1, 2), episode('c', 'home', 2, 3)]
    samples = [ball(i, team='B') for i in range(10, 21)]
    players = pl.DataFrame(
        [
            dict(q, role='player', x_m=q['x_m'] + delta, track_id=k, team=t)
            for q in samples
            for k, t, delta in [(1, 'A', 0.35), (2, 'B', 1.25)]
        ]
    )
    result = resolve(rows, samples, META, PERIOD, SIDES, [], players, {})
    assert len(result) == 1 and result[0]['v6'] == 'shield'
    assert result[0]['sources'] == ['a', 'c'] and result[0]['deflections'] == ['b']
    assert result[0]['contest']['frames'] == 11
    obs = [seen(i) for i in range(10, 21)]
    assert run(rows, obs, stops=[[1.35, 1.8]]) == rows
    assert run(rows, obs, replays=[[1.1, 1.3]]) == rows
    assert run(rows, [replace(q, px=15) for q in obs]) == rows
    assert run(rows, [replace(q, margin=0.1) for q in obs]) == rows
    for kind in ('save', 'shot', 'pass', 'interception', 'tackle'):
        assert run(rows, obs, events=[dict(id='b', kind=kind, success=True, start_ms=1500)]) == rows


def test_identity_switch_requires_an_independent_exit_track():
    rows = [episode('a', 'home', 0, 4)]
    before = [seen(i) for i in range(10, 20)]
    clash = [seen(i, 'away', 1, swapped=True) for i in range(20, 30)]
    after = [seen(i, 'away', 2) for i in range(30, 41)]
    first, second = run(rows, before + clash + after)
    assert first['end'] == second['start'] == 2
    assert second['side'] == 'away' and second['split_from'] == 'a'
    assert second['id'] not in first['sources']
    assert run(rows, before + clash) == rows
    assert run(rows, before + [replace(q, swapped=False) for q in clash] + after) == rows
    assert run(rows, before + clash + after, stops=[[2.4, 2.7]]) == rows
    assert run(rows, before + clash + after, events=[dict(id='a', kind='shot', start_ms=2800)]) == rows


def test_shielding_across_a_gap_needs_the_same_runner():
    rows = [episode('a', 'home', 0, 1), episode('b', 'away', 3, 4), episode('c', 'home', 4, 5)]
    obs = [seen(i) for i in [*range(3, 11), *range(30, 41)]]
    obs = [replace(q, x=q.x - 3, px=q.px - 3) if q.ts >= 3 else q for q in obs]
    state = pl.DataFrame([dict(ball(i, x=12, team='A'), role='player') for i in range(10, 31)])
    result = run(rows, obs, state=state)
    assert len(result) == 1 and 'same_runner' in result[0]['edits']
    assert len(run(rows, obs, state=state.filter(~pl.col('ts').is_between(1.3, 2.6)))) == 2
    assert len(run(rows, obs, state=state, stops=[[1.1, 2.85]])) == 2


def test_camera_gap_cannot_swallow_a_real_opposing_carry():
    rows = [episode('a', 'home', 0, 1), episode('b', 'home', 3, 4)]
    points = [ball(i, team='B' if 16 <= i <= 18 else 'A') for i in range(41)]
    own = [seen(i) for i in range(25, 31)]
    assert run(rows, own, points)[0]['v6'] == 'cover'
    opposing = [seen(i, 'away', 2) for i in range(12, 23)]
    assert run(rows, opposing + own, points) == rows
    assert run(rows, own, points, events=[dict(id='block', kind='save', start_ms=1300)]) == rows
    assert run(rows, own, points, replays=[[1.3, 1.5]]) == rows


@pytest.mark.parametrize('obstacle', ['none', 'replay', 'opponent', 'no_exit'])
def test_escape_to_goal_ignores_only_a_brief_contested_contact(obstacle):
    rows = [episode('a', 'away', 0, 0.9), episode('b', 'home', 1, 2)]
    obs = [seen(i, 'away', 2) for i in range(3)] + [seen(i) for i in range(4, 21)]
    points = [ball(i, x=20 + i * 0.8) for i in range(25)]
    if obstacle == 'opponent':
        points[21] = ball(21, x=36.8, team='B')
    if obstacle == 'no_exit':
        points = points[:21]
    events = [dict(id='b', kind='carry', track_id=1, start_xy=[28, 10], end_xy=[36, 10], direction='right')]
    result = run(rows, obs, points, events=events, replays=[[0.5, 0.65]] if obstacle == 'replay' else [])
    if obstacle == 'none':
        assert len(result) == 1 and result[0]['deflections'] == ['a'] and result[0]['start'] == 0
    else:
        assert result == rows


def test_pressed_restart_requires_a_second_touch_and_a_visible_delivery():
    points = [ball(i, x=36 + i * 0.1, y=0.2 + i * 0.43) for i in range(31)]
    obs = [seen(i, 'home', 1, x=36 + i * 0.1) for i in range(6, 16)]
    follow = [seen(i, 'home', 1, x=36 + i * 0.1) for i in range(19, 24)]
    receiver = [seen(i, 'home', 3, x=36 + i * 0.1) for i in range(24, 29)]

    def test_run(observations, **kwargs):
        return run(
            [], observations, points, events=[dict(id='p', side='home', direction='right')], stops=[[0, 4]], **kwargs
        )

    assert test_run(obs + follow + receiver)[0]['v6'] == 'entry'
    assert not test_run(obs + receiver)
    assert not test_run(obs + follow)
    assert not test_run(obs + follow + receiver, replays=[[0.1, 1.1]])
