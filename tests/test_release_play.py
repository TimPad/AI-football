"""Synthetic release, reception and continuity decisions at 10 fps."""

from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.release_play import refine_releases


def ball(frame, x, y=10, team='A', track=1):
    return dict(
        ts=frame / 10,
        frame_id=frame,
        period=1,
        x_m=x,
        y_m=y,
        team=team,
        track_id=track if team else None,
        interpolated=False,
    )


def event(key, kind, start, side='home', track=1, *, end=None, success=True, **extra):
    return dict(
        id=key,
        kind=kind,
        side=side,
        track_id=track,
        direction='right' if side == 'home' else 'left',
        start_ms=round(1000 * start),
        end_ms=round(1000 * (end if end is not None else start)),
        success=success,
        **extra,
    )


def episode(key, start, end, side='home', *actions):
    return dict(
        id=key,
        period=1,
        start=start,
        end=end,
        side=side,
        actions=list(actions),
        sources=[key],
        edits=[],
        deflections=[],
        contact_reason='',
        boundary='gap',
    )


def run(rows, points, actions, *, stops=(), replays=(), state=None):
    meta = dict(length=40, width=20, fps=10, replays=replays)
    period = dict(span=(0, 10), stops=stops)
    before = deepcopy((rows, points, actions))
    result = refine_releases(rows, points, meta, 1, period, {'A': 'home', 'B': 'away'}, actions, state=state)
    assert (rows, points, actions) == before
    assert all(r['start'] < r['end'] for r in result)
    assert all(a['end'] <= b['start'] for a, b in zip(result, result[1:]))
    return result


def test_a_failed_interception_is_a_deflection_only_without_sustained_control():
    a = episode('first', 0, 2, 'home', 'out')
    b = episode('middle', 2, 3, 'away', 'take', 'kick')
    c = dict(episode('last', 3, 5, 'home', 'receive'), boundary='stop')
    rows = [a, b, c]
    actions = [
        event('out', 'pass', 1.9),
        event('take', 'recovery', 2, 'away', 2, success=None),
        event('kick', 'pass', 2.2, 'away', 2, success=False),
        event('receive', 'carry', 3, track=3, end=4),
    ]
    points = [ball(i, 10 + i / 5, team='B', track=2) for i in range(20, 27)]
    assert run(rows, points[:3], actions) == [
        dict(
            a,
            end=5,
            boundary='stop',
            v7='isolated_touch',
            edits=['isolated_touch'],
            sources=['first', 'last'],
            deflections=['middle'],
            actions=['out', 'receive'],
        )
    ]
    assert run(rows, points, actions) == rows
    assert run(rows, points[:3], actions, replays=[(2.4, 2.7)]) == rows
    actions[2]['success'] = True
    assert run(rows, points[:3], actions) == rows


@pytest.mark.parametrize('y', [1, 19])
def test_flank_run_requires_a_blind_gap_on_the_same_line(y):
    rows = [episode('left', 0, 2), episode('right', 4, 6)]
    actions = [event('run', 'carry', 1, end=2)]
    points = [ball(i, 5 + i * 0.4, y) for i in (19, 20, 40, 41)]
    (joined,) = run(rows, points, actions)
    assert joined['v7'] == 'flank_run'
    assert (joined['start'], joined['end'], joined['sources']) == (0, 6, ['left', 'right'])
    assert run(rows, points, actions, stops=[(3, 3.2)]) == rows
    assert run(rows, points, actions, replays=[(3, 3.2)]) == rows
    assert run(rows, points, actions + [event('lost', 'turnover', 3)]) == rows
    assert run(rows, [*points[:2], ball(27, 16, y, 'B', 2), *points[2:]], actions) == rows
    assert run(rows, [*points[:2], ball(27, 16, 10), *points[2:]], actions) == rows


def test_team_correction_needs_carry_pass_and_track_agreement():
    rows = [episode('before', 0, 2), episode('after', 2, 4, 'away')]
    actions = [event('run', 'carry', 2, end=4), event('out', 'pass', 4), event('later', 'pass', 6, 'away', 2)]
    points = [ball(i, 5 + i * 0.3, team='B', track=1) for i in range(20, 41)]
    (joined,) = run(rows, points, actions)
    assert (joined['v7'], joined['side'], joined['end']) == ('team_evidence', 'home', 4)
    assert run(rows, points[:9], actions) == rows
    assert run(rows, points, actions, replays=[(2.5, 3)]) == rows
    actions[1]['track_id'] = 3
    assert run(rows, points, actions) == rows


RECEIVER = episode('next', 4, 8, 'home', 'receive')
CARRY = event('receive', 'carry', 4, track=3, end=6)


def test_incoming_pass_starts_at_departure_and_requires_measured_flight():
    rows = [RECEIVER]
    rest = [ball(i, 12, 1) for i in range(12, 21)]
    flight = [ball(i, 12, 1 + (i - 20) * 0.45, 'A' if i <= 23 else None) for i in range(21, 40)]
    points = [*rest, *flight, ball(40, 12, 10, track=3)]
    (result,) = run(rows, points, [CARRY])
    assert result == dict(RECEIVER, start=2, v7='incoming_pass', edits=['incoming_pass'])
    assert run(rows, points, [CARRY], replays=[(3, 3.5)]) == rows
    assert run(rows, points, [event('take', 'recovery', 3, 'away', 2), CARRY]) == rows
    assert run(rows, [dict(q, interpolated=24 <= q['frame_id'] <= 38) for q in points], [CARRY]) == rows
    for q in points:
        if 28 <= q['frame_id'] <= 33:
            q.update(team='B', track_id=2)
    assert run(rows, points, [CARRY]) == rows


def test_short_restart_keeps_waiting_time_out_of_play():
    rows = [RECEIVER]
    rest = [ball(i, 39.8, 0.2) for i in range(10, 21)]
    move = [ball(i, 39.8 - 0.18 * (i - 20), 0.2 + 0.12 * (i - 20)) for i in range(21, 32)]
    reception = ball(40, 37.5, 2, track=3)
    stops = [(1, 3)]
    points = [*rest, *move, reception]
    (result,) = run(rows, points, [CARRY], stops=stops)
    assert result['v7'] == 'incoming_pass'
    assert 2 <= result['start'] <= 2.1
    assert run(rows, points, [CARRY], stops=stops, replays=[(2.7, 3)]) == rows
    assert run(rows, [*rest, reception], [CARRY], stops=stops) == rows


def test_recovery_under_an_automatic_stop_extends_the_next_run():
    points = [ball(i, 12 + i * 0.2) for i in range(20, 41)]
    actions = [event('take', 'recovery', 2, success=None), CARRY]
    rows = [RECEIVER]
    (result,) = run(rows, points, actions, stops=[(1, 3)])
    assert result == dict(RECEIVER, start=2, v7='active_run', edits=['active_run'])
    assert run(rows, points, actions) == rows
    assert run(rows, points, actions, stops=[(1, 3)], replays=[(2.1, 2.5)]) == rows


def test_insert_missing_play_inside_stop_only_for_measured_carry_and_release():
    rows = [episode('later', 7, 9, 'away', 'next')]
    actions = [event('next', 'carry', 7, 'away', 8, end=8)]
    control = [ball(i, 8 + 0.2 * i) for i in range(10, 31)]
    flight = [ball(i, 14 + i - 30, team=None) for i in range(31, 39)]
    points = control + flight
    stops = [(0.5, 5)]
    inferred, original = run(rows, points, actions, stops=stops)
    assert original == rows[0]
    assert inferred['inferred'] and inferred['v7'] == 'active_run'
    assert (inferred['side'], inferred['start'], inferred['end']) == ('home', 1, 3.8)
    assert inferred['sources'] == [inferred['id']]
    assert run([], points, [], stops=stops) == [inferred]
    assert run(rows, points, [event('lost', 'turnover', 3.2), *actions], stops=stops) == rows
    assert run(rows, points, actions) == rows
    assert run(rows, points, actions, stops=stops, replays=[(3.2, 3.3)]) == rows
    assert run(rows, control, actions, stops=stops) == rows
    assert (
        run(rows, [*control, *flight[:4], ball(35, 19, team='B', track=2), *flight[5:]], actions, stops=stops) == rows
    )


@pytest.mark.parametrize(('side', 'x'), [('home', 1), ('away', 39)])
def test_held_save_extends_possession_unless_an_opponent_controls_the_ball(side, x):
    rows = [episode('next', 4, 8, side, 'receive')]
    actions = [event('stop', 'save', 2, side, evidence='held'), event('receive', 'carry', 4, side, 3, end=6)]
    own, other = ('A', 'B') if side == 'home' else ('B', 'A')
    points = [ball(20, x, team=own), *[ball(i, 18, team=own, track=3) for i in range(37, 42)]]
    (result,) = run(rows, points, actions)
    assert result == dict(rows[0], start=2, v7='keeper_release', edits=['keeper_release'])
    rival = [ball(i, 9, team=other, track=2) for i in range(25, 31)]
    assert run(rows, [points[0], *rival, *points[1:]], actions) == rows
    assert run(rows, points, actions, replays=[(3, 3.5)]) == rows
    actions[0]['evidence'] = 'parried'
    assert run(rows, points, actions) == rows


def test_throw_over_a_camera_cut_requires_a_controlled_reception():
    keeper = [ball(i, 1 + (i - 10) * 0.24, team=None) for i in range(10, 19)]
    reception = [ball(i, 29, track=3) for i in range(40, 45)]
    points = keeper + reception
    rows = [RECEIVER]
    stops = [(0, 3)]
    (result,) = run(rows, points, [CARRY], stops=stops)
    assert result == dict(RECEIVER, start=1.8, v7='keeper_release', edits=['keeper_release'])
    assert run(rows, points, [dict(CARRY, kind='pass')], stops=stops) == rows
    assert run(rows, points, [CARRY], stops=stops, replays=[(2.2, 2.8)]) == rows


def test_unconfirmed_save_needs_the_ball_back_with_the_keeper():
    rows = [RECEIVER]
    points = [ball(20, 1), *[ball(i, 3, track=3) for i in range(37, 42)]]
    actions = [event('save', 'save', 2, success=None), CARRY]
    stops = [(1, 3)]
    keeper = dict(ts=4.0, team='A', track_id=1, interpolated=False, role='goalkeeper', x_m=3.1, y_m=10.0)
    assert run(rows, points, actions, stops=stops) == rows
    for changed in [dict(interpolated=True), dict(role='referee'), dict(x_m=7.0), dict(track_id=7), dict(team='B')]:
        state = pl.DataFrame([dict(keeper, **changed)])
        assert run(rows, points, actions, stops=stops, state=state) == rows
    for role in ('goalkeeper', 'player'):
        state = pl.DataFrame([dict(keeper, role=role)])
        (result,) = run(rows, points, actions, stops=stops, state=state)
        assert result == dict(RECEIVER, start=2, v7='keeper_release', edits=['keeper_release'])


def test_short_contact_is_promoted_only_after_a_supported_keeper_release():
    rows = [dict(RECEIVER, contact_reason='short_contact', end=4.5)]
    caught = [ball(i, 1) for i in range(10, 17)]
    reception = [ball(i, 16, track=3) for i in range(40, 45)]
    points = [*caught, ball(26, 4), *reception]
    (result,) = run(rows, points, [CARRY])
    assert result == dict(rows[0], start=1, v7='keeper_release', edits=['keeper_release'], contact_reason='')
    assert run(rows, caught + reception, [CARRY]) == rows
    assert run(rows, points[:-1], [CARRY]) == rows
    assert run(rows, points, [CARRY], replays=[(2, 2.5)]) == rows
