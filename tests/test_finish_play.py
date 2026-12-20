import copy

import pytest

from aifootball.analytics.finish_play import extend
from aifootball.analytics.possession import BallPath


def ball(t, x, team=None):
    return dict(ts=t, x_m=x, y_m=8, team=team, interpolated=False)


def path(points, replays=()):
    return BallPath(points, dict(length=40, width=20, replays=replays), {'A': 'home', 'B': 'away'})


PERIOD = dict(span=(0, 5), stops=[])
ROW = dict(id='one', side='home', start=0, end=1, sources=['first'], actions=['kick'])
SHOT = dict(id='kick', side='home', kind='shot', start_ms=1000, start_xy=(30, 8))
BLOCK = dict(id='block', side='away', kind='shot_block', start_ms=1300, start_xy=(36, 8), shot_id='kick')
FLIGHT = [ball(1, 25, 'A'), ball(1.1, 26), ball(1.2, 27), ball(1.3, 28), ball(1.4, 29)]


def test_linked_shot_ends_at_block_even_if_the_last_frames_are_missing():
    rows = [copy.deepcopy(ROW)]
    trajectory = path([ball(1.12, 32.5), ball(1.34, 36, 'B')])
    assert extend(rows, trajectory, PERIOD, [BLOCK, SHOT]) == [dict(ROW, v7='shot_flight', end=1.3)]
    assert rows == [ROW]


@pytest.mark.parametrize(
    'points',
    [
        [],
        [dict(ball(1.12, 32.5), interpolated=True)],
        [ball(1, 30, 'A')],
        [ball(1.12, 32.5, 'B')],
        [ball(1.12, 42)],
        [ball(1.12, 28)],
    ],
)
def test_link_without_consistent_direct_tracking_is_not_enough(points):
    assert extend([ROW], path(points), PERIOD, [SHOT, BLOCK]) == [ROW]


def test_free_ball_only_extends_a_shot_until_the_first_rival_touch():
    flight = path([*FLIGHT, ball(1.5, 30, 'B'), ball(1.6, 31)])
    assert extend([ROW], flight, PERIOD, []) == [ROW]
    result = extend([ROW], flight, PERIOD, [SHOT])
    assert result == [dict(ROW, end=1.4, v7='shot_flight')]
    assert extend(result, flight, PERIOD, []) == result


def test_linked_shot_cannot_justify_a_jump_to_an_off_court_block():
    response = dict(BLOCK, start_ms=1400, start_xy=(41, 8))
    assert extend([ROW], path([ball(1.12, 32.5)]), PERIOD, [SHOT, response]) == [ROW]


def test_unlinked_shot_can_use_the_visible_flight_only():
    p = path([ball(1, 30, 'A'), ball(1.1, 31), ball(1.2, 32), ball(1.3, 33)])
    unrelated = dict(BLOCK, start_ms=1500, shot_id='different')
    assert extend([ROW], p, PERIOD, [SHOT, unrelated]) == [dict(ROW, v7='shot_flight', end=1.3)]


def test_do_not_extend_across_a_contact_or_prior_decision():
    contact = dict(ROW, id='two', contact_reason='short_contact', start=1.2, end=1.35)
    assert extend([ROW, contact], path(FLIGHT), PERIOD, [SHOT]) == [ROW, contact]
    edited = dict(ROW, v7='earlier')
    assert extend([edited], path(FLIGHT), PERIOD, [SHOT]) == [edited]


def test_stoppages_replays_period_and_earlier_recovery_limit_play():
    p = path(FLIGHT)
    assert extend([ROW], p, dict(PERIOD, stops=[(1.25, 1.28)]), [SHOT]) == [ROW]
    assert extend([ROW], path(FLIGHT, [(1.25, 1.27)]), PERIOD, [SHOT]) == [ROW]
    assert extend([ROW], p, dict(PERIOD, span=(0, 1.25)), [SHOT]) == [ROW]
    assert extend([ROW], p, PERIOD, [SHOT, dict(BLOCK, kind='recovery', start_ms=1250)]) == [ROW]


@pytest.mark.parametrize('point', [ball(1.2, 38), ball(1.2, 41), ball(1.2, 25), ball(1.2, 27, 'B')])
def test_no_flight_through_jumps_reversals_or_changes_of_control(point):
    p = path([*FLIGHT[:2], point, *FLIGHT[3:]])
    assert extend([ROW], p, PERIOD, [SHOT]) == [ROW]
