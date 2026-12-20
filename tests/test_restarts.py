"""Synthetic situations in a single period. All input observations are in metres."""

from copy import deepcopy

import pytest

from aifootball.analytics.restarts import refine_restarts


def ball(i, x, y=10, team='A'):
    return dict(ts=i / 10, x_m=x, y_m=y, team=team, interpolated=False)


def action(kind, t, side='home', **extra):
    return dict(
        id=kind,
        kind=kind,
        start_ms=round(t * 1000),
        side=side,
        direction='right' if side == 'home' else 'left',
        **extra,
    )


def episode(key, a, b, side='home', **extra):
    r = dict(
        id=key,
        period=1,
        side=side,
        start=a,
        end=b,
        boundary='gap',
        sources=[key],
        actions=[],
        deflections=[],
        edits=[],
        contact_reason='',
    )
    return dict(r, **extra)


def run(pts, rows=(), actions=(), *, stops=(), replays=(), end=12):
    original = deepcopy((pts, rows, actions))
    result = refine_restarts(
        rows,
        pts,
        dict(width=20, length=40, fps=10, replays=replays),
        1,
        dict(span=(0, end), stops=stops),
        {'A': 'home', 'B': 'away'},
        actions,
    )
    assert (pts, rows, actions) == original
    assert all(0 <= r['start'] < r['end'] <= end for r in result)
    assert all(p['end'] <= q['start'] for p, q in zip(result, result[1:]))
    assert len({r['id'] for r in result}) == len(result)
    return result


def line_pass(team='A'):
    return [ball(i, 10, 0.4, team) for i in range(11)] + [
        ball(i, 10, 0.4 + (i - 10), team if i >= 19 else None) for i in range(11, 23)
    ]


@pytest.mark.parametrize('team,side', [('A', 'home'), ('B', 'away')])
def test_preparation_does_not_count_as_play(team, side):
    r = episode('a', 0, 3, side)
    (after,) = run(line_pass(team), [r])
    assert (after['start'], after['end'], after['v8']) == (1, 3, 'first_kick')
    assert after['sources'] == ['a']


def test_waiting_only_kept_out_of_active_rows():
    r = episode('a', 0, 2)
    pts = [ball(i, 8, 0.2) for i in range(21)]
    assert run(pts, [r])[0]['contact_reason'] == 'restart_setup'
    assert not run(pts, stops=[(0, 3)])
    held = dict(r, contact_reason='short_contact')
    assert run(pts, [held]) == [held]


def test_short_pass_inside_pause_needs_receiver_and_measured_travel():
    stops = [(0, 3)]
    p = line_pass()
    (r,) = run(p, stops=stops)
    assert (r['side'], r['start'], r['end']) == ('home', 1, 2.2)
    assert not run(p, stops=stops, replays=[(1.3, 1.6)])
    assert not run(p[:19], stops=stops)
    assert not run([dict(q, interpolated=q['ts'] > 1) for q in p], stops=stops)
    assert not run(p, stops=stops, end=1.6)
    assert not run(p, stops=stops, actions=[action('interception', 1.5, 'away')])
    assert not run(p[:15] + [dict(q, team='B') for q in p[15:]], stops=stops)


def test_kickoff_before_receiver_and_cancelled_kick():
    p = [ball(i, 20) for i in range(11)] + [ball(i, 20 + i - 10, team=None if i < 17 else 'A') for i in range(11, 20)]
    stops = [(0, 2)]
    right = episode('a', 2, 5)
    (r,) = run(p, [right], stops=stops)
    assert (r['start'], r['v8']) == (1, 'kickoff')
    assert not run([*p, ball(44, 20)], stops=stops)
    assert run(p, [dict(right, contact_reason='short_contact')], stops=stops)[0]['start'] == 2


def test_running_through_centre_is_not_a_restart():
    p = (
        [ball(i, 16 + i * 0.4) for i in range(10)]
        + [ball(i, 20) for i in range(10, 23)]
        + [ball(i, 20 + i - 22, team=None) for i in range(23, 30)]
    )
    r = episode('a', 0, 4)
    assert run(p, [r], [action('pass', 2.2)]) == [r]


def test_join_only_when_pass_is_completed_and_receiver_in_control():
    left = episode('a', 0, 1.9, boundary='stop')
    right = episode('b', 1.9, 6)
    events = [action('pass', 1, success=True)]
    (r,) = run(line_pass(), [left, right], events)
    assert r['sources'] == ['a', 'b'] and r['start'] == 1 and r['end'] == 6
    assert len(run(line_pass(), [left, dict(right, side='away')], events)) == 2
    assert len(run(line_pass(), [left, right], [action('pass', 1, success=False)])) == 2


def test_keeper_fetch_restarts_at_release_and_does_not_hide_takeover():
    p = [ball(0, 3), ball(15, -0.5, team=None)] + [
        ball(i, 2 + i - 20, team='A' if i == 20 else None) for i in range(20, 29)
    ]
    tail = [ball(i, 10.5) for i in range(29, 38)]
    rows = [episode('a', 0, 2.8), episode('b', 3.6, 5)]
    acts = [action('pass', 2.1), action('carry', 3.6)]
    (r,) = run(p + tail, rows, acts)
    assert r['start'] == 2 and r['sources'] == ['a', 'b']
    assert len(run(p + [dict(q, team='B') for q in tail], rows, acts)) == 2
    assert len(run(p + tail, rows, acts + [action('interception', 3.1, 'away')])) == 2
    assert run(p + tail, rows, acts + [action('save', 0.5)]) == rows


def test_shot_end_needs_linked_response_without_control_or_cut():
    pts = [ball(i, 15 + (i - 20), team=None) for i in range(17, 29)]
    rows = [episode('a', 0.1, 2)]
    actions = [action('shot', 2), action('save', 2.8, 'away', shot_id='shot')]
    assert run(pts, rows, actions)[0]['end'] == 2.8
    assert run(pts, rows, actions, replays=[(2.4, 2.6)]) == rows
    assert run(pts, rows, actions, stops=[(2.1, 3)]) == rows
    assert run(pts, rows, [actions[0], dict(actions[1], shot_id='other')]) == rows
    assert run([dict(p, team='B') for p in pts], rows, actions) == rows


def test_outlier_does_not_override_a_straight_exit():
    p = [ball(i, 16, 6.5 - (i - 17) * 0.6, team=None) for i in range(17, 28)]
    p[6] = ball(23, 29, 18, 'B')
    rows = [episode('a', 0, 2)]
    assert run(p, rows)[0]['end'] == 2.7
    p[7] = ball(24, 28, 18, 'B')
    assert run(p, rows) == rows


def test_long_corner_hidden_in_stop_requires_a_teammate_after_the_pan():
    flight = [ball(i, 39 - (i - 10), 1 + 0.45 * (i - 10), None) for i in range(10, 23)]
    catch = [ball(i, 26, 7 + 0.2 * (i - 30)) for i in range(30, 40)]
    params = dict(stops=[(0.4, 1.8)], actions=[action('pass', 8)])
    (r,) = run(flight + catch, **params)
    assert (r['start'], r['end'], r['v8']) == (1, 3.9, 'restart_receiver')
    assert not run(flight + catch[:3], **params)
    assert not run(flight + catch, replays=[(2.4, 2.7)], **params)
    assert not run(flight + [dict(p, team='B') for p in catch], **params)
    assert not run(flight + [ball(26, 28, 5, 'B')] + catch, **params)


def test_an_opponent_between_the_kick_and_reception_stops_a_pass():
    p = line_pass()
    p[14]['team'] = p[15]['team'] = 'B'
    receiver = episode('trusted', 2.2, 5)
    assert run(p, [receiver], stops=[(0, 2)]) == [receiver]


def test_diagonal_restart_ends_at_first_exit_and_respects_replay():
    p = [ball(i, 12, 0.2) for i in range(11)] + [
        ball(13, 13, 5, None),
        ball(18, 14, 12, None),
        ball(23, 15, 16),
        ball(26, 16, 20.8, None),
    ]
    (r,) = run(p, stops=[(0, 1.2)])
    assert r['v8'] == 'diagonal' and r['end'] == 2.6
    assert not run(p, stops=[(0, 1.2)], replays=[(2.4, 3.4)])


def test_restart_shot_on_goal_line_does_not_wait_for_return_of_ball():
    p = [ball(i, 25, 0.1) for i in range(11)]
    p.extend(ball(i, 25 + 1.5 * (i - 10), 0.1 + 1.1 * (i - 10), None) for i in range(11, 21))
    p.extend(ball(i, 40 - 0.5 * (i - 20), 11, None) for i in range(21, 27))
    (r,) = run(p, stops=[(0, 1.3)], actions=[action('shot', 1)])
    assert r['v8'] == 'restart_shot' and r['end'] == 2
    assert not run(p, stops=[(0, 1.3)], actions=[action('shot', 1, 'away')])


def test_motion_originating_in_crowded_carry_is_not_extended_to_line():
    p = [ball(i, 16, 6.5 - (i - 17) * 0.6, team=None) for i in range(17, 28)]
    rows = [episode('a', 0, 2)]
    assert run(p, rows, [action('carry', 1)]) == rows
