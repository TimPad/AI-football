"""Disputed losses. Use only synthetic boxes, player tracks and measured ball points."""

from copy import deepcopy

import numpy as np
import pytest

from aifootball.analytics.exchange import ExchangeError, Limits, _validate_ledger
from aifootball.analytics.loss_review import review_losses
from test_failed_transfer import action
from test_team_transfer import make_clip

TRACKS = {1, 2, 3, 4}


def event(kind, team, ms, track, proof=None, **kw):
    row = action(kind, team, ms, track, proof)
    if not proof:
        del row['evidence']
    row.update(excluded=False, start_xy=[12, 3], **kw)
    return row


def check(rows):
    _validate_ledger(rows, TRACKS, dict(length_m=40, width_m=20), 5, Limits())


def run(obs, rows, tracks=TRACKS):
    review_losses(rows, obs, event, tracks, 40, 20)
    return rows


def high_ball():
    obs = make_clip()
    obs.stops = []
    left, right = obs.runs
    right.update(team='B', track_id=3, ts_start=2.0, ts_end=2.6)
    obs.starts = {(3, 2000): right}
    obs.ends = {(1, 500): left}
    obs.owner = {i: (1, 'A') if i <= 10 else (3, 'B') for i in obs.frames if i <= 10 or 40 <= i <= 52}
    obs.contacts = {i: s[0] for i, s in obs.owner.items()}
    obs.points[:, 0] = np.interp(obs.times, [0.5, 1.2, 2], [5, 11, 10])
    obs.pixels = np.column_stack(
        (np.interp(obs.times, [0.5, 1.2, 2], [50, 196, 160]), np.interp(obs.times, [1, 1.2, 1.4], [24, 56, 45]))
    )
    obs.people = {
        i: {
            1: ('A', 'player', (5, 3), [20, 0, 60, 100]),
            2: ('A', 'player', (11, 5), [190, 0, 230, 100]),
            3: ('B', 'player', (12, 5), [240, 0, 280, 100]),
        }
        for i in obs.frames
    }
    pair = dict(opponent_track_id=3, opponent_ms=2000)
    return obs, [
        event('pass', 'A', 500, 1, success=False, end_ms=2000, **pair),
        event('turnover', 'A', 500, 1, 'no_control', **pair),
        event('recovery', 'B', 2000, 3, opponent_track_id=1, opponent_ms=500),
    ]


def test_reception_redirects_existing_pair_once():
    obs, rows = high_ball()
    p, loss, gain = run(obs, rows)
    check(rows)
    assert p['success'] and p['recipient_track_id'] == loss['track_id'] == gain['opponent_track_id'] == 2
    assert p['end_ms'] == loss['start_ms'] == gain['opponent_ms'] == 1200
    assert loss['end_ms'] == gain['start_ms'] == 2000
    assert p['end_xy'] == [11, 5] and p['opponent_ms'] is None
    original = deepcopy(rows)
    assert run(obs, rows) == original
    p['success'] = False
    with pytest.raises(ExchangeError):
        check(rows)


@pytest.mark.parametrize(
    'bad',
    [
        'sender',
        'rival',
        'glance',
        'gap',
        'replay',
        'stop',
        'straight',
        'third',
        'overlap',
        'confirmed',
        'split',
        'ambiguous',
        'missing',
    ],
)
def test_unproven_reception_leaves_all_three_rows_intact(bad):
    obs, rows = high_ball()
    if bad == 'sender':
        obs.runs[0]['ts_start'] = 0.25
    if bad == 'rival':
        obs.runs[1]['ts_end'] = 2.25
    if bad == 'glance':
        obs.pixels[:, 1] = 50
    if bad == 'gap':
        obs.direct[25:29] = False
    if bad == 'replay':
        obs.replays = [(1.1, 1.3)]
    if bad == 'stop':
        obs.stops = [(1.65, 1.8)]
    if bad == 'straight':
        obs.points[:, 0] = 5 + obs.times * 5
    if bad == 'third':
        obs.contacts[22] = 4
    if bad == 'overlap':
        rows.append(event('shot', 'A', 1100, 1))
    if bad == 'confirmed':
        rows[1]['evidence'] = 'control'
    if bad == 'split':
        obs.people[26][4] = obs.people[26].pop(2)
    if bad == 'ambiguous':
        obs.people[24][4] = obs.people[24][2]
    original = deepcopy(rows)
    assert run(obs, rows, TRACKS - {2} if bad == 'missing' else TRACKS) == original


def sideline():
    obs = make_clip()
    obs.stops = [(2.05, 3.8)]
    obs.runs = [
        dict(team='A', role='player', track_id=1, ts_start=1.7, ts_end=2.1),
        dict(team='B', role='player', track_id=4, ts_start=3.75, ts_end=4.8),
    ]
    obs.starts = {(1, 1700): obs.runs[0], (4, 3750): obs.runs[1]}
    obs.ends = {}
    obs.owner = {i: (1, 'A') if i < 43 else (4, 'B') for i in obs.frames if 34 <= i <= 42 or 75 <= i <= 96}
    obs.contacts = {i: 4 for i in range(77, 96)}
    obs.contacts.update({58: 3, 60: 3})
    obs.points[:, 0] = 12
    obs.points[:, 1] = np.interp(obs.times, [0, 1.5, 1.85, 2.1, 3, 3.85], [8, 2.2, 1.2, 0.25, 0.25, 7])
    obs.pixels = np.tile([104, 98], (101, 1))
    obs.people = {
        i: {1: ('A', 'player', (12.3, y), [90, 0, 130, 100]), 2: ('B', 'player', (11.2, y), [70, 0, 105, 100])}
        if i <= 37
        else {3: ('B', 'player', (12, 0.25), [90, 0, 130, 100]), 4: ('B', 'player', (12, 7), [290, 0, 330, 100])}
        for i, (_, y) in enumerate(obs.points)
    }
    return obs, [event('recovery', 'A', 1700, 1, opponent_track_id=2, opponent_ms=1100)]


def test_last_measured_contest_and_distinct_live_gain():
    obs, rows = sideline()
    obs.points[39] = [26, -0.5]  # spurious detection beside the boards
    _, loss, gain = run(obs, rows)
    check(rows)
    assert loss['end_ms'] == 1850 and loss['end_xy'] == [12, 1.2]
    assert (loss['opponent_track_id'], loss['opponent_ms']) == (4, 3850)
    assert (gain['opponent_track_id'], gain['opponent_ms']) == (1, 1700)
    assert obs.stops == [(2.05, 3.8)] and len(run(obs, rows)) == 3
    loss['end_ms'] = gain['start_ms']
    with pytest.raises(ExchangeError):
        check(rows)


@pytest.mark.parametrize(
    'bad',
    [
        'no_carry',
        'short',
        'crowded',
        'opponent',
        'replay',
        'gain',
        'wrong_team',
        'one_touch',
        'other_end',
        'third',
        'duplicate',
        'path',
        'stopped',
    ],
)
def test_a_pause_or_an_apparent_exit_is_insufficient(bad):
    obs, rows = sideline()
    if bad == 'no_carry':
        obs.direct[:30] = False
    if bad == 'short':
        obs.direct[30:32] = False
    if bad == 'crowded':
        obs.people[33][4] = obs.people[33][1]
    if bad == 'opponent':
        obs.contacts[34] = 2
    if bad == 'replay':
        obs.replays = [(2.4, 2.5)]
    if bad == 'gain':
        obs.runs[-1]['ts_end'] = 4.05
    if bad == 'wrong_team':
        obs.people[58][3] = ('A', *obs.people[58][3][1:])
    if bad == 'one_touch':
        del obs.contacts[58]
    if bad == 'other_end':
        obs.points[42:61, 0] += 10
    if bad == 'third':
        obs.contacts[71] = 2
    if bad == 'duplicate':
        rows.append(event('turnover', 'A', 1770, 1))
    if bad == 'path':
        obs.points[70, 0] += 1
    if bad == 'stopped':
        obs.stops.append((3.95, 4.4))
    original = deepcopy(rows)
    assert run(obs, rows) == original
