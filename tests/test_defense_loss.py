"""One-sided synthetic play. No roster or video labels in detection."""

from copy import deepcopy

import numpy as np
import pytest

from aifootball.analytics.defense_loss import link_defense_losses
from aifootball.analytics.exchange import ExchangeError
from test_loss_review import check, event
from test_team_transfer import make_clip


def play():
    obs = make_clip()
    obs.stops = []
    obs.runs[1]['team'] = 'B'
    obs.owner = {i: (j, 'A' if j == 1 else 'B') for i, j in obs.contacts.items()}
    obs.pixels = np.full((len(obs.times), 2), 50)
    for i in obs.frames:
        obs.people[i] = {j: (team, 'player', (x, 3), [40, 0, 60, 50]) for j, team, x in [(1, 'A', 12), (2, 'B', 17)]}
    return obs, [event('interception', 'B', 1100, 2, 'defense')]


def apply(obs, rows, changes=(), control=1100):
    def make(kind, team, ms, track, proof):
        row = event(kind, team, ms, track, proof)
        row['excluded'] = obs.blocked(ms / 1000, ms / 1000)
        return row

    defenses = [(r, max(r['start_ms'], control)) for r in rows if r.get('evidence') == 'defense']
    link_defense_losses(rows, obs, make, {1, 2, 3}, defenses, changes, 40, 20)
    rows.sort(key=lambda r: r['start_ms'])
    return rows


def test_loss_points_to_existing_defense_without_adding_a_recovery():
    obs, rows = play()
    loss, defense = apply(obs, rows)
    assert loss['kind'] == 'turnover' and loss['evidence'] == 'defense_loss'
    assert loss['start_ms'] == defense['opponent_ms'] == 500
    assert loss['end_ms'] == loss['opponent_ms'] == defense['start_ms'] == 1100
    assert defense['opponent_track_id'] == loss['track_id'] == 1
    assert loss['opponent_track_id'] == 2 and loss['end_xy'] == [17, 3]
    check(rows)
    before = deepcopy(rows)
    assert apply(obs, rows) == before
    for patch in [
        dict(excluded=True),
        dict(end_ms=1000),
        dict(start_xy=None),
        dict(opponent_track_id=None, opponent_ms=None),
    ]:
        with pytest.raises(ExchangeError):
            check([loss | patch, defense])


@pytest.mark.parametrize(
    'bad',
    [
        'third',
        'replay',
        'shot',
        'duplicate',
        'pause',
        'late',
        'short',
        'two',
        'missing',
        'other_side',
        'pickup',
        'excluded',
    ],
)
def test_unconfirmed_or_competing_changes_are_not_counted(bad):
    obs, rows = play()
    if bad == 'third':
        obs.contacts[16] = 3
    if bad == 'replay':
        obs.replays = [(0.35, 0.8)]
    if bad == 'shot':
        rows.append(event('shot', 'A', 600, 1, on_target=True))
    if bad == 'duplicate':
        rows.append(event('turnover', 'A', 430, 1, 'control', end_ms=1150))
    if bad == 'pause':
        obs.stops = [(0.8, 1)]
    if bad == 'late':
        obs.runs[0]['ts_end'] = 0.15
    if bad == 'short':
        obs.runs[1]['ts_end'] = 1.35
        obs.contacts = {i: j for i, j in obs.contacts.items() if i <= 27}
    if bad == 'two':
        rows.append(event('tackle', 'B', 1150, 2, 'defense', success=True))
    if bad == 'missing':
        obs.contacts = {}
    if bad == 'other_side':
        rows[0]['team'] = 'A'
    if bad == 'pickup':
        rows[0]['kind'] = 'pickup'
    if bad == 'excluded':
        rows[0]['excluded'] = True
    before = deepcopy(rows)
    apply(obs, rows)
    assert rows == sorted(before, key=lambda r: r['start_ms'])


def test_control_after_tackle_is_separate_from_first_contact():
    obs, rows = play()
    rows[0].update(kind='tackle', success=True, start_ms=800, end_ms=800)
    loss, defense = apply(obs, rows)
    assert defense['start_ms'] == 800 and loss['end_ms'] == 1100
    check(rows)


def test_stale_owner_needs_a_full_series_of_direct_winning_contacts():
    obs, rows = play()
    obs.runs.pop()
    obs.runs[0]['ts_end'] = 1.7
    obs.owner = {i: (1, 'A') for i in obs.frames}
    assert len(apply(obs, rows)) == 2


def test_pressure_must_match_both_tracks_and_control_time():
    obs, rows = play()
    rows[0].update(kind='tackle', success=True, track_id=None)
    obs.contacts = {i: j for i, j in obs.contacts.items() if i == 8 or j == 2}
    change = dict(old=1, new=2, team='B', start_s=1.1)
    for patch in [dict(old=3), dict(new=3), dict(team='A'), dict(start_s=1.9)]:
        assert len(apply(obs, rows, [change | patch])) == 1
    loss, defense = apply(obs, rows, [change])
    assert defense['track_id'] is None and loss['opponent_track_id'] == 2
    check(rows)


def test_intercepted_kick_in_needs_live_onward_pass():
    obs, rows = play()
    obs.stops = [(0, 0.95)]
    assert len(apply(obs, rows)) == 1
    rows.append(event('pass', 'B', 1700, 2, success=True, recipient_track_id=3, end_ms=2050))
    obs.replays = [(0.8, 0.85)]
    assert len(apply(obs, rows)) == 2
    obs.replays = []
    loss, _, _ = apply(obs, rows)
    assert not loss['excluded'] and obs.stops == [(0, 0.95)]
    check(rows)
