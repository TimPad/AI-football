"""Private ledger. A failed transfer needs separate evidence of the gain."""

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.exchange import ExchangeError, Limits, _validate_ledger
from aifootball.analytics.failed_transfer import _contest, _record, recover_crosses
from aifootball.perception.contest_ball import _rim, _views
from test_team_transfer import make_clip


def action(kind, team, start, j, proof):
    return dict(
        period=1,
        kind=kind,
        team=team,
        track_id=j,
        start_ms=start,
        end_ms=start,
        start_xy=None,
        end_xy=None,
        direction='unknown',
        sequence=None,
        recipient_track_id=None,
        opponent_track_id=None,
        opponent_ms=None,
        success=None,
        on_target=None,
        confidence=None,
        excluded=True,
        evidence=proof,
    )


def cross(bad=None):
    obs = make_clip()
    obs.runs[0]['ts_end'] = 0.55
    obs.ends = {(1, 550): obs.runs[0]}
    obs.stops = [(0.0, 1.55)]
    obs.points[:12] = [5.0, 0.30]
    obs.points[12:] = [1.2, 9.0]
    obs.contacts = {i: 1 for i in range(11)}
    obs.contacts.update({20: 2, 21: 2})
    obs.owner = {i: (j, 'A' if j == 1 else 'B') for i, j in obs.contacts.items()}
    obs.owner[11] = (1, 'A')
    obs.people = {i: {1: ('A', 'player', (5.0, 0.30), [300, 20, 345, 110])} for i in obs.frames}
    for i in (20, 21):
        obs.people[i][2] = ('B', 'player', (1.2, 9.0), [80, 0, 120, 100])
    obs.pixels = np.full((101, 2), np.nan)
    raw = []
    for i in range(32, 40):
        x = 200 + 6 * i
        obs.people[i][3] = ('B', 'goalkeeper', (1.0, 8.0), [x - 20, 25, x + 20, 125])
        obs.pixels[i] = [x, 81]
        raw.append(dict(frame_id=i, cls='ball', conf=0.8, x1=x - 6, x2=x + 6, y1=69, y2=81))
    shot = dict(action('shot', 'A', 550, 1, 'restart_cross'), on_target=False, excluded=False)
    if bad == 'short':
        raw = raw[:6]
    if bad == 'weak':
        raw[-2]['conf'] = 0.24
        raw[-1]['conf'] = 0.24
    if bad == 'keeper_changed':
        for i in range(36, 40):
            obs.people[i][4] = obs.people[i].pop(3)
    if bad == 'replay':
        obs.replays = [(0.91, 0.97)]
    if bad == 'deflection_only':
        obs.owner.pop(20)
    if bad == 'team':
        for i in range(32, 40):
            obs.people[i][3] = ('A', *obs.people[i][3][1:])
    if bad == 'stopped':
        obs.stops = [(0, 2.1)]
    if bad == 'other_touch':
        obs.contacts[23] = 4
    if bad == 'shot':
        shot['on_target'] = True
    rows = [shot]
    for _ in range(2):
        recover_crosses(rows, obs, action, pl.DataFrame(raw), {'A': 0, 'B': 40}, 20, {1, 2, 3, 4}, 0.25)
    return rows[1:]


def test_cross_is_not_a_shot_and_gain_is_later_than_deflection():
    attempt, loss, gain = cross()
    assert attempt['kind'] == 'pass' and attempt['success'] is False
    assert attempt['start_ms'] == loss['start_ms'] == gain['opponent_ms'] == 500
    assert loss['end_ms'] == attempt['end_ms'] == 1000
    assert gain['start_ms'] == loss['opponent_ms'] == 1600
    assert gain['track_id'] == loss['opponent_track_id'] == 3
    assert gain['team'] == 'B' and gain['opponent_track_id'] == 1


@pytest.mark.parametrize(
    'bad', ['short', 'weak', 'keeper_changed', 'team', 'replay', 'deflection_only', 'stopped', 'other_touch', 'shot']
)
def test_unconfirmed_cross(bad):
    assert not cross(bad)


def contest(bad=None):
    ids = list(range(18))
    ts = np.array(ids) * 0.05
    people = {i: {1: ('A', 'player', (0.0, 2.0)), 2: ('B', 'player', (3.0, 2.0))} for i in ids}
    x = np.interp(ts, [0, 0.5, 0.85], [0.2, 3.8, 2.4])
    hits = {0: 1, 1: 1, **{i: 2 for i in range(6, 18) if i != 10}}
    if bad == 'straight':
        x[11:] = np.linspace(3.9, 4.5, 7)
    if bad == 'rival':
        people[11][3] = ('A', 'player', (x[11], 2.0))
    if bad == 'different':
        hits[10] = 3
    if bad == 'early':
        hits = {i: j for i, j in hits.items() if i <= 10}
    if bad == 'return':
        hits[12] = 1
    if bad == 'held':
        for i in ids:
            people[i][1] = ('A', 'player', (1.35, 2.0))
    samples = {i: (np.array([v, 2.0]), None) for i, v in enumerate(x)}
    if bad == 'gap':
        for i in range(10, 13):
            samples.pop(i)
    if bad == 'short':
        samples = {i: p for i, p in samples.items() if i < 13}
    if bad == 'sparse':
        hits = {i: j for i, j in hits.items() if i < 2 or i % 2 == 0}
    return _contest(samples, ts, ids, people, hits, 1, 2)


def test_lost_ball_needs_sustained_contacts_and_reversal():
    t, point = contest()
    assert t == pytest.approx(0.55) and point == [3.6, 2.0]


@pytest.mark.parametrize('bad', ['straight', 'rival', 'different', 'early', 'return', 'held', 'gap', 'short', 'sparse'])
def test_unconfirmed_contest(bad):
    assert contest(bad) is None


@pytest.mark.parametrize('proof', ['contest_turn', 'cross_claim'])
def test_exchange_requires_unsuccessful_pass_and_paired_times(proof):
    rows = []
    _record(rows, action, (1, 'A'), 0.4, 1, [5.0, 2.0], (2, 'B'), 1.1, proof)

    def validate():
        _validate_ledger(rows, {1, 2}, dict(length_m=40, width_m=20), 3, Limits())

    validate()
    for r, key, value in zip(rows, ['success', 'opponent_ms', 'opponent_ms'], [True, 410, 1110], strict=True):
        old = r[key]
        r[key] = value
        with pytest.raises(ExchangeError):
            validate()
        r[key] = old


def test_native_rim_is_required_for_scaled_views():
    image = np.full((640, 640, 3), [50, 80, 120], dtype=np.uint8)
    y, x = np.ogrid[:640, :640]
    center = np.array([321.0, 319.0])
    assert _rim(image, center, 12.0) is None
    image[(x - 320) ** 2 + (y - 320) ** 2 <= 12**2] = [180, 160, 150]
    assert np.linalg.norm(_rim(image, center, 12.0) - center) < 4
    assert _rim(image, center, 25.0) is None
    assert all(c.shape == (320, 320, 3) for _, _, c in _views(image))
