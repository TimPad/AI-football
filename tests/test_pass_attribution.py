"""Private pass attribution on synthetic clips, with no identity assignments."""

from copy import deepcopy

import numpy as np
import pytest

from aifootball.analytics.exchange import ExchangeError, Limits, _validate_ledger
from aifootball.analytics.pass_attribution import review_pass_attribution
from test_failed_transfer import action
from test_team_transfer import make_clip


def passage(pressing=False):
    obs = make_clip()
    obs.stops = []
    end = 48 if pressing else 26
    obs.runs = [
        dict(team='B', track_id=3, role='player', ts_start=0, ts_end=0.8),
        dict(team='A', track_id=1, role='player', ts_start=1.0, ts_end=end / 20),
        dict(team='B', track_id=2, role='player', ts_start=3, ts_end=4),
    ]
    obs.owner = {i: (1, 'A') for i in range(20, end + 1)}
    obs.points[:, 0] = 2 + 10 * np.minimum(obs.times, 1.8)
    obs.contacts = {20: 1}
    obs.people = {i: {1: ('A', 'player', (12, 3), ())} for i in obs.frames}
    if pressing:
        obs.direct[21:30] = False
        for i in (39, 40, 41):
            obs.contacts[i] = 4
            obs.people[i] = {1: ('A', 'player', (17.6 + (i - 39) * 0.2, 3), ()), 4: ('B', 'player', (20, 3), ())}
    loss = dict(
        action('turnover', 'A', end * 50, 1, 'no_control'), excluded=False, opponent_track_id=2, opponent_ms=3000
    )
    attempt = dict(loss, kind='pass', success=False, end_ms=3000)
    del attempt['evidence']
    incoming = dict(
        action('turnover', 'B', 800, 3, 'no_control'), excluded=False, opponent_track_id=1, opponent_ms=1000
    )
    return obs, [incoming, attempt, loss]


@pytest.mark.parametrize('pressing,proof', [(True, 'pressing'), (False, 'pass_through')])
def test_retain_source_and_reject_invalid_ledger_proof(pressing, proof):
    obs, rows = passage(pressing)
    original = deepcopy(rows)
    for _ in range(2):
        review_pass_attribution(rows, obs)
    original[1]['evidence'] = proof
    assert rows == original
    assert obs.owner[20] == (1, 'A')

    def validate(r):
        _validate_ledger([r], {1, 2, 3}, dict(length_m=40, width_m=20), 5, Limits())

    validate(rows[1])
    for change in (dict(success=True), dict(excluded=True), dict(opponent_ms=3100), dict(kind='turnover')):
        with pytest.raises(ExchangeError):
            validate(rows[1] | change)


@pytest.mark.parametrize(
    'case',
    [
        'turn',
        'accelerate',
        'slow',
        'missing',
        'held',
        'stop',
        'replay',
        'late',
        'keeper',
        'positive',
        'special',
        'loss',
        'mismatch',
        'intervening',
    ],
)
def test_preserve_first_time_pass_or_inconclusive_evidence(case):
    obs, rows = passage()
    if case == 'turn':
        obs.points[21:, 1] += obs.points[21:, 0] - 12
    if case == 'accelerate':
        obs.points[21:, 0] = 12 + 2 * (obs.points[21:, 0] - 12)
    if case == 'slow':
        obs.points[21:, 0] = 12 + 0.5 * (obs.points[21:, 0] - 12)
    if case == 'missing':
        obs.direct[21:25] = False
    if case == 'held':
        obs.contacts[21] = 1
    if case == 'stop':
        obs.stops = [(1.15, 1.2)]
    if case == 'replay':
        obs.replays = [(0.92, 0.98)]
    if case == 'late':
        obs.contacts[26] = 1
    if case == 'keeper':
        obs.runs[1]['role'] = 'goalkeeper'
    if case == 'positive':
        rows[1]['success'] = True
    if case == 'special':
        rows[1]['evidence'] = 'contest_turn'
    if case == 'loss':
        rows[2]['evidence'] = 'control'
    if case == 'mismatch':
        rows[2]['opponent_track_id'] = 3
    if case == 'intervening':
        obs.contacts[25] = 2
    original = deepcopy(rows)
    review_pass_attribution(rows, obs)
    assert rows == original


@pytest.mark.parametrize('case', ['single', 'late_release', 'teammate', 'still', 'return', 'direct', 'prior', 'angle'])
def test_occlusion_alone_cannot_cancel_pass(case):
    obs, rows = passage(True)
    if case == 'single':
        del obs.contacts[40], obs.contacts[41]
    if case == 'late_release':
        obs.contacts[47] = 1
    if case == 'teammate':
        obs.people[40][4] = ('A', 'player', (20, 3), ())
    if case == 'still':
        obs.people[41][1] = obs.people[39][1]
    if case == 'return':
        obs.people[41][1] = ('A', 'player', (19, 3), ())
    if case == 'direct':
        obs.direct[39:42] = False
    if case == 'prior':
        rows[0]['evidence'] = 'control'
    if case == 'angle':
        obs.points[30:33, 1] += obs.points[30:33, 0] - 12
    review_pass_attribution(rows, obs)
    assert 'evidence' not in rows[1]
