"""Small synthetic clips on one uncut clock."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.action_evidence import FILE, fingerprint, specialist_evidence
from aifootball.analytics.action_review import Observations, _restart_losses
from aifootball.analytics.exchange import ExchangeError
from aifootball.analytics.shot_review import held_arrival, review_shots


def test_separate_detector_input_is_bound_to_source_periods_and_tracking(tmp_path):
    path = tmp_path / FILE
    video = tmp_path / 'camera'
    video.write_bytes(b'camera')
    tracks = tmp_path / 'tracks.parquet'
    tracks.write_bytes(b'tracks')
    spans = [(0, 20)]
    assert specialist_evidence(tmp_path, video, spans) is None
    row = dict(team='A', kind='tackle', ms=1000, control_ms=2200, track=4)
    data = dict(source=fingerprint(tmp_path, video, spans), periods=[[row]], version='defense-lineblock-1')
    path.write_text(json.dumps(data))
    assert specialist_evidence(tmp_path, video, spans) == [[row]]
    with pytest.raises(ExchangeError):
        specialist_evidence(tmp_path, video, [(1, 20)])
    tracks.write_bytes(b'changed')
    with pytest.raises(ExchangeError):
        specialist_evidence(tmp_path, video, spans)
    tracks.write_bytes(b'tracks')
    for records in [[row, row], [dict(row, player_id='provided')], [dict(row, ms=20000)], [dict(row, control_ms=0)]]:
        path.write_text(json.dumps(dict(data, periods=[records])))
        with pytest.raises(ExchangeError):
            specialist_evidence(tmp_path, video, spans)


def observations():
    obs = Observations.__new__(Observations)
    obs.times = np.arange(31) / 20
    obs.frames = list(range(len(obs.times)))
    obs.direct = np.ones(len(obs.times), bool)
    obs.stops = []
    obs.replays = []
    obs.owner = {i: (1, 'A') if i <= 8 else (2, 'B') for i in obs.frames}
    obs.people = {i: {1: (), 2: ()} for i in obs.frames}
    obs.contacts = {i: s[0] for i, s in obs.owner.items()}
    obs.ends = {(1, 400): dict(track_id=1, ts_start=0.0, ts_end=0.4, team='A')}
    obs.starts = {(2, 700): dict(track_id=2, ts_start=0.7, ts_end=1.0, team='B')}
    return obs


def test_transfer_requires_real_control_and_allows_opposing_relay():
    obs = observations()
    change = dict(track_id=1, start_ms=400, opponent_track_id=2, opponent_ms=700, team='A')
    obs.owner[10] = 3, 'B'
    assert obs.change(change)
    obs.owner[10] = 3, 'A'
    assert not obs.change(change)
    obs.owner[10] = 3, 'B'
    obs.stops = [(0.5, 0.51)]
    assert not obs.change(change)
    obs.stops = []
    obs.direct[20] = False
    assert not obs.change(change)
    obs.direct[20] = True
    obs.direct[16:19] = False
    assert not obs.change(change)


def test_pixel_catch_requires_a_fast_arrival_and_braking_inside_box():
    def samples(x):
        return [(i * 0.04, np.array([p, 0.1])) for i, p in enumerate(x)]

    assert held_arrival(samples([1.5, 1.2, 0.9, 0.6, 0.3, 0.12, 0.10, 0.10, 0.10])) is not None
    assert held_arrival(samples([1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9])) is None
    assert held_arrival(samples([0.3] * 12)) is None
    assert held_arrival(samples([1.5, 1.2, 0.9, 0.6, 0.3])) is None


def action(kind, team, ms, track, evidence):
    return dict(kind=kind, team=team, start_ms=ms, track_id=track, evidence=evidence, excluded=False)


def test_contact_suppresses_duplicate_alert_but_preserves_a_second_shot():
    obs = SimpleNamespace(blocked=lambda *a, **kw: False, range=lambda *_: [], runs=[])
    raw = pl.DataFrame(
        schema=dict(
            frame_id=pl.Int32, cls=pl.String, conf=pl.Float32, **dict.fromkeys(['x1', 'y1', 'x2', 'y2'], pl.Float32)
        )
    )

    def run(times):
        rows = [dict(action('shot', 'A', t, 3, None), on_target=False) for t in times]
        evidence = [dict(kind='save', team='B', ms=t) for t in (550, 1450)]
        return review_shots(rows, obs, raw, action, evidence, {}, 20)

    assert len(run([200])) == 2
    result = run([200, 1200])
    assert len(result) == 4 and all(s['on_target'] for s in result[:2])


@pytest.mark.parametrize('case', ['restart', 'through_goal', 'no_control', 'received', 'same_side', 'replay'])
def test_boundary_exit_requires_independent_restart(case):
    obs = observations()
    obs.stops = [(0.85, 1)]
    obs.runs = [
        dict(role='goalkeeper', team='A' if case == 'same_side' else 'B', ts_start=1.05, ts_end=1.50, track_id=2)
    ]
    obs.points = np.array([[7.0, 6.0]] * 31)
    obs.points[14:16] = [1, 6]
    obs.points[16] = [-0.4, 10 if case == 'through_goal' else 6]
    obs.contacts = {i: j for i, j in obs.contacts.items() if i <= 8 or i >= 21}
    if case == 'received':
        obs.contacts[14] = 4
    if case == 'no_control':
        obs.direct[24:] = False
    if case == 'replay':
        obs.replays = [(0.92, 0.94)]
    rows = [
        dict(
            action('pass', 'A', 400, 1, None),
            success=True,
            end_ms=700,
            recipient_track_id=4,
            start_xy=[6, 6],
            end_xy=[1, 6],
        )
    ]
    _restart_losses(rows, obs, action, {'A': 0, 'B': 40}, 20)
    if case == 'restart':
        assert [x['kind'] for x in rows] == ['pass', 'turnover', 'recovery']
        assert rows[0]['recipient_track_id'] is None and not rows[0]['success']
        assert rows[1]['end_ms'] == 750 and rows[1]['opponent_ms'] == 1050
    else:
        assert len(rows) == 1 and rows[0]['success']


def test_relay_requires_a_separate_defensive_action_or_onward_pass():
    obs = observations()
    change = dict(track_id=1, start_ms=400, opponent_track_id=2, opponent_ms=700, team='A')
    hint = action('interception', 'B', 650, 4, None)
    assert not obs.relay(change, [hint])
    hit = dict(hint, evidence='defense')
    assert obs.relay(change, [hit])
    assert not obs.relay(change, [hit, dict(hit, track_id=5)])
    onward = dict(action('pass', 'B', 1000, 2, None), success=True)
    assert obs.relay(change, [onward])
    assert not obs.relay(change, [dict(onward, success=False)])
    obs.contacts[10] = 3
    obs.people[10][3] = ('A',)
    assert not obs.relay(change, [hit])
    assert not obs.relay(change, [onward])


def test_interception_confirmed_by_direct_detector_stays_unnamed_on_conflict():
    obs = observations()
    obs.direct[:] = False
    e = dict(kind='interception', team='A', ms=1000, control_ms=1000, track=None)
    touch = dict(team='A', track_id=7, start_s=1.0)
    assert obs.defender(e, [touch]) == 7
    assert obs.defender(e, [dict(touch, team='B')]) is None
    assert obs.defender(e, [touch, dict(touch, track_id=8)]) is None


def test_release_is_unique_and_needs_an_observed_attacking_foot():
    from aifootball.analytics.shot_review import _release

    obs = observations()
    obs.points = np.array([[20 + 15 * t, 10] for t in obs.times])
    obs.pixels = np.array([[40, 100]] * len(obs.times))
    obs.people = {i: {} for i in obs.frames}
    player = ('A', 'player', (26.0, 10.0), (10.0, 0.0, 60.0, 100.0))
    obs.people[8][1] = player
    obs.runs = [dict(track_id=j, team='A', ts_start=0.0, ts_end=0.4) for j in (1, 2)]
    assert _release(obs, 'A', 1.2, 40, 20) == (1, 400)
    obs.people[8][2] = player
    assert _release(obs, 'A', 1.2, 40, 20) is None
    del obs.people[8][2]
    obs.direct[8] = False
    assert _release(obs, 'A', 1.2, 40, 20) is None
