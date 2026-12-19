"""Synthetic transfers with observed time and control independent of the ball flight."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.action_review import Observations
from aifootball.analytics.team_transfer import _sideline, recover_transfers


def make_clip():
    obs = Observations.__new__(Observations)
    obs.times = np.arange(101) / 20
    obs.frames = list(range(len(obs.times)))
    obs.stops = [(0, 1.25)]
    obs.replays = []
    obs.direct = np.ones(len(obs.times), bool)
    obs.points = np.column_stack((np.interp(obs.times, [0.5, 1.1], [12, 17]), np.full(len(obs.times), 3.0)))
    obs.people = {i: {1: (), 2: ()} for i in obs.frames}
    obs.owner = {i: (1 if i <= 10 else 2, 'A') for i in obs.frames if i <= 10 or 22 <= i <= 34}
    obs.contacts = {i: s[0] for i, s in obs.owner.items()}
    obs.runs = [
        dict(track_id=1, team='A', role='player', ts_start=0.0, ts_end=0.5),
        dict(track_id=2, team='A', role='player', ts_start=1.1, ts_end=1.7),
    ]
    return obs


def recover(obs, rows=None):
    if rows is None:
        rows = []

    def action(kind, team, ms, track, evidence):
        return dict(kind=kind, team=team, track_id=track, start_ms=ms, end_ms=ms, excluded=True, evidence=evidence)

    recover_transfers(rows, obs, action, {1, 2}, {'A': 40, 'B': 0}, 40.0, 20.0)
    return rows


def test_resume_does_not_change_pause_and_is_idempotent():
    obs = make_clip()
    rows = recover(obs)
    assert len(rows) == 1 and rows[0]['success'] and not rows[0]['excluded']
    assert (rows[0]['start_ms'], rows[0]['end_ms'], rows[0]['recipient_track_id']) == (500, 1100, 2)
    assert obs.stops == [(0, 1.25)]
    assert len(recover(obs, rows)) == 1


@pytest.mark.parametrize(
    'bad', ['replay', 'still_stopped', 'third', 'gap', 'short', 'short_receiver', 'reversal', 'other', 'own_corner']
)
def test_unproven_transfers_are_not_added(bad):
    obs = make_clip()
    if bad == 'replay':
        obs.replays = [(0.7, 0.9)]
    if bad == 'still_stopped':
        obs.stops = [(0, 3)]
    if bad == 'third':
        obs.contacts[18] = 3
    if bad == 'gap':
        obs.direct[12:21] = False
    if bad == 'short':
        obs.runs[0]['ts_start'] = 0.25
    if bad == 'short_receiver':
        obs.runs[1]['ts_end'] = 1.35
    if bad == 'reversal':
        obs.points[15, 0] -= 0.8
    if bad == 'other':
        obs.runs[1]['team'] = 'B'
    if bad == 'own_corner':
        obs.points -= np.array([11, 2])
    assert not recover(obs)


def test_corner_exit_requires_carrier_and_opposing_keeper():
    obs = make_clip()
    obs.runs[0].update(ts_end=2.0)
    obs.runs[1].update(role='goalkeeper', team='B', ts_start=3.0, ts_end=4.0)
    obs.stops = [(1.9, 3.8)]
    obs.points[:, 0] = np.interp(obs.times, [0.6, 2.1], [34, 39.5])
    obs.points[:, 1] = np.interp(obs.times, [0.6, 2.1], [19, 20.3])
    obs.owner = {i: (1, 'A') if i <= 40 else (2, 'B') for i in obs.frames if i <= 40 or 60 <= i <= 80}
    obs.contacts = {i: r[0] for i, r in obs.owner.items() if i <= 12 or i >= 60}
    loss, gain = recover(obs)
    assert loss['kind'] == 'turnover' and loss['opponent_ms'] == gain['start_ms']
    assert gain['kind'] == 'recovery' and gain['opponent_ms'] == loss['start_ms']
    assert loss['start_ms'] < loss['end_ms'] < gain['start_ms']
    obs.replays = [(1.8, 2.3)]
    assert not recover(obs)
    obs.replays = []
    obs.runs[1]['role'] = 'player'
    assert not recover(obs)
    obs.runs[1]['role'] = 'goalkeeper'
    obs.points[:, 1] = 19.9
    assert not recover(obs)


def test_kick_in_needs_continuous_boxes_and_exclusive_contact():
    # A stationary ball on the line while the taker is briefly outside the pitch mask.
    obs = make_clip()
    a, b = obs.runs
    a['frame_end'] = 10
    obs.points[:, 1] = 0.0
    obs.pixels = np.tile([960.0, 540.0], (len(obs.times), 1))
    obs.pixels[19:, 0] += 20
    obs.people = {i: {} for i in obs.frames}
    obs.people[20][1] = ('A', 'player', (0, 0), [940, 440, 980, 540])
    frames = np.arange(10, 21, dtype=np.int32)
    tracks = pl.DataFrame(dict(frame_id=frames, ts=obs.times[frames])).with_columns(
        track_id=1,
        team=pl.lit('A'),
        role=pl.lit('player'),
        in_pitch=pl.col('frame_id').is_in([10, 20]),
        x1=940,
        x2=980,
        y1=440,
        y2=540,
    )
    x = obs.pixels[frames, 0]
    raw = pl.DataFrame(dict(frame_id=frames, x1=x - 6, x2=x + 6)).with_columns(cls=pl.lit('ball'), y1=528, y2=540)
    K = np.array([[1200, 0, 960], [0, 1200, 540], [0, 0, 1]])
    floor = np.array([[1, 0, 0], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    venue = SimpleNamespace(H=np.linalg.inv(K @ floor))
    reg = tracks.select('frame_id').with_columns(
        status=pl.lit('ok'), **{f'h{i}': v for i, v in enumerate(np.eye(3).flat)}
    )

    def verify(boxes):
        return _sideline(obs, boxes, raw, reg, venue, a, b, [22, 23], 20)

    assert verify(tracks) == (19, [22, 23])
    assert (
        verify(
            tracks.with_columns(
                x1=pl.when(pl.col('frame_id') == 16).then(1100).otherwise(940),
                x2=pl.when(pl.col('frame_id') == 16).then(1140).otherwise(980),
            )
        )
        is None
    )
    obs.people[19][2] = ('A', 'player', (0, 0), [960, 440, 1000, 540])
    assert verify(tracks) is None
