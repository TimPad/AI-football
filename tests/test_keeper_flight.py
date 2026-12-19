"""Synthetic control spells, pinhole camera and a lofted ball. No recorded match data."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from aifootball.analytics.exchange import ExchangeError
from aifootball.analytics.keeper_flight import keeper_losses
from aifootball.perception import lofted_ball as flight
from test_loss_review import check, event
from test_team_transfer import make_clip


def scenario():
    obs = make_clip()
    obs.stops = []
    left, keeper = obs.runs
    left.update(xy_end=(12, 3))
    keeper.update(track_id=3, role='goalkeeper', team='B', ts_start=3.0, ts_end=3.5, xy_start=(36, 3))
    mate = dict(track_id=4, role='player', team='B', ts_start=4.0, ts_end=4.5)
    obs.starts = {(3, 3000): keeper, (4, 4000): mate}
    obs.ends = {(1, 500): left}
    obs.owner = {
        i: (1, 'A') if i <= 10 else (3, 'B') if i <= 70 else (4, 'B')
        for i in obs.frames
        if i <= 10 or 60 <= i <= 70 or 80 <= i <= 90
    }
    obs.contacts = {i: j for i, (j, _) in obs.owner.items()}
    for i in obs.frames:
        obs.people[i] = {
            1: ('A', 'player', (12, 3), [40, 0, 80, 100]),
            3: ('B', 'goalkeeper', (36, 3), [440, 0, 480, 100]),
            4: ('B', 'player', (33, 3), [540, 0, 580, 100]),
        }
    pair = dict(opponent_ms=3000, opponent_track_id=3)
    rows = [
        event('pass', 'A', 500, 1, success=False, end_ms=3000, end_xy=[36, 3], **pair),
        event('turnover', 'A', 500, 1, 'no_control', **pair),
        event('recovery', 'B', 3000, 3, opponent_ms=500, opponent_track_id=1),
        event('pass', 'B', 3500, 3, success=True, recipient_track_id=4, end_ms=4000),
    ]
    rows[2]['start_xy'] = [36, 3]
    return obs, rows


def run(obs, rows, points=True):
    def measure(t, frames, release, source, boxes):
        return ({1: [60, 95], 10: [125, 52]}, 1) if points else None

    keeper_losses(rows, obs, {'A': 40, 'B': 0}, measure)


def test_only_existing_loss_changes_once():
    obs, rows = scenario()
    expected = deepcopy(rows)
    expected[1].update(evidence='keeper_flight', end_ms=3000, end_xy=[36, 3])
    run(obs, rows)
    run(obs, rows)
    assert rows == expected
    check(rows)
    for bad in (
        dict(end_ms=3001),
        dict(end_ms=3501, opponent_ms=3501),
        dict(excluded=True),
        dict(end_xy=None),
        dict(kind='recovery'),
    ):
        with pytest.raises(ExchangeError):
            check([dict(rows[1], **bad)])


@pytest.mark.parametrize(
    'bad',
    [
        'pause',
        'replay',
        'pass',
        'shot',
        'gain',
        'onward',
        'short',
        'team',
        'role',
        'touch',
        'body',
        'foot',
        'trajectory',
    ],
)
def test_endpoints_alone_never_prove_a_loss(bad):
    obs, rows = scenario()
    if bad == 'pause':
        obs.stops = [(1, 2)]
    if bad == 'replay':
        obs.replays = [(1, 2)]
    if bad == 'pass':
        rows[0]['excluded'] = True
    if bad == 'shot':
        rows.append(event('shot', 'A', 600, 1))
    if bad == 'gain':
        rows[2]['opponent_track_id'] = 2
    if bad == 'onward':
        rows[-1]['success'] = False
    if bad == 'short':
        obs.starts[3, 3000]['ts_end'] = 3.25
        rows[3]['start_ms'] = 3250
    if bad == 'team':
        obs.starts[3, 3000]['team'] = 'A'
    if bad == 'role':
        obs.starts[3, 3000]['role'] = 'player'
    if bad == 'touch':
        obs.contacts[30] = 4
    if bad == 'body':
        obs.people[19][2] = ('B', 'player', (16, 3), [100, 0, 150, 100])
    if bad == 'foot':
        obs.people[10][1] = ('A', 'player', (12, 3), [140, 0, 180, 100])
    before = deepcopy(rows)
    run(obs, rows, bad != 'trajectory')
    assert rows == before


def trajectory(monkeypatch, bad=None):
    # Camera depression 30 degrees. Court centre is at 20 m optical depth.
    c = np.sqrt(0.75)
    K = np.array([[1100, 0, 960], [0, 1100, 540], [0, 0, 1]])
    floor = np.array([[1, 0, -20], [0, -0.5, 5], [0, c, 20 - 10 * c]])
    venue = SimpleNamespace(H=np.linalg.inv(K @ floor), length_m=40, width_m=20)
    t = np.arange(75) / 25
    H = np.tile(venue.H, (len(t), 1, 1))

    def point(x, z):
        pixel = K @ [x - 20, -c * z, 20 - 0.5 * z]
        return pixel[:2] / pixel[2]

    raw = {0: point(10, flight.R), 3: point(10, flight.R)}
    boxes = {}
    for i in range(10, len(t)):
        u, v = t[i] - 0.32, t[i] - 2.12
        if 16 <= i <= 30:
            continue
        if v <= 0:
            x = 10 + 12 * u
            z = flight.R + (0 if bad == 'flat' else 4.905) * u * (1.8 - u)
        else:
            x = 31.6 + 7 * min(v, 0.36)
            z = flight.R + 4.4 * min(v, 0.36) - 4.905 * min(v, 0.36) ** 2
        raw[i] = point(x, z)
        if i >= 49:
            goal = point(34.12, flight.R)
            boxes[i] = [goal[0] + 3, goal[1] - 120, goal[0] + 37, goal[1] + 4]
    if bad == 'bounce':
        del raw[53]
    if bad == 'offscreen':
        for i in range(64, 72):
            del raw[i]
    if bad == 'jump':
        raw[58] = raw[58] + [210, 0]

    def disks(video, ts, centers, radii, air):
        fresh = np.ones(len(ts), bool)
        if bad == 'repeat':
            fresh[53] = False
        return (
            {i: point(10 + 12 * (t[i] - 0.32), flight.R + 4.905 * (t[i] - 0.32) * (2.12 - t[i])) for i in range(16, 31)}
            if bad != 'gap'
            else {}
        ), fresh

    monkeypatch.setattr(flight, '_disks', disks)
    monkeypatch.setattr(flight, '_rolling', lambda *args: {i: point(10, flight.R) for i in range(9)})
    return flight._measure(None, t, H, raw, 0.4, (10, 10), boxes, venue)


def test_remeasured_ballistic_arc_reaches_keeper(monkeypatch):
    points, kick = trajectory(monkeypatch)
    assert kick == 8 and 53 in points and 28 in points


@pytest.mark.parametrize('bad', ['gap', 'repeat', 'flat', 'jump', 'offscreen', 'bounce'])
def test_unconfirmed_flight_is_rejected(monkeypatch, bad):
    assert trajectory(monkeypatch, bad) is None


def test_search_hint_requires_real_contour(monkeypatch):
    y, x = np.indices((96, 96))
    images = np.zeros((3, 96, 96), np.uint8)
    images[:2, (x - 48) ** 2 + (y - 48) ** 2 <= 36] = 225
    monkeypatch.setattr(flight, '_tiles', lambda *args: (images, np.array([True, False, True])))
    points, _ = flight._disks(None, np.arange(3), np.full((3, 2), 90.0), np.full(3, 6.0), np.ones(3, bool))
    assert set(points) == {0}


def test_sole_without_ball_color_is_not_a_rolling_ball(monkeypatch):
    y, x = np.indices((120, 120))
    disk = (x - 60) ** 2 + (y - 60) ** 2 <= 36
    shoe = np.full((120, 120, 3), 80, np.uint8)
    shoe[disk] = (240, 240, 240)
    ball = shoe.copy()
    ball[disk] = (225, 180, 120)
    monkeypatch.setattr(flight, '_crops', lambda *args: [(0, (0, 0), ball), (1, (0, 0), shoe)])
    points = flight._rolling(None, np.arange(2), None, np.full((2, 2), 60.0), np.full(2, 12.0), None)
    assert set(points) == {0}
    assert points[0] == pytest.approx((60, 60))


@pytest.mark.parametrize('bad', ['different_clock', 'singular', 'missing', 'time_gap'])
def test_registration_must_cover_the_actual_video_clock(bad):
    import polars as pl

    t = np.arange(12) / 25
    frames = list(range(len(t)))
    if bad == 'time_gap':
        t[6:] += 0.2
    reg = pl.DataFrame(
        dict(
            frame_id=frames,
            ts=t + 0.02 if bad == 'different_clock' else t,
            **{f'h{i}': np.full(len(t), float(i in (0, 4, 8) and bad != 'singular')) for i in range(9)},
        )
    )
    if bad == 'missing':
        reg = reg.slice(1)
    assert flight.measure_flight(None, reg, SimpleNamespace(H=np.eye(3)), None, t, frames, 0.1, (0, 0), {}) is None
