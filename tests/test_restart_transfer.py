"""Restarts on one synthetic clock. No source frames or assigned players."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.action_review import Observations
from aifootball.analytics.exchange import ExchangeError, Limits, _validate_ledger
from aifootball.analytics.restart_transfer import recover_restarts
from aifootball.perception import restart_ball
from aifootball.perception.restart_ball import _locate
from test_failed_transfer import action


def setup_clip(line):
    obs = Observations.__new__(Observations)
    t = obs.times = np.arange(121) / 25
    obs.frames = list(range(len(t)))
    obs.direct = np.ones(len(t), bool)
    obs.stops = [(0, 3.4)]
    obs.replays = []
    obs.runs = [
        dict(track_id=j, team='A', role='player', ts_start=t[a], ts_end=t[b])
        for j, a, b in [(1, 0, 35), (2, 60, 76), (3, 93, 115)]
    ]
    obs.owner = {i: (r['track_id'], 'A') for r in obs.runs for i in obs.range(r['ts_start'], r['ts_end'])}
    obs.contacts = {i: j for i, (j, _) in obs.owner.items()}
    xy = obs.points = np.tile([20.0, 10.0], (len(t), 1))
    obs.pixels = np.tile([500.0, 800.0], (len(t), 1))
    box = [425.0, 600.0, 575.0, 800.0]
    if line:
        xy[:, 1] = np.interp(t, [1.8, 2.4], [19.6, 14.2])
        obs.runs[0]['team'] = 'B'
        obs.runs[0]['ts_end'] = 0.80
        obs.direct[21:45] = False
        obs.owner = {i: q for i, q in obs.owner.items() if i >= 60}
        obs.contacts = {i: v[0] for i, v in obs.owner.items()}
        samples = {i: (np.array([20.0, 19.90]), np.array([500.0, 800.0])) for i in range(34, 44)}
    else:
        xy[:, 0] = np.interp(t, [1.28, 1.64, 2.04], [20.0, 16.4, 14.4])
        obs.pixels[41] = [55.0, 800.0]
        obs.direct[30:34] = False
        obs.direct[42:60] = False
        samples = {i: (xy[i].copy(), obs.pixels[i]) for i in range(32, 42)}
    xy[:, 0] += np.interp(t, [t[76], t[93]], [0, 6])
    obs.people = {i: {} for i in obs.frames}
    for i in obs.frames:
        if not line or i >= 55:
            obs.people[i][1] = ('A', 'player', (20.0, 10.0), box)
        if i >= 51:
            obs.people[i][2] = ('A', 'player', tuple(xy[60]), [850.0, 600.0, 995.0, 800.0])
        if i >= 85:
            obs.people[i][3] = ('A', 'player', tuple(xy[93]), [1150.0, 600.0, 1295.0, 800.0])
    tr = pl.DataFrame(
        [
            dict(
                frame_id=i,
                ts=t[i],
                track_id=1,
                role='player',
                team='A',
                in_pitch=i >= 55 or not line,
                x1=425.0,
                y1=600.0,
                x2=575.0,
                y2=800.0,
            )
            for i in obs.frames
        ]
    )
    return obs, tr, samples


def calculate(obs, tr, samples, rows=None):
    if rows is None:
        rows = []

    def measure(a, b, center, *, sideline, launch=None):
        return obs.times, obs.frames, samples

    recover_restarts(rows, obs, action, tr, {1, 2, 3}, 40, 20, measure)
    return rows


@pytest.mark.parametrize('line', [True, False])
def test_one_complete_pass_before_confirmed_continuation(line):
    obs, tr, samples = setup_clip(line)
    before = deepcopy(obs.owner)
    rows = calculate(obs, tr, samples)
    assert len(rows) == 1
    row = rows[0]
    assert (row['start_ms'], row['end_ms']) == (1800 if line else 1280, 2400)
    assert row['evidence'] == ('kick_in_return' if line else 'kickoff')
    assert row['success'] and not row['excluded'] and row['recipient_track_id'] == 2
    assert row['sequence'] is None and obs.stops == [(0, 3.4)] and before == obs.owner
    assert len(calculate(obs, tr, samples, rows)) == 1

    def validate(r):
        _validate_ledger([r], {1, 2, 3}, dict(length_m=40, width_m=20), 5, Limits())

    validate(row)
    for bad in (
        dict(success=False),
        dict(recipient_track_id=None),
        dict(end_ms=4000),
        dict(end_ms=row['start_ms'] + 250),
        dict(sequence=2),
        dict(excluded=True),
    ):
        with pytest.raises(ExchangeError):
            validate(row | bad)


@pytest.mark.parametrize('line', [True, False])
@pytest.mark.parametrize(
    'case', ['replay', 'short', 'gap', 'stopped', 'opponent', 'lost', 'new_pause', 'no_receipt', 'occupied']
)
def test_evidence_must_cover_the_restart_and_next_play(line, case):
    obs, tr, samples = setup_clip(line)
    rows = []
    if case == 'replay':
        obs.replays = [(1, 1.31)]
    if case == 'short':
        samples = dict(list(samples.items())[:8])
    if case == 'gap':
        samples = dict(list(samples.items())[:2] + list(samples.items())[6:])
    if case == 'stopped':
        obs.stops = [(0, 4.7)]
    if case == 'opponent':
        obs.runs[-1]['team'] = 'B'
    if case == 'lost':
        obs.contacts[85] = 4
    if case == 'new_pause':
        obs.stops.append((3.45, 3.51))
    if case == 'no_receipt':
        obs.direct[60:75] = False
    if case == 'occupied':
        rows = [dict(action('shot', 'A', 2000, 1, 'held'), excluded=False)]
    before = deepcopy(rows)
    assert calculate(obs, tr, samples, rows) == before


@pytest.mark.parametrize('case', ['missing', 'switch', 'jump', 'second', 'outside', 'wide', 'moving', 'identity'])
def test_kick_in_requires_one_continuous_returning_taker_and_stationary_ball(case):
    obs, tr, samples = setup_clip(True)
    if case == 'missing':
        tr = tr.filter(pl.col('frame_id') != 50)
    if case == 'switch':
        tr[46, 'team'] = 'B'
    if case == 'jump':
        tr[51, 'x1'] = 750.0
        tr[51, 'x2'] = 900.0
    if case == 'second':
        tr = pl.concat([tr, tr.with_columns(track_id=pl.lit(4, dtype=pl.Int64))])
    if case == 'outside':
        del obs.people[60][1]
    if case == 'wide':
        for q, _ in samples.values():
            q[1] = 19.0
    if case == 'moving':
        for i, (q, _) in samples.items():
            q[0] += 0.12 * (i - 34)
    if case == 'identity':
        obs.people[60][1] = ('B', *obs.people[60][1][1:])
    assert not calculate(obs, tr, samples)


@pytest.mark.parametrize('case', ['turn', 'inside', 'rival', 'late', 'away', 'missing'])
def test_camera_pan_needs_unique_recipient_on_measured_ray(case):
    obs, tr, samples = setup_clip(False)
    if case == 'turn':
        samples[36][0][1] += 1
    if case == 'inside':
        obs.pixels[41, 0] = 500.0
    if case == 'rival':
        obs.people[51][4] = ('B', 'player', (14.0, 10.0), ())
    if case == 'late':
        for i in range(51, 60):
            del obs.people[i][2]
    if case == 'away':
        obs.points[25, 0] = 24.0
    if case == 'missing':
        del samples[41]
    assert not calculate(obs, tr, samples)


def test_no_low_confidence_or_single_view_substitution():
    def detector(crops):
        return [(np.array([[150, 150, 170, 170]]), np.array([0.6 if i == 0 else 0.249])) for i in range(len(crops))]

    assert _locate(np.zeros((640, 640, 3), np.uint8), (0, 0), np.eye(3), detector, 0.25, False) is None


def test_preserve_existing_excluded_pass_key():
    obs, tr, samples = setup_clip(True)
    rows = [action('pass', 'A', 1800, 1, 'restart')]
    before = deepcopy(rows)
    assert calculate(obs, tr, samples, rows) == before


def test_last_exposure_before_first_rolling_ball_has_its_own_search_region(monkeypatch):
    camera = SimpleNamespace(H=np.eye(3), length_m=40, width_m=20, conf_ball=0.4)
    reg = pl.DataFrame(
        [
            dict(frame_id=2 * i, ts=i / 25, status='ok', **{f'h{k}': v for k, v in enumerate(np.eye(3).flatten())})
            for i in range(10)
        ]
    )
    seen = []

    def crops(video, times, centers, matrices, venue):
        for i, center in enumerate(centers):
            yield i, (0, 0), center

    def locate(image, origin, matrix, detector, threshold, sideline, spot):
        seen.append((image[0], spot))
        assert threshold == camera.conf_ball

    monkeypatch.setattr(restart_ball, '_crops', crops)
    monkeypatch.setattr(restart_ball, '_locate', locate)

    def run(registration):
        return restart_ball.measure_restart(
            None,
            registration,
            camera,
            lambda tile: object(),
            0,
            0.36,
            [42, 650],
            sideline=False,
            launch=(8, [500, 650], [410, 650]),
        )

    assert run(reg)[2] == {}
    assert seen == [(500, (20, 10))] * 3 + [(410, None)] + [(42, None)] * 6
    assert run(reg.filter(pl.col('frame_id') != 6)) is None
    reg[1, 'status'] = 'weak'
    assert run(reg) is None


def test_cannot_follow_single_disk_or_join_unrelated_anchors():
    first = np.array([4.0, 0.1]), np.array([180, 460]), 16.0
    other = np.array([4.5, 0.1]), np.array([260, 460]), 16.0
    assert not restart_ball._follow([], [], {1: first})
    assert not restart_ball._follow([], [], {1: first, 2: other})
