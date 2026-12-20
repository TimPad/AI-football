"""Synthetic moving-camera restarts, without real video or pre-scored outcomes."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from scripts.camera_inputs import trajectory

from aifootball.analytics.camera_ball import candidates
from aifootball.analytics.camera_play import refine_camera


def point(k, x=20.0, y=0.5, u=900.0, v=500.0, **kw):
    p = dict(frame_id=k, ts=k / 25, x_m=x, y_m=y, u=u, v=v, team='A', track_id=5, dist=0.3, rival=1.3, conf=0.85)
    p.update(kw)
    return p


def low():
    return [point(k) for k in range(10, 26)] + [
        point(25 + j, 20 + j * 0.5, 0.5 + j * 0.25, 900 + 20 * j, 500 + 6 * j, dist=1.2)
        for j in range(1, 16)
        if j not in (4, 5)
    ]


def high():
    # The ball goes up, beyond the apparent sideline in the floor projection.
    return (
        [point(k) for k in range(10, 26)]
        + [point(25 + j, 20 + j * 0.4, 0.5 - j * 0.9, 900 - 15 * j, 500 - 16 * j) for j in range(1, 13)]
        + [point(55 + j, 7 - j * 0.25, 5 + j * 0.3, 600 - 10 * j, 700 + 4 * j) for j in range(10)]
    )


def run(points, *, rows=(), controls=(), actions=(), replays=(), hints=None, pan=0, stops=((0, 2),)):
    meta = dict(length=40, width=20, replays=list(replays), fps=25)
    period = dict(span=[0, 5], stops=list(stops))
    cam = pl.DataFrame([dict(ts=k / 25, view_x=20.0 + pan * k / 50) for k in range(1, 110)])
    flights = []
    result = refine_camera(
        list(rows),
        list(controls),
        meta,
        1,
        period,
        {'A': 'away', 'B': 'home'},
        list(actions),
        pl.DataFrame(points),
        cam,
        flights,
        hints or {},
    )
    return result, flights


def test_recover_projected_candidates_with_outside_taker_and_lost_registration():
    detection = dict(cls='ball', x1=40.0, x2=60.0, y1=60.0, y2=70.0, conf=0.7)
    detections = pl.DataFrame(
        [dict(detection, frame_id=k, ts=float(k)) for k in (1, 2)]
        + [dict(detection, frame_id=1, ts=1.0, x1=1.0, x2=2.0, y1=2.0, y2=3.0)]
    )
    matrix = {f'h{i}': v for i, v in enumerate(np.eye(3).flatten())}
    reg = pl.DataFrame([dict(matrix, frame_id=k, ts=float(k), status=s, h2=10.0) for k, s in [(1, 'ok'), (2, 'lost')]])
    tracks = pl.DataFrame(
        [
            dict(frame_id=1, team=team, cls='person', track_id=i, in_pitch=i != 1, x1=x, x2=x + 10.0, y1=30.0, y2=70.0)
            for i, team, x in [(1, 'B', 45.0), (2, 'A', 69.0)]
        ]
    )
    venue = SimpleNamespace(H=np.eye(3), calib=None)
    raw, cam = candidates(detections, reg, venue, [(0, 0, 0.1, 0.1)], (100, 100), tracks)
    assert cam['view_x'].to_list() == [60.0]
    assert len(raw) == 2
    assert raw['x_m'][0] == 60 and raw['u'][0] == 960
    assert raw['team'][0] == 'B' and raw['dist'][0] < raw['rival'][0]
    assert np.isnan(raw['x_m'][1]) and raw['u'][1] == 960 and raw['team'][1] is None


def test_interpolate_on_recorded_frames_and_only_short_gaps():
    chain = [point(1), point(5, u=940.0), point(17, u=1200.0)]
    points = list(trajectory(chain, [j / 25 for j in range(23)], list(range(23))))
    assert [p['frame_id'] for p in points] == [1, 2, 3, 4, 5, 17]
    assert [p['estimated'] for p in points] == [0, 1, 1, 1, 0, 0]
    assert points[2]['u'] == 920 and points[2]['conf'] is None


def test_observed_departure_beats_high_confidence_static_ghost():
    ghost = [point(k, u=1200.0, v=300.0, x=5.0, y=10.0, conf=0.99) for k in range(20, 46)]
    (play,), ((stored, flight),) = run(low() + ghost)
    assert (play['side'], play['start'], play['end']) == ('away', 1.0, 1.6)
    assert play['inferred'] and play['v9'] == 'image_pass'
    assert stored == play and stored is not play
    assert [x['frame_id'] for x in flight] == [k for k in range(25, 41) if k not in (29, 30)]


def test_receiver_preserves_source_and_prior_contact_is_a_barrier():
    row = dict(id='old', side='away', start=1.6, end=3.0, contact_reason='', edits=[], sources=['a'])
    (after,), _ = run(low(), rows=[row])
    assert after['start'] == 1 and after['sources'] == ['a'] and after['id'] == 'old'
    assert after['v9'] == 'hidden_receiver' and row['start'] == 1.6
    contact = dict(row, start=1.2, end=1.35, contact_reason='uncertain_regain')
    assert run(low(), rows=[contact, row]) == ([contact, row], [])


def test_need_credible_taker_and_replay_free_departure():
    assert run(low(), stops=[]) == ([], [])
    assert run(low(), replays=[[1.24, 1.35]]) == ([], [])
    assert run([dict(p, rival=0.35) for p in low()]) == ([], [])
    assert run([point(k) for k in range(60)]) == ([], [])
    assert run(low(), hints={(25, 5): 'home'}) == ([], [])


def test_stop_at_opponent_action_and_never_consume_receiver():
    event = dict(side='home', kind='recovery', start_ms=1420)
    (play,), ((_, chain),) = run(low(), actions=[event])
    assert play['end'] == 1.42 and chain[-1]['ts'] <= 1.42
    row = dict(id='old', side='away', start=1.6, end=3.0, contact_reason='', edits=[])
    assert run(low(), actions=[event], rows=[row]) == ([row], [])


@pytest.mark.parametrize('pan', [0, 10])
def test_no_loft_without_consistent_camera_motion(pan):
    assert run(high(), pan=pan) == ([], [])


def test_loft_requires_actual_reappearance_during_pan():
    assert run(high()[:-10], pan=-8) == ([], [])
    (play,), ((_, chain),) = run(high(), pan=-8)
    assert play['v9'] == 'pan_flight' and play['end'] == 64 / 25
    assert not any(37 < p['frame_id'] < 55 for p in trajectory(chain, [j / 25 for j in range(100)], list(range(100))))


def test_ignore_reappearance_after_another_stop_and_ambiguous_taker():
    assert run(high(), pan=-8, stops=[(0, 1.3), (2.15, 3.8)]) == ([], [])
    assert run([dict(p, dist=0.0, rival=0.0) for p in low()]) == ([], [])


def test_return_to_taker_can_override_only_an_observed_restart_of_motion():
    outbound = [dict(p, u=p['u'] + 660) for p in low()]
    opposite = [point(54 + i, 28.0 - i * 0.36, 4.0 - i * 0.08, 1280.0 - i * 24.0, 650.0 - i * 6.0) for i in range(19)]
    received = [dict(point(73 + i, 21.5, 2.5), interpolated=False) for i in range(7)]
    old = dict(id='old', side='away', start=73 / 25, end=4.0, contact_reason='', edits=[])
    new, _ = run(outbound + opposite, pan=6, rows=[old], controls=received, stops=[(0, 1.25), (2.1, 3.5)])
    assert len(new) == 1 and new[0]['v9'] == 'pan_receiver' and new[0]['start'] == 1.0
    for stops, samples in [
        ([(0, 1.25), (1.8, 3.5)], received),
        ([(0, 1.25), (2.1, 3.5)], [dict(q, track_id=91) for q in received]),
    ]:
        plays, _ = run(outbound + opposite, pan=6, rows=[old], controls=samples, stops=stops)
        assert old in plays and not any(p.get('v9') == 'pan_receiver' for p in plays)


@pytest.mark.parametrize('side', ['home', 'away'])
def test_sustained_opponent_control_overrides_proximity_to_next_possession(side):
    points = [dict(p, team='B', track_id=9, dist=0.3) if p['ts'] >= 1.28 else p for p in low()]
    controls = [dict(p, interpolated=False) for p in points if p['team'] == 'B']
    row = dict(id='old', side=side, start=1.6, end=3.0, contact_reason='', edits=[])
    result, _ = run(points, rows=[row], controls=controls)
    assert row in result
    assert all(p['end'] <= 1.28 for p in result if p != row)
