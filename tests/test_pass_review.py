"""Synthetic processor checks: a rolling pass, occlusion, blocked links and track hand-offs."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics import pass_review as review
from aifootball.perception import pressure


def scene():
    # 0.4 seconds of close control at each end of a 5 m flight.
    k = np.arange(29, dtype=np.int32)
    t = k / 20
    x = np.clip((k - 8) * 5 / 12, 0, 5)
    ball = pl.DataFrame(
        dict(
            frame_id=k,
            ts=t,
            x_m=x,
            y_m=np.zeros(len(t)),
            image_x=500 + 50 * x,
            image_y=np.full(len(t), 540.0),
            interpolated=(k >= 12) & (k <= 14),
        )
    )
    players = pl.concat(
        [
            ball.select(
                'frame_id',
                'ts',
                x_m=pl.lit(xx),
                y_m=pl.lit(yy),
                track_id=pl.lit(j),
                team=pl.lit(side),
                role=pl.lit('player'),
                interpolated=pl.lit(False),
            )
            for j, xx, yy, side in [(1, -0.5, 0.0, 'A'), (2, 5.5, 0.0, 'A'), (3, 2.5, 1.4, 'B')]
        ]
    )
    tracks = players.select(
        'frame_id',
        'track_id',
        x1=480 + 50 * pl.col('x_m'),
        x2=520 + 50 * pl.col('x_m'),
        y1=400 + 50 * pl.col('y_m'),
        y2=540 + 50 * pl.col('y_m'),
    )
    owners = ball.select(
        'frame_id',
        'ts',
        track_id=pl.when(pl.col('frame_id') <= 9).then(1).when(pl.col('frame_id') >= 19).then(2).otherwise(3),
        team=pl.when(pl.col('frame_id').is_between(10, 18)).then(pl.lit('B')).otherwise(pl.lit('A')),
    )
    return ball, players, tracks, owners


def exercise(monkeypatch, case=''):
    ball, players, tracks, owners = scene()
    excluded = []
    events = []
    visible = set(range(29))
    rims = visible.copy()
    if case == 'pause':
        excluded = [(0.61, 0.67)]
    if case == 'existing':
        events = [dict(kind='pass', start_s=0.6, end_s=0.83, success=False, track_id=3)]
    if case == 'shot':
        events = [dict(kind='shot', start_s=0.5)]
    if case == 'opponent':
        players = players.with_columns(y_m=pl.lit(0.0))
        tracks = tracks.with_columns(y2=pl.lit(540.0))
    if case == 'weak':
        players = players.with_columns(interpolated=pl.col('frame_id') < 6)
    if case == 'turn':
        ball = ball.with_columns(y_m=pl.when(pl.col('frame_id') == 15).then(1.0).otherwise(0.0))
    if case == 'gap':
        rims -= set(range(12, 15))
    if case == 'repeat':
        visible -= set(range(12, 15))
    if case == 'few_rims':
        rims = {3, 14, 24}
    if case == 'split':
        tracks = tracks.filter((pl.col('track_id') != 1) | (pl.col('frame_id') < 12)).filter(
            (pl.col('track_id') != 2) | (pl.col('frame_id') > 13)
        )
    if case == 'switch':
        players = players.with_columns(
            team=pl.when((pl.col('track_id') == 2) & (pl.col('frame_id') >= 14)).then(pl.lit('B')).otherwise('team')
        )
    monkeypatch.setattr(review, 'flight_evidence', lambda *args: (visible, dict.fromkeys(rims & visible, 1)))
    venue = SimpleNamespace(frame_width=1920, frame_height=1080, calib=None)
    return review.review_passes('clip', ball, players, owners, tracks, pl.DataFrame(), venue, events, excluded)


def test_confirmed_rolling_ball_has_no_phantom_opponent_or_extra_control(monkeypatch):
    result, owners, audit = exercise(monkeypatch)
    [e] = result
    assert (e['kind'], e['team'], e['track_id'], e['recipient_track_id'], e['success']) == ('pass', 'A', 1, 2, True)
    assert e['end_s'] - e['start_s'] >= 0.30
    assert 3 not in owners['track_id'].to_list()
    assert len(audit) == 1 and audit[0]['bridged'] >= 1


@pytest.mark.parametrize(
    'bad', ['pause', 'existing', 'shot', 'opponent', 'weak', 'turn', 'gap', 'repeat', 'few_rims', 'split', 'switch']
)
def test_unproven_flights_change_nothing(monkeypatch, bad):
    events, owners, audit = exercise(monkeypatch, bad)
    assert len(events) == int(bad in ('existing', 'shot'))
    assert owners.equals(scene()[-1])
    assert not audit


def test_same_body_at_transition_does_not_identify_or_merge_players():
    ball, players, tracks, _ = scene()
    players = players.filter(
        ((pl.col('track_id') == 1) & (pl.col('frame_id') <= 14))
        | ((pl.col('track_id') == 2) & (pl.col('frame_id') >= 14))
    )
    same = players.with_columns(x_m=pl.lit(4.0))
    dup = tracks.with_columns(x1=pl.lit(580.0), x2=pl.lit(620.0))
    e = dict(kind='pass', success=True, start_s=0.46, end_s=0.91, team='A', track_id=1, recipient_track_id=2)
    assert review.split_passes([e], same, dup) == [e]
    assert not review.split_passes([e], players, tracks)
    assert not review.split_passes([e], players, dup)
    assert not review.split_passes([e], same, tracks)
    assert not review.split_passes([e], same.with_columns(interpolated=pl.lit(True)), dup)
    assert not review.split_passes(
        [e], same.with_columns(role=pl.when(pl.col('track_id') == 1).then(pl.lit('goalkeeper')).otherwise('role')), dup
    )


def test_missing_frame_requires_visible_rim_at_projected_location(monkeypatch):
    k = np.arange(5, dtype=np.int32)
    K = np.array([[1200, 0, 960], [0, 1200, 540], [0, 0, 1]])
    floor = np.array([[1, 0, 0], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    venue = SimpleNamespace(H=np.linalg.inv(K @ floor))
    reg = pl.DataFrame(
        dict(frame_id=k, ts=k / 25, status=['ok'] * 5, **{f'h{i}': np.full(5, z) for i, z in enumerate(np.eye(3).flat)})
    )
    ball = reg.select('frame_id', 'ts', x_m=pl.lit(0.0), y_m=pl.lit(0.0))
    tiles = np.full((5, 96, 96), 60, np.uint8)
    y, x = np.ogrid[-48:48, -48:48]
    tiles[:3, y * y + x * x <= 36] = 225
    monkeypatch.setattr(pressure, '_tiles', lambda *args: (tiles, np.array([True, False, True, True, True])))
    visible, rims = pressure.flight_evidence('clip', ball, reg, venue)
    assert visible == {0, 2, 3, 4}
    assert rims == {0: 1, 2: 1}
    assert pressure.flight_evidence('clip', ball, reg.with_columns(h0=pl.lit(0.0)), venue) == (set(), {})
    late = reg.with_columns(ts=pl.col('ts') + 0.002)
    assert pressure.flight_evidence('clip', ball, late, venue) == (set(), {})
    assert pressure.flight_evidence('clip', ball, reg.with_columns(status=pl.lit('lost')), venue) == (set(), {})


def test_duplicate_exposure_cannot_set_the_kick_time(monkeypatch):
    ball, players, tracks, owners = scene()

    # Suppress the final two exposures at the sender. The last direct
    # observation is used only if the original control threshold still holds.
    def run(missing):
        keep = set(range(len(ball))) - set(missing)
        monkeypatch.setattr(review, 'flight_evidence', lambda *args: (keep, dict.fromkeys(keep, 1)))
        return review.review_passes(
            'clip',
            ball,
            players,
            owners,
            tracks,
            pl.DataFrame(),
            SimpleNamespace(frame_width=1920, frame_height=1080, calib=None),
            [],
            [],
        )

    events, _, changes = run([8, 9])
    assert len(changes) == 1 and events[0]['start_s'] == 0.35
    assert run([6, 7, 8, 9])[0] == []


def test_control_must_be_complete_before_the_whistle(monkeypatch):
    ball, players, tracks, owners = scene()
    frames = set(range(len(ball)))
    monkeypatch.setattr(review, 'flight_evidence', lambda *args: (frames, dict.fromkeys(frames, 1)))

    def run(stop):
        return review.review_passes(
            'clip',
            ball,
            players,
            owners,
            tracks,
            pl.DataFrame(),
            SimpleNamespace(frame_width=1920, frame_height=1080, calib=None),
            [],
            [(stop, 2)],
        )

    assert run(1.21)[0] == []
    assert len(run(1.39)[0]) == 1


def test_an_interpolated_location_never_counts_as_an_endpoint(monkeypatch):
    ball, players, tracks, owners = scene()
    ball = ball.with_columns(interpolated=pl.col('frame_id') >= 24)

    def unexpected(*args):
        pytest.fail('A release and a reception are required before reading video')

    monkeypatch.setattr(review, 'flight_evidence', unexpected)
    assert review.review_passes(
        'clip',
        ball,
        players,
        owners,
        tracks,
        pl.DataFrame(),
        SimpleNamespace(frame_width=1920, frame_height=1080, calib=None),
        [],
        [],
    ) == ([], owners, [])


def test_separated_tracks_and_long_flights_are_preserved():
    _, players, tracks, _ = scene()
    joined = players.filter(
        ((pl.col('track_id') == 1) & (pl.col('frame_id') <= 14))
        | ((pl.col('track_id') == 2) & (pl.col('frame_id') >= 13))
    )
    joined = joined.with_columns(x_m=pl.lit(4.0))
    boxes = tracks.with_columns(x1=pl.lit(580.0), x2=pl.lit(620.0))
    e = dict(kind='pass', success=True, start_s=0.46, end_s=0.91, team='A', track_id=1, recipient_track_id=2)
    assert review.split_passes([e], joined, boxes) == [e]
    separate = boxes.with_columns(
        x1=pl.when((pl.col('frame_id') == 13) & (pl.col('track_id') == 1)).then(515.0).otherwise('x1')
    )
    assert not review.split_passes([e], joined, separate)
    assert not review.split_passes([e | dict(end_s=2.0)], joined, boxes)
    assert not review.split_passes([e | dict(success=False, recipient_track_id=None)], joined, boxes)


def test_local_motion_uses_the_same_screen_coordinates_even_if_the_proposal_moves(tmp_path):
    import av

    # In a frozen scene a moving crop can still contain different pixels.
    # Only an actual change at the ball should pass the local test.
    path = tmp_path / 'ball.mkv'
    centres = np.column_stack((960 + np.arange(6) * 4, np.full(6, 540)))
    with av.open(str(path), 'w') as dst:
        stream = dst.add_stream('ffv1', rate=25)
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
        for i in [0, 0, 2, 3, 3, 5]:
            image = np.full((1080, 1920), 64, np.uint8)
            x = centres[i, 0]
            image[534:546, x - 6 : x + 6] = 225
            dst.mux(stream.encode(av.VideoFrame.from_ndarray(image, format='gray')))
        dst.mux(stream.encode())
    time = np.arange(6) / 25
    _, broad = pressure._tiles(path, time, centres)
    _, local = pressure._tiles(path, time, centres, local_motion=True)
    assert broad.tolist() == [True, False, False, False, False, False]
    assert local.tolist() == [True, False, True, True, False, True]
    noise = np.ones((96, 96), np.int16)
    assert not pressure._local_motion(noise)
    noise[:18, :] = 64
    assert not pressure._local_motion(noise)


def test_registered_video_must_show_the_ball_on_the_path(tmp_path):
    import av
    import cv2

    ball, players, tracks, owners = scene()
    # Along y=0 this camera puts ground contacts at (500 + 50*x, 540).
    camera = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]])
    floor = np.array([[1, 0, -9.2], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    venue = SimpleNamespace(frame_width=1920, frame_height=1080, calib=None, H=np.linalg.inv(camera @ floor))
    reg = ball.select(
        'frame_id', 'ts', status=pl.lit('ok'), **{f'h{i}': pl.lit(v) for i, v in enumerate(np.eye(3).flat)}
    )

    def run(offset, invert_flight=False):
        path = tmp_path / f'registered-{offset}-{invert_flight}.mkv'
        with av.open(str(path), 'w') as dst:
            stream = dst.add_stream('ffv1', rate=20)
            stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
            for i, x in enumerate(ball['image_x']):
                # Distinct exposures with an otherwise identical trajectory.
                image = np.full((1080, 1920), 124 + 4 * (i % 2), np.uint8)
                level = 25 if invert_flight and 10 <= i <= 18 else 225
                cv2.circle(image, (round(x), 535 + offset), 5, level, -1)
                dst.mux(stream.encode(av.VideoFrame.from_ndarray(image, format='gray')))
            dst.mux(stream.encode())
        return review.review_passes(path, ball, players, owners, tracks, reg, venue, [], [])

    [event], revised, [change] = run(0)
    assert event['success'] and change['bridged'] == 3 and revised.height < owners.height
    # A perfect disk at the wrong location, or one that switches from
    # light to dark only during travel, cannot bridge a detection gap.
    for events, original, changes in (run(48), run(0, invert_flight=True)):
        assert not events and not changes and original.equals(owners)


@pytest.mark.parametrize('bad', ['ambiguous', 'opposite_gap'])
def test_unrelated_edges_cannot_bridge_missing_positions(monkeypatch, bad):
    ball, players, tracks, owners = scene()
    frames = set(range(len(ball)))
    if bad == 'ambiguous':
        rims = {i: 1 if i % 2 else -1 for i in frames}
    else:
        rims = {i: 1 if 12 <= i <= 14 else -1 for i in frames}
    monkeypatch.setattr(review, 'flight_evidence', lambda *args: (frames, rims))
    events, original, changes = review.review_passes(
        'clip',
        ball,
        players,
        owners,
        tracks,
        pl.DataFrame(),
        SimpleNamespace(frame_width=1920, frame_height=1080, calib=None),
        [],
        [],
    )
    assert not events and not changes and original.equals(owners)
