"""Stationary restart suggestions and explicit, observation-backed kick-in corrections."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.exchange import canonical
from aifootball.analytics.ledger_pass_review import apply_pass_review, read_review, review_context
from aifootball.analytics.pass_author_restart import detect_restarts, review_pitch


@pytest.fixture
def capture(tmp_path):
    pitch = dict(length_m=40, width_m=20)
    camera = dict(id='v', motion='ptz', calibration=None, homography=np.diag([0.1, 0.1, 1]).tolist())
    ctx = dict(match_id='m', pitch=pitch, camera=camera)
    job = tmp_path / 'job.json'
    job.write_text(json.dumps(dict(context=ctx)))
    meta = dict(context_hash=sha256(canonical(ctx)).hexdigest(), camera_profile_id='v', source_sha256='test')
    result = SimpleNamespace(
        manifest=dict(match_id='m', run_id='r', source_video={'sha256': 'test'}, **meta),
        report={'pitch': pitch, 'periods': [{'key': 'h1', 'spans': [[0, 5]]}]},
        content_hash='package',
    )
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    # A stationary ball on the sideline releases at 2 s. The player
    # track moves out of field coordinates, but stays visible in pixels.
    frames = list(range(20, 85))
    ticks = [f / 20 for f in frames]
    x = [100.0 + 50 * max(t - 2, 0) for t in ticks]
    y = [202.0 - 20 * max(t - 2, 0) for t in ticks]
    pl.DataFrame(
        {
            'frame_id': frames,
            'ts': ticks,
            'cls': ['ball'] * len(frames),
            'x1': [u - 1 for u in x],
            'x2': [u + 1 for u in x],
            'y2': y,
            'conf': [0.8] * len(frames),
        }
    ).write_parquet(tmp_path / 'detections.parquet')
    pl.DataFrame(
        {
            'frame_id': frames,
            'ts': ticks,
            'status': ['ok'] * len(frames),
            **{f'h{i}': [value] * len(frames) for i, value in enumerate(np.eye(3).flatten())},
        }
    ).write_parquet(tmp_path / 'registration.parquet')
    pl.DataFrame(dict(frame_id=[40], track_id=[12], x1=[96], x2=[111], y1=[175], y2=[201])).write_parquet(
        tmp_path / 'tracks.parquet'
    )
    pl.DataFrame(dict(ts=[2.8], track_id=[18], x_m=[14.0], y_m=[18.6], interpolated=[False])).write_parquet(
        tmp_path / 'state.parquet'
    )
    row = dict(
        id='p',
        kind='pass',
        identity='unassigned',
        side='away',
        track_id=9,
        recipient_track_id=18,
        opponent_track_id=None,
        start_ms=1200,
        end_ms=2800,
        start_xy=None,
        end_xy=[14.0, 18.6],
        player_id=None,
        recipient_id='b',
        success=True,
        period=1,
        skip=None,
        possession_id=None,
    )
    d = dict(
        id='p',
        action='correct',
        success=True,
        player_id='a',
        recipient_id='b',
        side='away',
        contacts=dict(start=[12, 2000, 'kick_in'], end=[18, 2800]),
    )

    def read(**changes):
        path = tmp_path / 'review.json'
        path.write_text(json.dumps(review_context(result, b'f', None, 5) | dict(decisions=[d | changes])))
        return read_review(path, result, b'f', None, 5, job=job, artifacts=tmp_path)

    return row, read, review_pitch(result, job)


def _apply(row, decisions):
    apply_pass_review([row], decisions, {'a': 'away', 'b': 'away'}, {'A': 'home', 'B': 'away'}, set())


def test_kick_in_remeasures_a_later_release_from_video(capture, tmp_path):
    row, read, pitch = capture
    complete = row | dict(id='mapped', start_xy=[1, 3])
    hints = detect_restarts([complete, row], tmp_path, pitch)
    assert set(hints) == {'p'}
    assert hints['p']['flag'] == 'kick_in'
    assert hints['p']['release_ms'] == 2000
    assert hints['p']['observed'] == [10, 20.2]
    assert hints['p']['projected'] == [10, 20]
    assert row['start_xy'] is None and row['player_id'] is None
    reviewed = read()
    with pytest.raises(ValueError, match='Unrelated kick-in'):
        _apply(row | dict(recipient_track_id=27), reviewed)
    _apply(row, reviewed)
    assert (row['start_ms'], row['track_id'], row['start_xy'], row['player_id']) == (2000, 12, [10, 20], 'a')
    assert (row['end_ms'], row['recipient_track_id'], row['end_xy'], row['recipient_id']) == (2800, 18, [14, 18.6], 'b')


def test_corner_requires_dead_ball_and_registered_setup(capture, tmp_path):
    row, _, pitch = capture
    path = tmp_path / 'detections.parquet'
    balls = pl.read_parquet(path)
    outside = pl.col('ts') < 3
    balls.with_columns(
        pl.when(outside).then(-6.0).otherwise(7.0).alias('x1'),
        pl.when(outside).then(-4.0).otherwise(9.0).alias('x2'),
        pl.lit(7.0).alias('y2'),
    ).write_parquet(path)
    q = row | dict(start_xy=[2.0, 4.0], end_xy=None)
    assert detect_restarts([q], tmp_path, pitch)['p']['flag'] == 'corner_setup'
    path = tmp_path / 'registration.parquet'
    pl.read_parquet(path).with_columns(pl.lit('replay').alias('status')).write_parquet(path)
    assert detect_restarts([q], tmp_path, pitch)['p']['flag'] == 'unknown'


def test_kick_in_requires_unique_contact_near_the_launch(capture, tmp_path):
    _, read, _ = capture
    with pytest.raises(ValueError, match='participants'):
        read(player_id=None)
    with pytest.raises(ValueError, match='release'):
        read(contacts=dict(start=[12, 1200, 'kick_in'], end=[18, 2800]))
    with pytest.raises(ValueError, match='author'):
        read(contacts=dict(start=[13, 2000, 'kick_in'], end=[18, 2800]))
    for kind, err in (('tracks', 'author'), ('detections', 'ball contact')):
        path = tmp_path / f'{kind}.parquet'
        original = pl.read_parquet(path)
        other = original.filter(pl.col('frame_id') == 40)
        if kind == 'tracks':
            other = other.with_columns((pl.col('track_id') + 1).alias('track_id'))
        pl.concat([original, other]).write_parquet(path)
        with pytest.raises(ValueError, match=err):
            read()
        original.write_parquet(path)
    job = tmp_path / 'job.json'
    job.write_text(job.read_text().replace('"match_id": "m"', '"match_id": "other"'))
    with pytest.raises(ValueError, match='camera'):
        read()


def test_no_projection_of_an_outlying_stationary_ball(capture, tmp_path):
    row, read, pitch = capture
    path = tmp_path / 'detections.parquet'
    pl.read_parquet(path).with_columns((pl.col('y2') + 6).alias('y2')).write_parquet(path)
    assert detect_restarts([row], tmp_path, pitch)['p']['flag'] == 'unknown'
    with pytest.raises(ValueError, match='kick-in'):
        read()
