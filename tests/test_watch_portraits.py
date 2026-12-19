"""Public screenshots use synthetic frames and only pre-approved match associations."""

import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import polars as pl
import pytest
from scripts.watch_portraits import export_portraits, portrait_jpeg, portrait_paths

from aifootball.perception.frames import FrameReader
from conftest import write_video


@pytest.fixture
def selection(tmp_path):
    video = write_video(tmp_path / 'game.mp4')
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    meta = dict(context_hash='c', camera_profile_id='venue', source_sha256=digest)
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    pl.DataFrame([dict(track_id=7, ts=0.8, x1=60, y1=25, x2=120, y2=210)]).write_parquet(tmp_path / 'tracks.parquet')
    result = SimpleNamespace(manifest=dict(run_id='run', context_hash='c', camera_profile_id='venue'))
    snapshot = dict(
        match_id='match',
        assigned={'9': 'p'},
        tracks=[dict(track_id=9, split_from=7, intervals=[[0.7, 0.9]])],
        video=dict(sha256=digest, width=320, height=240),
    )
    crop = [64, 14, 60]
    with FrameReader(video) as frames:
        jpeg = portrait_jpeg(frames.read(0.8), crop)
    row = dict(player_id='p', track_id=7, ms=800, crop=crop, sha256=hashlib.sha256(jpeg).hexdigest())
    review = dict(match_id='match', run_id='run', source_sha256=digest, frames=[row])
    paths = dict(file=tmp_path / 'review.json', artifacts=tmp_path, video=video)
    rating = dict(items=[dict(player_id='p')])

    def export(bindings=()):
        paths['file'].write_text(json.dumps(review))
        return export_portraits(paths, result, snapshot, rating, bindings, [[0.5, 1.0], [1.5, 2]])

    return review, snapshot, rating, export


@pytest.mark.parametrize('alias', [True, False])
def test_reviewed_frame_for_one_assigned_or_temporary_player(selection, alias):
    review, snapshot, rating, export = selection
    bindings = []
    if alias:
        snapshot['assigned'] = {}
        bindings = [dict(player_id='p', track_id=7, start_ms=800, end_ms=900)]
    files = export(bindings)
    digest = review['frames'][0]['sha256']
    assert rating == {'items': [{'player_id': 'p'}], 'video_portraits': {'p': digest}}
    assert list(files) == [digest]
    image = cv2.imdecode(np.frombuffer(files[digest], np.uint8), 1)
    assert image.shape == (160, 160, 3)
    assert b'Exif' not in files[digest]


@pytest.mark.parametrize(
    'bad',
    [
        'match_id',
        'run_id',
        'source_sha256',
        'duplicate',
        'hash',
        'binding',
        'edge',
        'other_player',
        'outside',
        'wide',
        'missing',
        'break',
        'box',
    ],
)
def test_private_or_stale_screen_cannot_leak_into_video_rating(selection, bad):
    review, snapshot, rating, export = selection
    row = review['frames'][0]
    if bad in review:
        review[bad] = 'other'
    elif bad == 'duplicate':
        review['frames'].append(row)
    elif bad == 'hash':
        row['sha256'] = 'unreviewed'
    elif bad == 'binding':
        snapshot['assigned'] = {}
    elif bad == 'edge':
        snapshot['tracks'][0]['intervals'] = [[0.7, 0.8]]
    elif bad == 'other_player':
        row['player_id'] = 'other'
    elif bad == 'outside':
        row['crop'] = [-1, 12, 60]
    elif bad == 'wide':
        row['crop'] = [0, 0, 180]
    elif bad == 'missing':
        row['ms'] = 810
    elif bad == 'break':
        row['ms'] = 1200
    elif bad == 'box':
        row['crop'] = [174, 12, 60]
    with pytest.raises(ValueError):
        export([dict(player_id='p', track_id=7, start_ms=700, end_ms=800)])
    assert 'video_portraits' not in rating


def test_private_portrait_sources_never_belong_in_export(tmp_path):
    args = dict(file='review.json', video='source.mp4', artifacts='tracker')
    out = tmp_path / 'site'
    assert portrait_paths(args, tmp_path, out)['video'] == tmp_path / 'source.mp4'
    for k in args:
        with pytest.raises(ValueError):
            portrait_paths(args | {k: 'site/private'}, tmp_path, out)
    with pytest.raises(ValueError):
        portrait_paths(args | {'other': 'path'}, tmp_path, out)
