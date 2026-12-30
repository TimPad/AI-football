"""Synthetic cameras only. No real footage or review data."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from aifootball import schemas
from aifootball.cli import main
from aifootball.perception.camera_motion import camera_boxes, registered_input
from aifootball.perception.identity_track import track_people
from aifootball.venue import load_venue
from conftest import SCALE_H, make_venue_dir
from test_cli import _runner_detections
from test_track import _det, _two_runners


def _registration(n, dx=0):
    rows = []
    for frame in range(n):
        matrix = np.eye(3)
        matrix[0, 2] = frame * dx
        rows.append(dict(frame_id=frame, ts=frame / 10, status='ok', **{f'h{i}': v for i, v in enumerate(matrix.flat)}))
    return pl.DataFrame(rows)


@pytest.mark.parametrize('mode', ['reference', 'local'])
def test_fast_pan_retains_id_original_boxes_and_reference_feet(venue, mode):
    people = pl.DataFrame([_det(f, 80 + 60 * f, 20) for f in range(10)], schema=schemas.DETECTIONS)
    registered = track_people(people.reverse(), venue, _registration(10, -60).reverse(), camera_motion=mode)
    assert registered.height >= 9 and registered['track_id'].n_unique() == 1
    assert (registered['x1'] == registered['frame_id'] * 60 + 80).all()
    assert registered['foot_x'].unique().to_list() == [90.0]
    assert registered['foot_y'].unique().to_list() == [70.0]
    assert registered['in_pitch'].all()
    plain = track_people(people, venue)
    assert plain.height < registered.height or plain['track_id'].n_unique() > 1


def test_identity_transform_leaves_static_tracking_unchanged(venue):
    people = _two_runners(skip_second_at=5)
    assert_frame_equal(track_people(people, venue, _registration(15)), track_people(people, venue))


def test_turn_and_zoom_change_center_and_scale_but_do_not_expand_axes():
    transform = np.array([[0.0, -2.0, 100.0], [2.0, 0.0, 10.0], [0.0, 0.0, 1.0]])
    ref, local = camera_boxes(np.array([[10.0, 0.0, 30.0, 50.0]]), transform)
    np.testing.assert_allclose(ref, [[0, 30, 100, 70]])
    np.testing.assert_allclose(local, [[30, 0, 70, 100]])


def test_horizon_crossing_uses_reference_box():
    m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -20.0]])
    ref, local = camera_boxes(np.array([[10.0, 0.0, 30.0, 50.0]]), m)
    np.testing.assert_array_equal(ref, local)
    assert np.isfinite(local).all()
    with pytest.raises(ValueError, match='границе проекции'):
        camera_boxes(np.array([[20.0, 0.0, 30.0, 50.0]]), m)


def test_overlays_and_unregistered_frames_do_not_collapse_time(venue):
    people = _two_runners().filter(pl.col('frame_id') != 7)
    registration = _registration(15).with_columns(
        status=pl.when(pl.col('frame_id') == 4).then(pl.lit('lost')).otherwise(pl.col('status')),
    )
    overlay = ((0.0, 0.8, 1.0, 1.0),)
    data, clock, ref, local = registered_input(people, registration, overlay=overlay, frame_size=(400, 300))
    assert clock.height == 15
    assert data.height == len(ref) == len(local) == 13
    assert not set(data['frame_id']) & {4, 7}
    assert data['x1'].max() < 100
    cam = replace(venue, overlay=overlay, frame_width=400, frame_height=300)
    tracks = track_people(people, cam, registration)
    assert tracks['track_id'].n_unique() == 1
    assert not set(tracks['frame_id']) & {4, 7}
    empty = track_people(people, cam, registration.with_columns(status=pl.lit('lost')))
    assert empty.is_empty() and set(empty.columns) == set(schemas.TRACKS)


def test_validate_registration_before_tracking(venue):
    people = _two_runners()
    reg = _registration(15)
    for invalid in [
        reg.head(14),
        reg.drop('h1'),
        reg.vstack(reg.head(1)),
        reg.with_columns(ts=pl.col('ts') + 0.01),
        reg.with_columns(h8=0.0),
        reg.with_columns(h2=float('nan')),
        reg.with_columns(ts=float('inf')),
    ]:
        with pytest.raises(ValueError):
            track_people(people, venue, invalid)
    with pytest.raises(ValueError, match='размеры'):
        track_people(people, replace(venue, overlay=((0.0, 0.0, 0.1, 0.1),)), reg)
    with pytest.raises(ValueError, match='Неизвестный метод'):
        track_people(people, venue, reg, camera_motion='other')


def test_cli_ptz_reference_geometry_and_scratch_tracks(tmp_path):
    root = make_venue_dir(tmp_path / 'camera', H=SCALE_H, processing={'frame_width': 1920, 'frame_height': 1080})
    path = root / 'venue.yaml'
    config = yaml.safe_load(path.read_text())
    config['camera'] = {'motion': 'ptz', 'overlay': [[0.8, 0.82, 1.0, 1.0]]}
    path.write_text(yaml.safe_dump(config))
    cam = load_venue(root)
    np.testing.assert_allclose(cam.require_polygon(), [[-3, -3], [403, -3], [403, 203], [-3, 203]])
    folder = tmp_path / 'scratch'
    schemas.write(_runner_detections(), folder / 'detections.parquet', 'detections')
    _registration(30, -3).write_parquet(folder / 'registration.parquet')
    assert (
        main(
            [
                'track',
                '--identity-version',
                'v35',
                '--venue',
                str(root),
                '--match',
                str(folder),
                '--camera-motion',
                'local',
            ]
        )
        == 0
    )
    tracks = schemas.read(folder / 'tracks.parquet', 'tracks')
    assert tracks['track_id'].n_unique() == 2
    assert sorted(tracks['foot_x'].unique()) == [30.0, 210.0]
    assert tracks['x1'].n_unique() > 2
    config['camera']['overlay'] = [[1.0, 0.0, 0.0, 1.0]]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='overlay'):
        load_venue(root)
