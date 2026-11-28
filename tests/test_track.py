import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from aifootball.perception.track import track_people


def _det(frame_id, x, y, conf=0.9, cls='person'):
    return {
        'frame_id': frame_id,
        'ts': frame_id / 10,
        'cls': cls,
        'x1': x,
        'y1': y,
        'x2': x + 20,
        'y2': y + 50,
        'conf': conf,
        'torso_l': 100.0,
        'torso_a': 150.0,
        'torso_b': 130.0,
    }


def _two_runners(n_frames=15, skip_second_at=None):
    rows = []
    for f in range(n_frames):
        rows.append(_det(f, 20 + 3 * f, 20))  # внутри поля 0..400 x 0..200
        if f != skip_second_at:
            rows.append(_det(f, 300 + 3 * f, 250))  # ноги на y=300 — за полем
    return pl.DataFrame(rows, schema=schemas.DETECTIONS)


def test_two_objects_get_two_stable_ids(venue):
    tracks = track_people(_two_runners(), venue)

    ids_per_frame = tracks.group_by('frame_id').agg(pl.col('track_id').n_unique())
    assert tracks['track_id'].n_unique() == 2
    # первый кадр трек ещё не подтверждён, дальше — оба объекта в каждом кадре
    assert ids_per_frame.filter(pl.col('frame_id') > 0)['track_id'].to_list() == [2] * 14


def test_id_survives_missed_frame(venue):
    tracks = track_people(_two_runners(skip_second_at=7), venue)

    assert tracks['track_id'].n_unique() == 2


def test_foot_point_and_pitch_flag(venue):
    tracks = track_people(_two_runners(), venue)
    row = tracks.filter(pl.col('frame_id') == 5).sort('x1')

    assert row['foot_x'].to_list() == [45.0, 325.0]  # центр нижней грани
    assert row['foot_y'].to_list() == [70.0, 300.0]
    assert row['in_pitch'].to_list() == [True, False]
    assert set(tracks['role']) == {'unknown'}


def test_ball_rows_are_not_tracked(venue):
    rows = [_det(f, 20 + 3 * f, 20) for f in range(5)] + [_det(2, 100, 100, cls='ball')]
    tracks = track_people(pl.DataFrame(rows, schema=schemas.DETECTIONS), venue)

    assert set(tracks['cls']) == {'person'}


def test_matches_tracks_schema(venue):
    tracks = track_people(_two_runners(), venue)
    assert set(tracks.columns) == set(schemas.TRACKS)


def test_explicit_arc_gta_requires_checkpoint_for_a_video(tmp_path):
    from aifootball.perception.track import select_tracker

    video = tmp_path / 'match.mp4'
    video.touch()
    with pytest.raises(ValueError, match=r'sports_model\.pth\.tar-60'):
        select_tracker('arc-gta', video, tmp_path)
    assert select_tracker('auto', video, tmp_path).name == 'bytetrack'


def test_gta_reconnects_matching_fragments_without_reusing_a_frame():
    from aifootball.perception.gta import refine_tracklets

    tracks = pl.DataFrame(
        {
            'row': [0, 1, 2, 3, 4, 5],
            'track_id': [4, 4, 5, 5, 6, 6],
            'frame_id': [0, 1, 2, 3, 2, 3],
            'ts': [0.0, 0.1, 0.2, 0.3, 0.2, 0.3],
        },
        schema_overrides={'track_id': pl.Int32},
    )
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.9, 0.4], [0.9, 0.4]])

    result = refine_tracklets(tracks, vectors, max_gap_s=1.0)
    assert result.sort('row')['track_id'].to_list() == [4, 4, 4, 4, 6, 6]
    assert refine_tracklets(tracks, vectors, max_gap_s=0.05).sort('row')['track_id'].to_list() == [4, 4, 5, 5, 6, 6]


def test_arc_outputs_source_observations_once_and_skips_registration_gap(venue):
    from aifootball.perception.track import _arc_assign

    # Reference motion has been removed, while the source boxes pan each frame.
    people = _two_runners(n_frames=8).filter(pl.col('frame_id') != 3).with_row_index('row')
    people = people.with_columns(
        x1=pl.col('x1') - pl.col('frame_id') * 3,
        x2=pl.col('x2') - pl.col('frame_id') * 3,
    )
    frames = _two_runners(n_frames=8).select('frame_id', 'ts').unique().sort('frame_id')
    features = np.tile(np.eye(2, 512, dtype=np.float16), (people.height // 2, 1))

    result = _arc_assign(people, frames, features, venue.target_fps)
    assert result['row'].n_unique() == result.height
    assigned = people.join(result, on='row')
    assert 3 not in assigned['frame_id'].to_list()
    assert set(assigned['frame_id']) >= {0, 1, 2, 6, 7}
    assert assigned.select('frame_id', 'track_id').unique().height == assigned.height


def test_gta_flags_a_weak_stitch_for_targeted_review():
    from aifootball.perception.gta import review_join_times

    before = pl.DataFrame(
        {
            'row': list(range(12)),
            'track_id': [1] * 6 + [2] * 6,
            'ts': [i / 10 for i in range(12)],
        }
    )
    after = before.with_columns(track_id=pl.lit(1))
    features = np.array([[1.0, 0.0]] * 6 + [[0.75, 0.66]] * 6)
    assert review_join_times(before, after, features) == {1: 0.6}
    assert review_join_times(before, before, features) == {}
    assert review_join_times(before, after, np.tile([1.0, 0.0], (12, 1))) == {}
