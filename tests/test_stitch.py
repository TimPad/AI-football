import numpy as np
import polars as pl

from aifootball import schemas
from aifootball.perception.stitch import split_on_color_change, split_on_observation_gap, stitch_tracks
from aifootball.perception.teams import L_WEIGHT, TeamColors


def _track(track_id, start_ts, duration=2.0, a=100.0, b=100.0, foot_x=100.0, foot_y=100.0):
    n = int(duration * 10)
    rows = []
    for i in range(n):
        ts = start_ts + i * 0.1
        f = int(ts * 10)
        rows.append(
            {
                'frame_id': f,
                'ts': ts,
                'cls': 'person',
                'x1': foot_x - 10.0,
                'y1': foot_y - 30.0,
                'x2': foot_x + 10.0,
                'y2': foot_y,
                'conf': 0.9,
                'torso_l': 120.0,
                'torso_a': a,
                'torso_b': b,
                'track_id': track_id,
                'foot_x': foot_x + i * 0.5,
                'foot_y': foot_y,
                'in_pitch': True,
                'role': 'player',
                'team': 'A',
            }
        )
    return rows


def test_stitches_matching_tracks():
    # Трек 1 (ts=0..2s, x=100..110) и Трек 2 (ts=3..5s, x=112..122) того же цвета
    t1 = _track(1, start_ts=0.0, duration=2.0, a=100.0, b=100.0, foot_x=100.0)
    t2 = _track(2, start_ts=3.0, duration=2.0, a=102.0, b=99.0, foot_x=112.0)
    df = pl.DataFrame(t1 + t2, schema=schemas.TRACKS)

    stitched = stitch_tracks(df, max_gap_s=2.0, max_color_dist=10.0)

    # Должен остаться один единый track_id (1)
    assert stitched['track_id'].n_unique() == 1
    assert stitched['track_id'].unique().to_list() == [1]


def test_does_not_stitch_overlapping_tracks():
    # Треки пересекаются во времени (t1: 0..2s, t2: 1..3s)
    t1 = _track(1, start_ts=0.0, duration=2.0, a=100.0, b=100.0)
    t2 = _track(2, start_ts=1.0, duration=2.0, a=100.0, b=100.0)
    df = pl.DataFrame(t1 + t2, schema=schemas.TRACKS)

    stitched = stitch_tracks(df, max_gap_s=2.0)

    assert stitched['track_id'].n_unique() == 2


def test_same_color_reacquisition_stays_separate_after_a_long_gap():
    early = _track(1, start_ts=0.0)
    late = _track(1, start_ts=4.5, foot_x=112.0)
    nearby = _track(2, start_ts=7.0, foot_x=122.0)
    df = pl.DataFrame([*late, *nearby, *early], schema=schemas.TRACKS)

    result = stitch_tracks(split_on_observation_gap(df, 1.0), max_gap_s=1.0).sort('ts')

    assert result.height == df.height
    assert result.filter(pl.col('ts') < 2)['track_id'].unique().to_list() == [1]
    tail = result.filter(pl.col('ts') >= 4.5)['track_id'].unique().to_list()
    assert len(tail) == 1 and tail[0] != 1


def test_color_evidence_does_not_hide_simultaneous_observations_from_stitching():
    first = _track(1, start_ts=0.0, duration=3.0)
    second = _track(2, start_ts=2.0, foot_x=114.0)
    for row in first[20:]:
        row['torso_a'] = float('nan')
    df = pl.DataFrame([*first, *second], schema=schemas.TRACKS)

    assert stitch_tracks(df, max_gap_s=1.0)['track_id'].n_unique() == 2


def test_does_not_stitch_different_colors():
    # Разный цвет формы (a=100 vs a=180)
    t1 = _track(1, start_ts=0.0, duration=2.0, a=100.0, b=100.0)
    t2 = _track(2, start_ts=3.0, duration=2.0, a=180.0, b=100.0)
    df = pl.DataFrame(t1 + t2, schema=schemas.TRACKS)

    stitched = stitch_tracks(df, max_gap_s=2.0, max_color_dist=15.0)

    assert stitched['track_id'].n_unique() == 2


def test_does_not_stitch_far_positions():
    # Перепрыгнул через полполя (x=100 -> x=800)
    t1 = _track(1, start_ts=0.0, duration=2.0, foot_x=100.0)
    t2 = _track(2, start_ts=3.0, duration=2.0, foot_x=800.0)
    df = pl.DataFrame(t1 + t2, schema=schemas.TRACKS)

    stitched = stitch_tracks(df, max_gap_s=2.0, max_spatial_dist_px=100.0)

    assert stitched['track_id'].n_unique() == 2


CENTERS = TeamColors(np.array([[0.0, 100.0, 100.0], [0.0, 180.0, 100.0]]))  # цвет формы команд A и B
# Белые против тёмных: цветность одна, различает яркость (признак L·L_WEIGHT)
LIGHTNESS_CENTERS = TeamColors(np.array([[20.0 * L_WEIGHT, 128.0, 128.0], [200.0 * L_WEIGHT, 130.0, 126.0]]), L_WEIGHT)


def _recolor(rows, start, a, b=100.0, end=None):
    for row in rows[start:end]:
        row['torso_a'], row['torso_b'] = a, b
    return rows


def test_splits_track_when_color_changes_for_good():
    # ByteTrack перескочил на соперника: с 2-й секунды у трека цвет формы другой команды
    rows = _recolor(_track(1, start_ts=0.0, duration=4.0, a=100.0), start=20, a=180.0)
    df = pl.DataFrame(rows, schema=schemas.TRACKS)

    split = split_on_color_change(df, CENTERS)

    ids = split.sort('frame_id')['track_id'].to_list()
    assert ids[:20] == [1] * 20
    assert len(set(ids[20:])) == 1 and ids[20] != 1


def test_does_not_split_on_short_color_noise():
    rows = _recolor(_track(1, start_ts=0.0, duration=4.0, a=100.0), start=20, end=25, a=180.0)
    df = pl.DataFrame(rows, schema=schemas.TRACKS)

    assert split_on_color_change(df, CENTERS)['track_id'].unique().to_list() == [1]


def test_ignores_color_while_torso_is_covered_by_another_box():
    # Игрок 1 полторы секунды за игроком 2 другой команды: цвет торса смешан, но трек тот же
    covered = _recolor(_track(1, start_ts=0.0, duration=4.0, a=100.0, foot_x=100.0), start=10, end=25, a=180.0)
    other = _track(2, start_ts=1.0, duration=1.5, a=180.0, foot_x=105.0)
    df = pl.DataFrame(covered + other, schema=schemas.TRACKS)

    split = split_on_color_change(df, CENTERS)

    assert split.filter(pl.col('x1') == 90.0)['track_id'].unique().to_list() == [1]
    assert split['track_id'].n_unique() == 2


def test_does_not_split_when_color_drifts_within_team():
    # Оранжевая форма от света гуляет: цвет сдвинулся на 40, но остался ближе к своей команде
    rows = _recolor(_track(1, start_ts=0.0, duration=4.0, a=200.0), start=20, a=160.0)
    df = pl.DataFrame(rows, schema=schemas.TRACKS)

    assert split_on_color_change(df, CENTERS)['track_id'].unique().to_list() == [1]


def _relight(rows, start, lightness, end=None):
    for row in rows[start:end]:
        row['torso_l'] = lightness
    return rows


def test_does_not_split_by_lightness_frames():
    # Яркость торса по кадрам шумит: при делении команд с яркостью треки по цвету не режутся
    rows = _relight(_track(1, start_ts=0.0, duration=4.0, a=128.0, b=128.0), start=0, end=20, lightness=20.0)
    rows = _relight(rows, start=20, lightness=200.0)
    df = pl.DataFrame(rows, schema=schemas.TRACKS)

    assert split_on_color_change(df, LIGHTNESS_CENTERS)['track_id'].unique().to_list() == [1]


def test_does_not_stitch_dark_to_white_when_lightness_separates_teams():
    dark = _relight(_track(1, start_ts=0.0, duration=2.0, a=128.0, b=128.0, foot_x=100.0), start=0, lightness=20.0)
    white = _relight(_track(2, start_ts=3.0, duration=2.0, a=128.0, b=128.0, foot_x=112.0), start=0, lightness=200.0)
    df = pl.DataFrame(dark + white, schema=schemas.TRACKS)

    assert stitch_tracks(df, max_gap_s=2.0, colors=LIGHTNESS_CENTERS)['track_id'].n_unique() == 2
    assert stitch_tracks(df, max_gap_s=2.0)['track_id'].n_unique() == 1  # без цветов команд яркость не учитывается
