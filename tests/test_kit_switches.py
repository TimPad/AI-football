"""The offline guard must never invent a player ID, lose rows or join two tracks."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.kit_switches import kit_histograms, refine_segments


def _piece(track, team, start, end, hue, *, x=90, conf=0.9, part=None):
    return [
        dict(
            track_id=track,
            team=team,
            role='player',
            part=part or track,
            ts=f / 25,
            frame_id=f,
            x1=x,
            x2=x + 50,
            y1=100,
            y2=230,
            conf=conf,
            torso_l=120.0,
            torso_a=132.0,
            torso_b=115.0,
            in_pitch=True,
            bin=hue,
        )
        for f in range(start, end)
    ]


def _run(pieces):
    # Independent players provide an unsupervised kit reference on each side.
    data = pl.DataFrame(pieces + _piece(10, 'A', 0, 100, 6, x=300) + _piece(11, 'B', 0, 100, 0, x=500)).sample(
        fraction=1, shuffle=True, seed=8
    )
    hist = np.eye(18, dtype=np.float32)[data['bin'].to_numpy()] * 0.4
    tracks = data.drop('bin')
    result = refine_segments(tracks, hist)
    assert tracks.equals(result.select(tracks.columns))
    assert not result.select('segment_id', 'frame_id').is_duplicated().any()
    assert result.group_by('segment_id').agg(pl.col('track_id').n_unique())['track_id'].max() == 1
    return result.sort('track_id', 'ts')


def test_change_survives_partial_occlusion_and_stitch_and_retains_source():
    result = _run(
        _piece(1, 'A', 0, 20, 6) + _piece(1, 'A', 25, 45, 0, x=120, part=50) + _piece(1, 'A', 45, 60, 0, x=120, part=51)
    )
    assert result.filter(pl.col('split_reason').is_not_null()).select(
        'track_id', 'frame_id', 'split_reason'
    ).rows() == [(1, 25, 'kit_change')]
    assert result.filter(pl.col('track_id') == 1)['segment_id'].to_list() == [1] * 20 + [52] * 35


def test_occlusion_while_passing_is_not_a_change_of_player():
    result = _run(_piece(1, 'A', 0, 30, 6) + _piece(1, 'A', 30, 38, 0, x=130) + _piece(1, 'A', 38, 70, 6))
    assert result['split_reason'].drop_nulls().is_empty()


def test_terminal_duplicate_requires_a_stronger_continuing_opponent():
    end = _piece(1, 'A', 0, 28, 6) + _piece(1, 'A', 31, 32, 12, x=110, conf=0.38)
    assert _run(end)['split_reason'].drop_nulls().is_empty()
    assert _run(end + _piece(2, 'A', 16, 55, 6, x=110))['split_reason'].drop_nulls().is_empty()
    result = _run(end + _piece(2, 'B', 16, 55, 0, x=110))
    assert result.filter(pl.col('split_reason').is_not_null()).select(
        'track_id', 'frame_id', 'split_reason'
    ).rows() == [(1, 31, 'duplicate_tail')]


def test_neutral_or_unseparated_kits_abstain():
    tracks = pl.DataFrame(_piece(1, 'A', 0, 20, 6) + _piece(1, 'A', 20, 44, 0, x=120)).drop('bin')
    hist = np.eye(18)[[6] * 20 + [0] * 24]
    assert refine_segments(tracks, hist)['split_reason'].drop_nulls().is_empty()
    with pytest.raises(ValueError):
        refine_segments(tracks, hist[:-1])
    with pytest.raises(ValueError):
        refine_segments(tracks.with_columns(segment_id=pl.lit(1)), hist)


def test_histograms_wrap_red_ignore_neutral_and_do_not_mix_people():
    pixels = np.zeros((3, 24, 14, 3), np.uint8)
    pixels[0, :] = [8, 0, 180]
    pixels[1, :] = [0, 140, 0]
    pixels[2, :] = [115, 115, 115]
    hist = kit_histograms(pixels)
    assert hist.shape == (3, 18)
    assert hist[0, 0] == 1 and hist[1, 6] == 1 and not hist[2].any()


def test_border_crop_is_not_appearance_evidence():
    data = pl.DataFrame(
        _piece(1, 'A', 0, 20, 6, x=0)
        + _piece(1, 'A', 21, 45, 0, x=0)
        + _piece(10, 'A', 0, 100, 6, x=300)
        + _piece(11, 'B', 0, 100, 0, x=500)
    )
    hist = np.eye(18)[data['bin'].to_numpy()] * 0.4
    result = refine_segments(data.drop('bin'), hist, frame_size=(960, 540))
    assert result['split_reason'].drop_nulls().is_empty()


def test_persistent_mixture_cannot_start_another_identity():
    data = pl.DataFrame(
        _piece(1, 'A', 0, 20, 6)
        + _piece(1, 'A', 23, 45, 0, x=130)
        + _piece(10, 'A', 0, 180, 6, x=300)
        + _piece(11, 'B', 0, 180, 0, x=500)
    )
    hist = np.eye(18)[data['bin'].to_numpy()] * 0.4
    hist[:20, 0] = 0.16
    result = refine_segments(data.drop('bin'), hist)
    assert result['split_reason'].drop_nulls().is_empty()


def test_manual_boundaries_survive_without_duplicating_a_nearby_cut():
    from scripts.refine_player_tracks import reviewed_segments

    rows = (
        pl.DataFrame(_piece(1, 'B', 0, 80, 0))
        .drop('bin')
        .with_columns(
            split_reason=pl.when(pl.col('frame_id').is_in([25, 60, 78])).then(pl.lit('kit_change')).otherwise(None),
            segment_id=pl.lit(1),
        )
    )
    draft = [
        dict(track_id=15, split_from=1, team='A', intervals=[[0, 1.04]]),
        dict(track_id=16, split_from=1, team='B', intervals=[[1.04, 3.2]]),
    ]
    reviewed = reviewed_segments(rows.reverse(), draft, {(1, 25), (1, 60)}).sort('ts')
    assert reviewed['review_track_id'].to_list() == [15] * 26 + [16] * 54
    assert reviewed['review_team'].to_list() == ['A'] * 26 + ['B'] * 54
    assert reviewed['segment_id'].to_list() == [15] * 26 + [16] * 34 + [17] * 20
    assert reviewed['needs_review'].to_list() == [False] * 26 + [True] * 54
    assert reviewed['split_reason'].drop_nulls().to_list() == ['manual', 'kit_change']
    adjusted = reviewed_segments(rows, draft, {(1, 60)}, adjusted={(1, 60): 57})
    assert adjusted.filter(pl.col('split_reason') == 'kit_change')['frame_id'].item() == 57
    with pytest.raises(ValueError):
        reviewed_segments(rows, draft, {(1, 60)}, adjusted={(1, 60): 24})
    with pytest.raises(ValueError):
        reviewed_segments(rows, draft, {(1, 64)})
    with pytest.raises(ValueError):
        reviewed_segments(rows, draft[:1], set())


def test_game_export_drops_out_of_window_frames_and_rejects_bad_lineage():
    from scripts.refine_player_tracks import match_observations

    raw = pl.DataFrame(_piece(12, 'B', 0, 10, 0)).drop('bin', 'part')
    link = dict(track_id=12, fragment_id=4, first_frame=0, last_frame=9, observations=10)
    index = [dict(track_id=12, intervals=[[0.12, 0.24], [0.32, 0.36]])]
    result = match_observations(raw.reverse(), [link], index)
    assert result['frame_id'].to_list() == [3, 4, 5, 8]
    assert result['part'].to_list() == [4] * 4
    with pytest.raises(ValueError):
        match_observations(raw, [{**link, 'last_frame': 8}], index)


def test_reads_each_pts_once_in_original_row_order_and_requires_matching_frame(monkeypatch):
    from pathlib import Path

    from aifootball.perception import kit_switches

    seen = []

    class Reader:
        def __init__(self, path):
            assert path == Path('synthetic')

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, t):
            seen.append(t)
            if t > 0.04:
                return None
            bgr = [0, 0, 180] if t == 0 else [0, 140, 0]
            return np.full((300, 400, 3), bgr, np.uint8)

    monkeypatch.setattr(kit_switches, 'FrameReader', Reader)
    tracks = pl.DataFrame(_piece(1, 'A', 0, 2, 6) + _piece(2, 'B', 0, 2, 0, x=170)).reverse()
    hist = kit_switches.read_kit_histograms(Path('synthetic'), tracks)
    assert seen == [0, 0.04]
    assert hist.argmax(1).tolist() == [6, 0, 6, 0]
    with pytest.raises(ValueError, match='No frame'):
        kit_switches.read_kit_histograms(Path('synthetic'), tracks.with_columns(ts=pl.lit(0.1)))
