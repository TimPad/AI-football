"""Synthetic person tracks, with no identities or media from real recordings."""

import polars as pl
import pytest

from aifootball.perception.identity_switches import split_identity_switches


def _piece(track, start, end, x, color, *, part=None, y=100, w=45, h=100, inside=True):
    return [
        dict(
            frame_id=f,
            ts=f / 25,
            track_id=track,
            part=track if part is None else part,
            x1=x,
            x2=x + w,
            y1=y,
            y2=y + h,
            torso_l=120.0,
            torso_a=color,
            torso_b=125.0,
            in_pitch=inside,
            team='unknown',
        )
        for f in range(start, end)
    ]


def _swap():
    return (
        _piece(1, 0, 30, 100, 80)
        + _piece(1, 30, 60, 125, 155)
        + _piece(2, 0, 30, 125, 155)
        + _piece(2, 30, 60, 100, 80)
    )


def _cuts(rows):
    return split_identity_switches(pl.DataFrame(rows)).filter(pl.col('split_reason').is_not_null())


def test_swapped_players_get_two_cuts_and_keep_linked_successors():
    raw = pl.DataFrame(_swap() + _piece(1, 70, 90, 125, 155, part=100)).sample(fraction=1, shuffle=True, seed=5)
    result = split_identity_switches(raw)
    assert raw.equals(result.select(raw.columns))
    assert result.filter(pl.col('split_reason').is_not_null())['frame_id'].to_list() == [30, 30]
    assert result.filter(pl.col('frame_id') < 30)['segment_id'].equals(
        result.filter(pl.col('frame_id') < 30)['track_id']
    )
    late = result.filter(pl.col('frame_id') >= 30)
    assert late['segment_id'].min() > 100 and late['segment_id'].n_unique() == 2
    assert late.filter(pl.col('track_id') == 1)['segment_id'].n_unique() == 1
    assert result.sort('frame_id', 'track_id').equals(split_identity_switches(raw.sort('frame_id', 'track_id')))


def test_one_person_with_temporary_occlusion_or_color_change_is_not_split():
    assert _cuts(_swap()[:60]).is_empty()
    # Nearby different jersey but no change in target location.
    assert _cuts(_piece(1, 0, 30, 100, 80) + _piece(1, 30, 60, 100, 155) + _piece(2, 0, 60, 120, 155)).is_empty()
    # The initial appearance returns a few frames later.
    assert _cuts(
        _piece(1, 0, 30, 100, 80)
        + _piece(1, 30, 38, 125, 155)
        + _piece(1, 38, 63, 100, 80)
        + _piece(2, 0, 63, 125, 155)
    ).is_empty()


def test_nearby_player_does_not_override_cropped_legs_or_bench():
    cropped = _piece(1, 0, 30, 100, 80) + _piece(1, 45, 75, 100, 155, h=50)
    assert _cuts(cropped + _piece(2, 0, 75, 120, 155)).is_empty()
    assert _cuts(
        _piece(1, 0, 30, 100, 80) + _piece(1, 30, 60, 125, 155, inside=False) + _piece(2, 0, 30, 125, 155)
    ).is_empty()


def test_reentry_after_gap_requires_persistent_change_and_one_fragment():
    original = _piece(1, 0, 30, 100, 80)
    after = _piece(1, 45, 75, 130, 155, y=140, h=60)
    assert _cuts(original + after)['split_reason'].to_list() == ['reentry']
    assert _cuts(original + [r | {'part': 2} for r in after]).is_empty()
    assert _cuts(original + [r | {'torso_a': 80} for r in after]).is_empty()
    assert _cuts(original[-6:] + after[:6]).is_empty()
    assert _cuts(original + [r | {'torso_a': None} for r in after]).is_empty()


def test_two_switches_within_one_track_do_not_rejoin_equal_colors():
    raw = pl.DataFrame(
        _piece(1, 0, 30, 100, 80) + _piece(1, 45, 75, 130, 155, y=140, h=60) + _piece(1, 90, 120, 100, 80)
    ).drop('part')
    result = split_identity_switches(raw)
    assert result['segment_id'].unique().sort().to_list() == [1, 2, 3]
    assert result.filter(pl.col('split_reason').is_not_null())['frame_id'].to_list() == [45, 90]


def test_empty_short_and_invalid_inputs():
    raw = pl.DataFrame(_swap())
    assert split_identity_switches(raw.head(0)).is_empty()
    assert split_identity_switches(raw.head(6))['segment_id'].to_list() == [1] * 6
    with pytest.raises(ValueError, match='Multiple observations'):
        split_identity_switches(pl.concat([raw, raw.head(1)]))
    with pytest.raises(ValueError, match='multiple tracks'):
        split_identity_switches(raw.with_columns(part=pl.lit(1)))
    with pytest.raises(ValueError, match='overwrite'):
        split_identity_switches(split_identity_switches(raw))


def test_both_temporal_windows_need_distinct_observations():
    # A missing detection is not multiple observations of the nearest good color.
    short = _piece(1, 0, 7, 100, 80) + _piece(1, 22, 30, 130, 155, y=140, h=60)
    assert _cuts(short).is_empty()


def test_scale_change_with_a_second_similar_jersey():
    # Same chroma, different lightness. A second person with the old appearance
    # emerges as the target moves to a smaller, more distant box.
    rows = _piece(1, 0, 30, 100, 100, w=60)
    rows += [r | {'torso_l': 188.0} for r in _piece(1, 30, 60, 112, 100, w=36, h=60)]
    assert _cuts(rows).is_empty()
    rows += _piece(2, 30, 60, 100, 100, w=60)
    assert _cuts(rows)['split_reason'].to_list() == ['scale']


def test_gap_in_a_crowd_with_two_distinct_players():
    pieces = _piece(1, 0, 30, 100, 100, w=90) + _piece(1, 45, 75, 170, 123)
    assert _cuts(pieces).is_empty()
    other = _piece(2, 0, 30, 150, 123)
    assert _cuts(pieces + other)['split_reason'].to_list() == ['crowd']


def test_lightness_threshold_is_inclusive():
    rows = _piece(1, 0, 30, 100, 100)
    rows += [r | {'torso_l': 180.0} for r in _piece(1, 30, 60, 125, 106)]
    rows += [r | {'torso_l': 180.0} for r in _piece(2, 0, 30, 125, 106)]
    assert _cuts(rows)['split_reason'].to_list() == ['overlap']
