"""Generated crossings, no participant identities, private tracks or video."""

import polars as pl
import pytest

from aifootball.perception.identity_switches import split_identity_switches
from aifootball.perception.reciprocal_switches import split_reciprocal_switches


def _crossing(first=30, second=30, *, inside=True, cropped=False, contrast=80):
    # The boxes touch, overlap, then separate without a large jump in the
    # individual geometry. Their appearance can switch at different times.
    rows = []
    for f in range(65):
        dx = min(abs(f - 30) * 5, 80)
        for k in (0, 1):
            x = 120 + k * dx
            swapped = f >= (first, second)[k]
            high = (k == 1) != swapped
            height = 30 if k and cropped and swapped else 100
            rows.append(
                dict(
                    track_id=k + 1,
                    part=k + 1,
                    ts=f / 25,
                    frame_id=f,
                    x1=x,
                    x2=x + 45,
                    y1=200 - height,
                    y2=200,
                    torso_l=110.0,
                    torso_a=90.0 + high * contrast,
                    torso_b=120.0,
                    in_pitch=inside,
                )
            )
    return pl.DataFrame(rows)


def _cuts(df):
    return df.filter(pl.col('split_reason').is_not_null()).sort('track_id', 'frame_id')


def test_can_find_both_switches_without_an_anchor_and_preserve_rows():
    raw = _crossing(first=30, second=38)
    assert _cuts(split_identity_switches(raw)).is_empty()
    alt = raw.sample(fraction=1, shuffle=True, seed=11)
    result, pairs = split_reciprocal_switches(alt)
    assert result.select(raw.columns).equals(alt)
    assert len(pairs) == 1
    assert (pairs[0].first.frame, pairs[0].second.frame) == (30, 38)
    assert _cuts(result)['split_reason'].to_list() == ['reciprocal', 'reciprocal']
    assert result['segment_id'].n_unique() == 4
    baseline, ordered = split_reciprocal_switches(raw)
    assert pairs == ordered and result.sort('frame_id', 'part').equals(baseline)
    assert not result.select('frame_id', 'segment_id').is_duplicated().any()


def test_preserves_an_existing_cut_and_updates_only_the_partner():
    # The first box alone also jumps far enough for the individual detector.
    raw = _crossing(second=36)
    jump = (pl.col('track_id') == 1) & (pl.col('frame_id') >= 30)
    raw = raw.with_columns(pl.when(jump).then(pl.col('x1', 'x2') - 20).otherwise(pl.col('x1', 'x2')))
    before = split_identity_switches(raw)
    assert _cuts(before)['track_id'].to_list() == [1]
    result, pairs = split_reciprocal_switches(raw)
    assert len(pairs) == 1 and pairs[0].first.existing and not pairs[0].second.existing
    assert result.filter(pl.col('track_id') == 1).equals(before.filter(pl.col('track_id') == 1))
    assert _cuts(result)['frame_id'].to_list() == [30, 36]


def test_both_existing_cuts_are_not_counted_again():
    raw = _crossing()
    # The two boxes exchange positions as well as color.
    raw = raw.with_columns(
        pl.when(pl.col('frame_id') >= 30)
        .then(pl.col('x1', 'x2') + pl.when(pl.col('track_id') == 1).then(20).otherwise(-20))
        .otherwise(pl.col('x1', 'x2'))
    )
    before = split_identity_switches(raw)
    assert _cuts(before).height == 2
    result, pairs = split_reciprocal_switches(raw)
    assert len(pairs) == 1 and pairs[0].first.existing and pairs[0].second.existing
    assert result.equals(before)


@pytest.mark.parametrize(
    'args', [dict(first=99, second=99), dict(first=99), dict(inside=False), dict(cropped=True), dict(contrast=12)]
)
def test_no_pair_for_one_sided_weak_or_unreliable_changes(args):
    raw = _crossing(**args)
    result, pairs = split_reciprocal_switches(raw)
    assert not pairs and result.equals(split_identity_switches(raw))


def test_unrelated_or_missing_boxes_are_not_evidence():
    raw = _crossing()
    far = raw.with_columns(
        pl.when(pl.col('track_id') == 2).then(pl.col('x1', 'x2') + 200).otherwise(pl.col('x1', 'x2'))
    )
    missing = raw.with_columns(
        pl.when(pl.col('track_id') == 2).then(None).otherwise(pl.col('torso_a')).alias('torso_a')
    )
    for data in (raw.head(0), raw.head(10), far, missing, raw.filter(pl.col('track_id') == 1)):
        result, pairs = split_reciprocal_switches(data)
        assert not pairs and result.equals(split_identity_switches(data))


def test_competing_partners_are_not_resolved_by_iteration_order():
    raw = _crossing()
    third = raw.filter(pl.col('track_id') == 2).with_columns(
        track_id=pl.lit(3, dtype=pl.Int64), part=pl.lit(3, dtype=pl.Int64)
    )
    data = pl.concat([raw, third])
    result, pairs = split_reciprocal_switches(data)
    assert not pairs and result.equals(split_identity_switches(data))


def test_new_segment_propagates_through_stitched_successor_only():
    raw = _crossing()
    late = raw.filter((pl.col('track_id') == 1) & (pl.col('frame_id') > 55)).with_columns(
        part=pl.lit(120, dtype=pl.Int64), ts=pl.col('ts') + 1.0, frame_id=pl.col('frame_id') + 25
    )
    data = pl.concat([late, raw])
    result, pairs = split_reciprocal_switches(data)
    assert len(pairs) == 1
    after = result.filter((pl.col('track_id') == 1) & (pl.col('frame_id') >= 30))
    assert after['segment_id'].n_unique() == 1 and after['segment_id'][0] > 120
    assert result.filter((pl.col('frame_id') < 30) & (pl.col('track_id') == 1))['segment_id'].unique().to_list() == [1]
