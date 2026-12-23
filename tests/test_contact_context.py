"""Synthetic contacts. Team labels deliberately contain no association evidence."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.contact_context import review_context
from aifootball.perception.teammate_switches import Switch, apply_splits


def box(track, frame, x, top=120, h=120, w=54, conf=0.8):
    return dict(
        track_id=track,
        ts=frame / 25,
        frame_id=frame,
        x1=x - w / 2,
        x2=x + w / 2,
        y1=top,
        y2=top + h,
        conf=conf,
        role='player',
        in_pitch=True,
        review_team='A',
        review_track_id=track,
        segment_id=track,
        needs_review=False,
        split_reason=None,
    )


def crops(rows):
    return np.full((len(rows), 32, 16, 3), [20, 20, 190], np.uint8)


@pytest.mark.parametrize('expands', [True, False])
def test_repeated_kit_requires_transient_colour_and_geometric_support(expands):
    main = [box(1, f, 280 if expands and f == 40 else 300, w=94 if expands and f == 40 else 54) for f in range(81)]
    blocker = [box(2, 39, 280), box(2, 40, 284 if expands else 262)]
    rows = pl.DataFrame(main + blocker)
    pixels = crops(rows)
    c = Switch(1, 40, 'A', 'short_contact')
    assert review_context(rows, pixels, [c], [c]).accepted == [c]
    pixels[34:48, 4:14] = [20, 200, 30]
    result = review_context(rows, pixels, [c], [c])
    assert not result.accepted
    assert result.withdrawn == [Switch(1, 40, 'A', 'screen' if expands else 'contact_exit')]
    assert review_context(rows.reverse(), pixels[::-1], [c], [c]) == result
    pair = [c, Switch(1, 47, 'A', 'short_return')]
    assert review_context(rows, pixels, pair, pair).accepted == pair
    pixels[50:81, 14:22] = [240, 20, 10]
    assert review_context(rows, pixels, [c], [c]).accepted == [c]


def test_short_tail_with_multiple_partial_targets_goes_to_review():
    rows = pl.DataFrame(
        [box(1, f, 220) for f in range(4)]
        + [box(1, f, 300, conf=0.4) for f in [10, 11]]
        + [box(2, f, 300, h=65) for f in [10, 11]]
        + [box(3, f, 300, top=160) for f in [10, 11]]
    )
    c = Switch(1, 10, 'A', 'edge_jump')
    review = review_context(rows, crops(rows), [c], [])
    assert not review.accepted and not review.withdrawn
    assert review.uncertain == [Switch(1, 10, 'A', 'mixed_tail')]
    simple = rows.head(8)
    assert review_context(simple, crops(simple), [c], []).accepted == [c]


def test_duplicate_return_needs_continuous_witness_and_no_prior_veto():
    rows = pl.DataFrame(
        [box(1, f, 300 if f in (9, 10) else 200, h=180 if f in (9, 10) else 120) for f in (1, 2, 3, 4, 9, 10, 11)]
        + [box(2, f, 200) for f in range(15)]
        + [box(3, f, 300, h=180) for f in range(15)]
    )
    c = Switch(1, 9, 'A', 'occlusion_gap')
    end = Switch(1, 11, 'A', 'copied_return')
    review = review_context(rows, crops(rows), [c], [c])
    assert review.accepted == [c, end] and review.returns == [end]
    assert review_context(rows, crops(rows), review.accepted, [c]).accepted == [c, end]
    assert not review_context(rows, crops(rows), [c], [c, Switch(1, 10, 'A', 'short_tail')]).returns
    partial = rows.filter(~((pl.col('track_id') == 2) & (pl.col('frame_id') <= 4)))
    assert not review_context(partial, crops(partial), [c], [c]).returns
    protected = apply_splits(rows, [Switch(1, 9, 'A', 'manual')])
    assert apply_splits(protected, review.accepted).equals(protected)
    with pytest.raises(ValueError, match='BGR'):
        review_context(rows, crops(rows)[:-1], [c], [])
    with pytest.raises(ValueError, match='Duplicate'):
        review_context(rows, crops(rows), [c, c], [])
