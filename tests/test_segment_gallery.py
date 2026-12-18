from uuid import UUID

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.player_candidates import Fragment
from aifootball.analytics.segment_gallery import Example, align_crops, choose_examples, review_crops, weakest_boundary

A = UUID(int=1)
B = UUID(int=2)


def sample():
    labels = pl.DataFrame(dict(key=['9_1', '9_2'], ts=[0.0, 1.0], player=[str(A)] * 2, team=['A'] * 2))
    old = pl.DataFrame(
        dict(
            track_id=[9, 9],
            ts=[0.0, 1.0],
            frame_id=[10, 20],
            x1=[5.0, 6.0],
            y1=[7.0, 7.0],
            x2=[9.0, 10.0],
            y2=[30.0, 31.0],
        )
    )
    new = old.drop('track_id').with_columns(pl.lit(77).alias('part'))
    spans = pl.DataFrame(dict(part=[77, 77], track_id=[99, 99], segment_id=[99, 112], first=[0, 20], last=[19, 40]))
    return labels, old, new, spans


def test_frame_boundaries_override_track_numbers():
    labels, old, new, spans = sample()
    linked = align_crops(labels, old, new, spans)
    assert linked.select('origin', 'track_id', 'segment_id').rows() == [(9, 99, 99), (9, 99, 112)]
    assert align_crops(labels, old, pl.concat([new, new.head(1)]), spans)['key'].to_list() == ['9_2']
    assert align_crops(labels, pl.concat([old, old.tail(1)]), new, spans)['key'].to_list() == ['9_1']
    assert align_crops(labels, old, new.with_columns(pl.col('ts') + 0.01), spans).is_empty()
    with pytest.raises(ValueError, match='Ambiguous'):
        align_crops(labels, old, new, pl.concat([spans, spans.tail(1)]))


def test_review_does_not_change_neighbors_or_allow_stale_corrections():
    linked = align_crops(*sample())
    patch = pl.DataFrame(
        dict(key=['9_1'], frame_id=[10], segment_id=[99], before=[str(A)], after=[str(B)], reason=['swap'])
    )
    roster = {A: 'A', B: 'A'}
    assert review_crops(linked, patch, roster)['player'].to_list() == [str(B), str(A)]
    assert review_crops(linked, patch.with_columns(pl.lit('').alias('after')), roster)['player'].to_list() == [
        None,
        str(A),
    ]
    assert linked['player'].to_list() == [str(A), str(A)]
    with pytest.raises(ValueError, match='team'):
        review_crops(linked, patch, {A: 'A', B: 'B'})
    with pytest.raises(ValueError, match='stale'):
        review_crops(linked, patch.with_columns(pl.lit(str(B)).alias('before')), roster)
    with pytest.raises(ValueError, match='Duplicate'):
        review_crops(linked, pl.concat([patch, patch]), roster)


def test_examples_cannot_leak_across_time_or_sources():
    items = [Example(Fragment(i, 'A', float(i), float(i + 1), np.ones((12, 4))), A, i) for i in range(12)]
    first, last = choose_examples(items[::-1], {A: 'A'})
    assert set(first) == {0, 2, 4}
    assert set(last) == {11, 9, 7}
    with pytest.raises(ValueError, match='Repeated'):
        choose_examples([*items, Example(Fragment(40, 'A', 40.0, 41.0, np.ones((12, 4))), A, 0)], {A: 'A'})
    with pytest.raises(ValueError, match='Not enough'):
        choose_examples(items[:10], {A: 'A'})


def test_boundary_veto_can_see_a_single_foreign_crop_at_either_end():
    x = np.tile([1.0, 0.0], (23, 1))
    centre = np.zeros(2)
    assert weakest_boundary(x, centre)[0] == pytest.approx(1.0)
    patch = np.vstack([x, [-1.0, 0.0]])
    assert weakest_boundary(patch, centre) == (-1.0, 23)
    assert weakest_boundary(patch[::-1], centre) == (-1.0, 1)
    with pytest.raises(ValueError, match='Non-finite'):
        weakest_boundary(x, np.array([np.nan, 1.0]))
