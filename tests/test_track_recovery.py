from uuid import UUID

import numpy as np
import polars as pl
import pytest
from scripts.eval_track_recovery import compare, kept_keys, trim


def observations(n):
    return pl.DataFrame(
        {
            'ts': np.arange(n) / 25,
            'x1': [10.0] * n,
            'x2': [20.0] * n,
            'y1': [20.0] * n,
            'y2': [80.0] * n,
            'torso_a': [110.0] * n,
            'torso_b': [140.0] * n,
        }
    )


@pytest.mark.parametrize('reverse', [False, True])
def test_one_bad_tip_and_no_new_player(reverse):
    frames = np.vstack((np.tile([1.0, 0.0], (8, 1)), [-1.0, 0.0]))
    if reverse:
        frames = frames[::-1]
    samples = observations(9)
    c = trim(frames, np.zeros(2), samples, samples)
    assert c.cause == 'embedding'
    assert c.status == 'recheck'
    labels = list(range(9))
    p = UUID(int=1)
    assert kept_keys(labels, c, p, p) == (labels[1:] if reverse else labels[:-1])
    assert kept_keys(labels, c, p, p, minimum=12) == []
    assert kept_keys(labels, c, p, UUID(int=2)) == []
    assert kept_keys(labels, c, p, None) == []
    assert kept_keys(labels, c, None, None) == []


def test_colour_requires_local_evidence_for_positive_cosine():
    frames = np.vstack((np.tile([1.0, 0.0], (8, 1)), [0.3, 1.0]))
    raw = observations(81)
    samples = raw[::10]
    assert trim(frames, np.zeros(2), samples, raw) is None
    raw = raw.with_columns(pl.when(pl.col('ts') >= 3.0).then(190.0).otherwise(110.0).alias('torso_a'))
    assert trim(frames, np.zeros(2), samples, raw).cause == 'colour'
    assert trim(frames, np.zeros(2), samples, raw[::2]) is None
    assert trim(frames, np.zeros(2), samples, raw.with_columns(pl.lit(0.0).alias('x1'))) is None


def test_no_guess_on_tie_short_clipped_or_unsorted():
    frames = np.vstack((np.tile([1.0, 0.0], (6, 1)), [-1.0, 0.0]))
    samples = observations(7)
    assert trim(frames, np.zeros(2), samples, samples).status == 'recheck'
    clipped = samples.with_columns(pl.when(pl.col('ts') == 0).then(0.0).otherwise(10.0).alias('x1'))
    assert trim(frames, np.zeros(2), clipped, clipped).status == 'short'
    with pytest.raises(ValueError, match='chronological'):
        trim(frames, np.zeros(2), samples.reverse(), samples)
    half = observations(6)
    assert trim(np.vstack((frames[:3], np.tile([-1.0, 1.0], (3, 1)))), np.zeros(2), half, half).status == 'equal'


def test_paired_comparison_keeps_denominator_and_manually_held_baseline_separate():
    paired = pl.DataFrame(
        {'match': ['a', 'a', 'b'], 'segment_id': [1] * 3, 'key': ['q', 'r', 'q'], 'guarded': ['A', 'A', 'B']}
    )
    segments = pl.DataFrame({'match': ['a', 'b'], 'segment_id': [1, 1], 'status': ['manual_hold', 'review']})
    changes = pl.DataFrame({'match': ['a'], 'segment_id': [1], 'cause': ['colour']})
    keys = pl.DataFrame({'match': ['a'], 'segment_id': [1], 'key': ['q'], 'suggestion': ['A']})
    result = compare(paired, segments, changes, keys)
    assert result['v4'].to_list() == [None, None, 'B']
    assert result['v5'].to_list() == ['A', None, 'B']
    assert len(result) == len(paired)
    with pytest.raises(ValueError, match='Duplicate'):
        compare(paired, segments, changes, pl.concat([keys, keys]))
