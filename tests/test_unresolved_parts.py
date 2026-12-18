from uuid import UUID

import numpy as np
import polars as pl
import pytest
from scripts.eval_track_recovery import Trim
from scripts.eval_unresolved_parts import compare, diagnose, eligible, safe_vote

from aifootball.analytics.player_candidates import Fragment


@pytest.mark.parametrize('other', ['reference_conflict', 'team', 'proposal_overlap', 'confirmed_overlap', 'support'])
def test_boundary_does_not_override_other_vetoes(other):
    assert not eligible(('inconsistent', other), 20, 'recheck', 3)


def test_require_visible_support_on_both_sides():
    reasons = ('inconsistent', 'ambiguous')
    assert eligible(reasons, 12, 'recheck', 2)
    assert not eligible(reasons, 11, 'recheck', 2)
    assert not eligible(reasons, 12, 'unstable', 2)
    assert not eligible(('review', 'ambiguous'), 12, 'recheck', 2)
    assert not eligible(reasons, 12, 'recheck', 1)
    assert eligible(reasons, 12, 'recheck', 1, pilot=True)


def test_preserve_earlier_vote_and_full_interval_including_endpoints():
    p, q = UUID(int=1), UUID(int=2)
    f = Fragment(0, 'A', 1, 5, np.ones((12, 2)))
    earlier = Fragment(1, 'A', 0, 1, f.frames)
    assert not safe_vote((None, None), None, f, [])
    assert not safe_vote((p, None), q, f, [])
    assert not safe_vote((None, p), p, f, [(p, earlier)])
    assert safe_vote((p, None), p, f, [(q, earlier)])


@pytest.mark.parametrize('reverse', [False, True])
def test_one_cut_retains_only_fully_visible_original_indices(reverse):
    p, q = UUID(int=1), UUID(int=2)
    pos = np.tile([1.0, 0.0], (12, 1))
    fs = {i: Fragment(i, 'A', 2 * i, 2 * i + 1, pos if i < 6 else -pos) for i in range(12)}
    first = {0: p, 1: p, 2: p, 6: q, 7: q, 8: q}
    last = {i + 3: pid for i, pid in first.items()}
    # A bad third, but the same single player on all remaining visible crops.
    seq = np.concatenate((-pos[:5], np.tile(pos[0], (13, 1))))
    width = np.full(len(seq), 10.0)
    width[8] = 0
    cut = Trim(5, 18, 5, 'embedding', 'recheck')
    if reverse:
        seq, width = seq[::-1], width[::-1]
        cut = Trim(0, 13, 13, 'embedding', 'recheck')
    fs[12] = Fragment(12, 'A', 30, 40, seq)
    g = pl.DataFrame({'ts': np.arange(len(seq)), 'x1': width, 'x2': 50.0, 'y1': 50.0, 'y2': 90.0})
    args = (fs, {12: g}, {12: cut}, first, last, {p: 'A', q: 'A'}, np.zeros(2))
    stats, winners = diagnose(*args, [])
    assert stats[12]['tip'] == 5 and stats[12]['core'] == 12
    assert winners[12][0] == p
    assert winners[12][1].tolist() == [i for i in range(cut.first, cut.stop) if width[i] > 0]
    assert not diagnose(*args, [(p, fs[12])])[1]


def test_frozen_sparse_population_no_propagation_or_overwrite():
    pairs = pl.DataFrame(
        {
            'match': ['a', 'a', 'a', 'b'],
            'segment_id': [1, 1, 2, 1],
            'key': ['1', '2', '3', '1'],
            'v5': [None, None, 'old', None],
        }
    )
    delta = pl.DataFrame({'match': ['a'], 'segment_id': [1], 'key': ['1'], 'proposal': ['new']})
    result = compare(pairs, delta)
    assert result.select(pairs.columns).equals(pairs)
    assert result['v6'].to_list() == ['new', None, 'old', None]
    with pytest.raises(ValueError, match='Duplicate'):
        compare(pairs, pl.concat([delta, delta]))
    with pytest.raises(ValueError, match='Outside common'):
        compare(pairs, delta.with_columns(pl.lit(2, dtype=pl.Int64).alias('segment_id')))
    with pytest.raises(ValueError, match='change a frozen'):
        compare(pairs, pairs[2:3].with_columns(pl.lit('new').alias('proposal')))
