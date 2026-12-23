"""Synthetic regression checks for the offline identity lab."""

import numpy as np
import polars as pl
import pytest
from scripts.eval_identity_lab import Evaluation, reliable, subsets
from scripts.identity_features import build_segments
from scripts.identity_search import Side, hierarchy, stitch_options
from scripts.identity_seeds import assign
from scripts.select_identity_lab import rank

from aifootball.analytics.track_clusters import average_linkage


def test_manual_labels_never_control_boundaries():
    rows = pl.DataFrame(
        dict(
            track_id=[1, 1, 1, 2],
            ts=[0.0, 0.1, 2.0, 4.0],
            team=['A'] * 4,
            role=['player'] * 4,
            x_m=[0.0] * 4,
            y_m=[1.0] * 4,
            vx=[0.0] * 4,
            vy=[0.0] * 4,
        )
    )
    a, b = [
        build_segments(rows, np.array([3, 2, 0]), np.ones(3), x)
        for x in (np.array([1, 0, 1, -1]), np.array([1, 1, -1, 0]))
    ]
    assert list(a['sample']) == [2, 1, 0]
    assert list(reliable(a['counts'])) == [-1, 1, -1]
    for k in a.keys() - {'counts'}:
        np.testing.assert_array_equal(a[k], b[k])


def test_fast_linkage_matches_reference():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(27, 7))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mask = rng.random((len(x), len(x))) < 0.03
    mask = mask | mask.T
    for cut, labels in hierarchy(x @ x.T, mask, 'average', np.ones(len(x)), [0.15, 0.33, 0.6]):
        expected = average_linkage(x, mask, cut)
        assert sorted(sorted(np.flatnonzero(labels == i)) for i in np.unique(labels)) == sorted(map(sorted, expected))


@pytest.mark.parametrize('method', ['single', 'complete', 'average', 'duration'])
def test_overlap_veto_propagates_through_groups(method):
    scores = np.array([[1, 0.98, 0.85], [0.98, 1, 0.95], [0.85, 0.95, 1]])
    blocked = np.zeros((3, 3), bool)
    blocked[0, 2] = blocked[2, 0] = True
    _, labels = next(hierarchy(scores, blocked, method, np.ones(3), [0.1]))
    assert labels[0] == labels[1] != labels[2]


def test_empty_and_mixed_fragments_do_not_count_as_failed_links():
    ev = Evaluation(np.array([[6, 0], [1, 1], [0, 0], [0, 3], [0, 5]]))
    assert ev.edges(np.array([[0, 1], [0, 2], [0, 3], [3, 4]])) == (4, 1, 1, 2)
    assert ev.groups(np.array([0, 1, 2, 3, 3]))[:4] == (4, 3, 1, 1)
    assert ev.groups(np.zeros(5, int))[4] == pytest.approx(9 / 16)


def test_one_successor_and_no_occluded_shortcut():
    start = np.array([0.0, 1.2, 1.3, 1.5])
    end = np.array([1.0, 2.0, 2.0, 2.0])
    block = np.minimum.outer(end, end) - np.maximum.outer(start, start) > 0.3
    side = Side(np.arange(4), start, end, np.full(4, 10), np.zeros((4, 2, 4)), np.zeros(4, bool), {}, block)
    score = np.ones((4, 4)) * 0.99
    seen = {}
    for cfg, pairs in stitch_options(side, {}, dict(boost=score, linear=score)):
        assert len(pairs) <= 1
        seen[cfg] = len(pairs)
    assert seen['boost', 2, 'assignment', 0.75, 0] == 1
    assert seen['boost', 2, 'mutual', 0.75, 0.02] == 0


def test_exemplars_cannot_vote_for_themselves_or_a_simultaneous_player():
    blocked = np.eye(4, dtype=bool)
    blocked[3, 1] = True
    players, win, _ = assign(np.ones((4, 4)), blocked, {4: np.array([0]), 5: np.array([1])}, 'best')
    assert np.isneginf(win[:2]).all()
    assert players[3] == 4


def test_training_combinations_and_precision_gate():
    assert len(list(subsets('abcde'))) == 15
    tab = pl.DataFrame(
        dict(seg=['raw'] * 4, config=['a', 'a', 'b', 'b'], tp=[99, 99, 199, 50], fp=[1, 1, 1, 5], unverified=[0] * 4)
    )
    assert rank(tab, 'edges', 'safe')['config'][0] == 'a'


def test_consensus_selects_a_member_and_never_uses_another_group():
    from types import SimpleNamespace

    from scripts.draft_identity import consensus

    score = np.array([[0, 0.8, 0.99], [0.8, 0, 0.99], [0.99, 0.99, 0]])
    side = SimpleNamespace(length=np.array([100, 9, 12]))
    anchor, support = consensus(side, np.array([0, 0, 2]), score)
    assert list(anchor) == [0, 0, 2]
    np.testing.assert_allclose(support, [1, 0.85, 1])


def test_inner_selection_holds_out_both_games(tmp_path):
    import json

    from scripts.select_identity_lab import tables

    games = 'abcd'
    for seg in ('raw', 'gap'):
        for validation in games:
            for team in 'AB':
                prefix = tmp_path / f'{seg}-{validation}{team}'
                prefix.with_suffix('.json').write_text(json.dumps({'known': 80, 'rows': 100, 'mixed': 3}))
                rest = games.replace(validation, '')
                for train in ('fixed', rest, *[rest.replace(h, '') for h in rest]):
                    path = tmp_path / f'{prefix.name}-{train}'
                    path.with_suffix('.done').touch()
                    path.with_suffix('.groups.csv').write_text(f'config,mixed\n{train},7\n')
    frame = tables(tmp_path, games, 'groups')
    for row in frame.to_dicts():
        assert row['mixed'] == 7 and row['mixed_fragments'] == 3
        if row['config'] != 'fixed':
            assert row['game'] not in row['config']
            assert row['holdout'] not in row['config']
