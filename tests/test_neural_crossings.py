"""Synthetic identity windows. No video or organizer data."""

import numpy as np
import pytest
import torch
from scripts.retrack_crossings import fold, run

from aifootball.perception.neural_crossings import (
    crossing_windows,
    fit_change_head,
    fit_metric,
    predict_changes,
    reassociate,
    shortlist,
    trajectory_scores,
)


def test_temporal_windows_never_cross_ids_and_sort_crops():
    tr = np.repeat([10, 25], 9)
    t = np.tile(np.arange(9) * 0.1, 2)
    q = np.zeros(18)
    partner = np.full(18, -1)
    q[4] = 0.5
    partner[4] = 13
    selected = np.arange(18)[::-1]
    order, intervals, other = crossing_windows(tr, t, np.array([5, 12]), selected, q, partner)
    assert np.array_equal(selected[order], np.arange(18))
    assert other.tolist() == [25, -1]
    assert intervals[0, 0].tolist() == [[0, 5], [5, 9], [9, 14], [14, 18]]
    assert (intervals[1] >= 9).all()
    with pytest.raises(ValueError, match='same track'):
        crossing_windows(tr, t, np.array([9]), selected, q, partner)


def test_retracking_needs_two_complete_trajectory_pairs():
    a, b = torch.eye(2)
    samples = torch.stack([torch.stack(p) for p in [(a, a, b, b), (a, b, b, a), (a, b, b, a), (a, a, a, b)]])
    ok = torch.ones((4, 4), dtype=torch.bool)
    ok[2, 1] = False
    _, _, gain, total, chosen = reassociate(samples, ok)
    assert chosen.tolist() == [False, True, False, False]
    assert gain[1] == 1 and gain[2] == 0
    assert total[1] == 1 and total[0] == -1


def test_metric_and_change_head_train_and_reject_leakage():
    cpu = torch.device('cpu')
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 632)).astype('float32')
    labels = np.repeat([15, 21], 32)
    metric = fit_metric([(x, labels, np.ones(len(x)))], cpu, steps=2)
    source = dict(
        quality=np.ones(len(x), dtype='float32'),
        order=np.arange(len(x)),
        windows=np.tile(np.array([[0, 10], [10, 14], [32, 50], [52, 60]]), (2, 3, 1, 1)),
    )
    out = trajectory_scores(metric, x, source, cpu)
    assert out.shape == (2, 3, 11)
    assert np.isfinite(out).all()
    y = np.zeros(64, dtype=np.int8)
    y[1] = 2
    head = fit_change_head([(x, y, labels, np.arange(64) * 0.1)], cpu, steps=2)
    assert np.isfinite(predict_changes(head, x)).all()
    with pytest.raises(ValueError, match='test recording'):
        fold(['x', 'y'], 'y', cpu)
    with pytest.raises(ValueError, match='training data'):
        run(dict(training=['x']), 'x', cpu)


def test_selection_rejects_repeated_edges_and_unreliable_swaps():
    a = np.ones(4)
    raw = dict(
        ix=np.arange(4),
        ids=np.array([9, 9, 13, 14]),
        ts=np.array([2.0, 2.2, 2.0, 4.0]),
        m_min_ht=85 * a,
        m_edge=45 * a,
        m_gap=0.1 * a,
        **{'a_contrast0.65': a, 'a_contrast1.6': a, 'm0.5_residual': a},
    )
    out = dict(
        row=raw['ix'],
        score=0.8 * a,
        base=0.6 * a,
        spread=0.1 * a,
        appearance=0.5 * a,
        visible=2 * a,
        paired=np.array([2, 2, 0, 2]),
        gain=0.2 * a,
        mutual=0.1 * a,
        chosen=np.array([13, 13, 9, 12]),
        agreement=0.9 * a,
    )
    result = shortlist(raw, out, [(14, 3.8)])
    assert [(r['track_id'], r['channel']) for r in result] == [(9, 'exchange'), (13, 'change')]
    assert shortlist(raw, out, [], limit=0) == []
    out['score'][0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        shortlist(raw, out, [])


def test_training_labels_ignore_unknown_players_and_new_tracks():
    from scripts.prepare_crossings import supervision

    ids = np.repeat([10, 20], 4)
    t = np.tile(np.arange(4) * 0.1, 2)
    labels = np.array([1, 1, 2, 2, 1, -1, 2, 2])
    assert supervision(ids, t, np.array([1, 2, 3, 5, 6, 7]), labels).tolist() == [1, 2, 1, 0, 0, 0]


def test_reciprocal_swaps_compose_and_respect_manual_boundaries(monkeypatch):
    import polars as pl
    from scripts import select_crossings as sc

    ids = np.repeat([1, 2, 3], 100)
    ts = np.tile(np.arange(100) / 10, 3)
    boxes = ids.copy()
    boxes[(ids == 1) & (ts >= 3)] = 2
    boxes[(ids == 2) & (ts >= 3)] = 1
    boxes[(ids == 1) & (ts >= 6)] = 3
    boxes[(ids == 3) & (ts >= 6)] = 2
    rows = pl.DataFrame(
        dict(
            track_id=ids,
            segment_id=ids,
            review_track_id=ids,
            review_team=['A'] * len(ids),
            frame_id=(ts * 10).round().astype(int),
            ts=ts,
            exclude_from_identity=False,
            x1=boxes * 20,
            x2=boxes * 20 + 5,
            y1=1,
            y2=15,
            torso_l=1,
            torso_a=2,
            torso_b=3,
        )
    )
    ix = np.array([30, 130, 60, 260])
    raw = dict(ix=ix, ids=ids[ix], ts=ts[ix])

    def events(*args):
        return [
            dict(index=i, track_id=int(ids[j]), ts=float(ts[j]), score=float(i), continuation=k)
            for i, (j, k) in enumerate(zip(ix, [2, 1, 3, 1], strict=True))
        ]

    monkeypatch.setattr(sc, 'shortlist', events)
    assert not sc.reciprocal_pairs(events()[:1], ids, ts)
    assert not sc.reciprocal_pairs(events()[:2], ids[ts < 3.2], ts[ts < 3.2])
    _, links, out = sc.review(rows, raw, {}, [])
    assert [link['at'] for link in links] == [3, 6]
    assert out['track_id'].to_list() == boxes.tolist()
    assert out['review_track_id'].to_list() == ids.tolist()
    assert rows['track_id'].to_list() == ids.tolist()
    protected = rows.with_columns(
        segment_id=pl.when((pl.col('track_id') == 2) & (pl.col('ts') >= 3)).then(4).otherwise(pl.col('segment_id'))
    )
    _, links, _ = sc.review(protected, raw, {}, [])
    assert [link['at'] for link in links] == [6]
    with pytest.raises(ValueError, match='different observations'):
        sc.review(rows, dict(raw, ts=ts[ix] + 1), {}, [])
