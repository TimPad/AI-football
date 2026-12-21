"""Synthetic players and crossing paths. No organizer storage required."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.teammate_switches import apply_splits, find_switches, sample_indices


def match(cross=True, *, both=True, opponents=False):
    data = []
    for track in range(1, 11):
        for frame in range(100):
            person = track % 2
            if track <= 2 and cross and frame >= 50 and (both or track == 1):
                person = 1 - person
            if track <= 2:
                side = 1 if track == 1 else -1
                offset = abs(frame - 50) if cross else frame - 50
                x = 300 + side * 2 * offset
            else:
                x = 500 + track * 60
            data.append(
                dict(
                    track_id=track,
                    review_track_id=track + 20,
                    segment_id=track,
                    frame_id=frame,
                    ts=frame / 25,
                    x1=x,
                    y1=50,
                    x2=x + 42,
                    y2=170,
                    conf=0.9,
                    in_pitch=True,
                    role='player',
                    review_team='B' if opponents and track % 2 else 'A',
                    split_reason=None,
                    needs_review=False,
                    person=person,
                )
            )
    raw = pl.DataFrame(data)
    ids = sample_indices(raw)
    emb = np.eye(2)[raw['person'].to_numpy()[ids]]
    return raw.drop('person'), ids, emb, {track + 20: str(track % 2) for track in range(1, 11)}


def test_reciprocal_switch_without_relinking_or_copying_identity():
    rows, ids, features, labels = match()
    changes = find_switches(rows, ids, features, labels)
    assert [c.track_id for c in changes] == [1, 2]
    assert changes == find_switches(rows, ids, features, {})
    assert all(abs(c.frame_id - 50) <= 5 for c in changes)
    assert changes == find_switches(rows, ids, features, {k: v for k, v in labels.items() if k > 22})
    result = apply_splits(rows, changes)
    assert result['segment_id'].n_unique() == 12
    assert result.filter(pl.col('needs_review'))['review_track_id'].unique().sort().to_list() == [21, 22]
    assert result.drop('segment_id', 'needs_review', 'split_reason').equals(
        rows.drop('segment_id', 'needs_review', 'split_reason')
    )
    assert result.group_by('segment_id').agg(pl.col('track_id').n_unique())['track_id'].max() == 1


def test_same_players_pass_and_keep_their_ids():
    assert not find_switches(*match(False))
    assert not find_switches(*match(opponents=True))


def test_user_labels_never_become_their_own_evidence():
    rows, ids, features, labels = match(both=False)
    assert not find_switches(rows, ids, features, {21: 'first', 22: 'second'})
    assert not find_switches(rows, ids, features, {})
    with pytest.raises(ValueError):
        find_switches(rows, ids, features[:-1], labels)
    with pytest.raises(ValueError):
        find_switches(rows, ids * 0, features, labels)


def test_previous_boundaries_and_pending_status_are_protected():
    rows, ids, features, labels = match()
    changes = find_switches(rows, ids, features, labels)
    mask = (pl.col('track_id') == 1) & (pl.col('frame_id') >= 51)
    rows = rows.with_columns(
        segment_id=pl.when(mask).then(42).otherwise(pl.col('segment_id')),
        split_reason=pl.when(mask & (pl.col('frame_id') == 51)).then(pl.lit('manual')).otherwise(None),
        needs_review=pl.col('track_id') == 3,
    )
    result = apply_splits(rows, changes)
    assert result.filter(pl.col('track_id') == 1).equals(rows.filter(pl.col('track_id') == 1))
    assert result.filter(pl.col('track_id') == 3)['needs_review'].all()
    assert result['segment_id'].n_unique() == 12
    assert result.filter(pl.col('track_id') == 2)['segment_id'].max() == 43


def test_brief_full_occlusion_is_enough_only_with_two_crossed_appearances():
    rows, ids, features, labels = match()
    single = rows.filter(
        (pl.col('track_id') != 2) | (pl.col('frame_id') == 50) | ((pl.col('frame_id') - 50).abs() > 10)
    )
    idx = sample_indices(single)
    identity = np.where(
        single['track_id'].to_numpy() <= 2,
        (single['track_id'].to_numpy() % 2) ^ (single['frame_id'].to_numpy() >= 50),
        single['track_id'].to_numpy() % 2,
    )
    cuts = find_switches(single, idx, np.eye(2)[identity[idx]], {})
    assert len(cuts) == 2
    assert not find_switches(single, idx, np.ones((len(idx), 2)), {})
    corrected = single.with_columns(
        review_team=pl.when((pl.col('track_id') == 1) & (pl.col('frame_id') < 50))
        .then(pl.lit('B'))
        .otherwise('review_team')
    )
    assert not find_switches(corrected, idx, np.eye(2)[identity[idx]], {})


def test_partial_box_recovering_full_height_is_not_a_contact_switch():
    from aifootball.perception.teammate_switches import _choose, _Match

    rows, _, _, _ = match()
    first = rows.filter(pl.col('track_id') == 1).with_columns(
        y1=pl.when(pl.col('frame_id').is_between(47, 49)).then(135).otherwise(50)
    )
    other = rows.filter(pl.col('track_id') == 2)
    raw = (
        pl.concat([first, other], how='vertical_relaxed')
        .filter(pl.col('frame_id') != 48)
        .with_columns(ts=pl.when(pl.col('frame_id') >= 50).then(pl.col('ts') + 0.10).otherwise('ts'))
    )
    obs = _Match(raw, (1920, 1080))
    assert not _choose(obs, [(49, 'A', 0.50, 0.5, 0.08, 0.59, 0, 1, 3)])


def test_visible_return_requires_a_second_break_and_reverse_appearance_change():
    from aifootball.perception.teammate_switches import _choose, _Match

    rows, _, _, _ = match()
    obs = _Match(rows, (1920, 1080))
    obs.dt[50] = 0.4
    obs.jump[50] = 0.52
    obs.jump[78] = 0.37
    obs.scale[78] = 0.45
    initial = (50, 'A', 0.5, 0.5, 0.4, 0.6, 0, 1, 5)
    back = (78, 'A', 0.40, 0.0, 0.04, 0.0, 1, 0, 5)
    assert [c.frame_id for c in _choose(obs, [initial, back])] == [50, 78]
    obs.jump[78] = 0
    assert len(_choose(obs, [initial, back])) == 1


def test_offline_export_preserves_original_rows_and_only_adds_two_boundaries(tmp_path):
    import json

    from scripts.refine_teammates import write_results

    from aifootball.perception.teammate_switches import appearance

    rows, indices, vectors, labels = match()
    colors = np.zeros((len(indices), 32, 16, 3), dtype=np.uint8)
    features = appearance(np.pad(vectors, ((0, 0), (0, 510))), colors)
    assert features.shape == (len(indices), 577)
    assert np.allclose((features[:, 512:].reshape(-1, 5, 13) ** 2).sum(axis=-1), 0.04)
    stats = write_results(rows, indices, features, labels, (1920, 1080), tmp_path)
    assert stats == dict(observations=len(rows), samples=len(indices), proposed=2, added=2)
    result = pl.read_parquet(tmp_path / 'automatic.parquet')
    assert result.drop('segment_id', 'split_reason', 'needs_review').equals(
        rows.drop('segment_id', 'split_reason', 'needs_review')
    )
    assert result['segment_id'].n_unique() == 12
    proposals = json.loads((tmp_path / 'proposals.json').read_text())
    assert [r['track_id'] for r in proposals if r['applied']] == [1, 2]
    with pytest.raises(ValueError, match='Features'):
        write_results(rows, indices[::-1], features, labels, (1920, 1080), tmp_path)
