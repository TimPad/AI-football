"""Synthetic fixtures only. Verify independence of review annotations and fold isolation."""

import numpy as np
import polars as pl
import pytest
from scripts.rank_switches import draft, identity_tracks, load_training, plan, proposals

from aifootball.perception.switch_ranking import (
    candidate_features,
    compare_rankers,
    contact_models,
    corroborated_changes,
    court_features,
    local_contrast,
    select_changes,
    training_rows,
)


def game():
    rows = []
    colors = []
    for track in range(4):
        for frame in range(100):
            fragment = track == 0 and frame >= 50
            x = 200 + track * 120 + frame * 2 + 105 * fragment
            rows.append(
                dict(
                    track_id=track,
                    frame_id=frame,
                    ts=frame / 25,
                    x1=x,
                    y1=200,
                    x2=x + 50,
                    y2=300,
                    conf=0.9,
                    role='player',
                    review_team='A',
                    split_reason='manual' if track == 0 and frame == 50 else None,
                )
            )
            colors.append([10, 190, 20] if fragment else [20, 10, 150 + 20 * track])
    return pl.DataFrame(rows), np.broadcast_to(
        np.array(colors, dtype=np.uint8)[:, None, None, :], (400, 32, 16, 3)
    ).copy()


def test_features_follow_source_pixels_and_ignore_review():
    rows, colors = game()
    a = candidate_features(rows, colors)
    assert a.filter(pl.col('frame_id') == 0).is_empty()
    jump = a.filter((pl.col('track_id') == 0) & (pl.col('frame_id') == 50))
    assert jump['m_jump'].item() == pytest.approx(1.05)
    assert jump['a_jump'].item() > 0
    assert a.filter(pl.col('track_id') > 0)['m_jump'].max() == pytest.approx(0)
    b = candidate_features(rows.reverse().drop('review_team', 'split_reason'), colors[::-1])
    assert b.drop('row').equals(a.drop('row'))
    assert np.array_equal(b['row'].to_numpy(), 399 - a['row'].to_numpy())
    with pytest.raises(ValueError, match='unique'):
        candidate_features(pl.concat([rows, rows]), np.tile(colors, (2, 1, 1, 1)))
    with pytest.raises(ValueError, match='crop'):
        candidate_features(rows, colors[:-1])


def test_rank_training_has_no_ids_and_ignores_negative_windows():
    rows, colors = game()
    features = candidate_features(rows, colors)
    state = rows.with_columns(x_m=pl.col('x1') / 50, y_m=pl.col('y1') / 50, vx=pl.lit(1.0), vy=pl.lit(0.0))
    local = local_contrast(rows, colors, features)
    features = features.hstack(court_features(rows, state, features)).with_columns(pl.Series('a_local', local))
    samples = training_rows(features, [{'track_id': 0, 'ts': 2.0}])
    assert set(samples.columns).isdisjoint({'track_id', 'frame_id', 'row', 'ts', 'review_team', 'split_reason'})
    assert 0 < samples.filter(pl.col('target_weight') > 0).height <= 2
    assert samples.height < features.height
    scores = compare_rankers(samples, features)
    assert all(len(s) == len(features) and np.isfinite(s).all() for s in scores.values())
    assert scores['consensus'].max() > 0
    gated, neighbours = contact_models(samples, features)
    assert np.allclose(scores['gated'], gated)
    assert np.allclose(scores['neighbours'], neighbours)
    with pytest.raises(ValueError, match='Ambiguous'):
        court_features(rows, pl.concat([state, state.head(1)]), features)


def test_protection_and_ranking_per_original_track():
    rows, colors = game()
    features = candidate_features(rows, colors)
    conf = np.where(features['frame_id'].to_numpy() == 50, 0.95, 0.8)
    q = proposals(rows, features, conf, limit=20, minimum=0.5)
    assert q
    assert all(x['track_id'] != 0 or abs(x['ts'] - 2) > 1 for x in q)
    assert all(
        x['track_id'] != y['track_id'] or abs(x['ts'] - y['ts']) > 1 for i, x in enumerate(q) for y in q[i + 1 :]
    )
    assert proposals(rows, features, conf, limit=0, minimum=0.5) == []
    with pytest.raises(ValueError, match='different'):
        proposals(rows.reverse(), features, conf, limit=1, minimum=0.8)
    with pytest.raises(ValueError, match='ranking'):
        select_changes(features, np.full(len(features), np.nan), limit=1)


def test_cannot_train_on_the_same_video_or_count_one_game_twice(tmp_path):
    p = tmp_path / 'fold.parquet'
    pl.DataFrame({'source_sha256': ['train'], 'target_weight': [1.0]}).write_parquet(p)
    assert load_training([p], 'test').columns == ['target_weight']
    with pytest.raises(ValueError, match='evaluation'):
        load_training([p], 'train')
    with pytest.raises(ValueError, match='Duplicate'):
        load_training([p, p], 'test')


def test_corrob_requires_continuity_and_distinct_neighbours():
    f = pl.DataFrame(
        {
            'track_id': [1, 1, 2, 3, 4, 5, 6],
            'ts': [0.0, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0],
            'm0.5_residual': [1.0] * 7,
            'm1.2_residual': [1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 1.0],
            'm_min_ht': [82] * 7,
            'm_edge': [30] * 7,
            'shared_overlap': [0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0],
            'a_contrast0.65': [0.2] * 7,
            'm_gap': [0.1] * 5 + [1.0, 1.0],
            'm0.5_speed': [0.0] * 5 + [2.0, 0.0],
        }
    )
    primary = np.array([0.95, 0, 0, 0, 0, 0, 0])
    secondary = np.array([0, 0.98, 0.89, 0.86, 0.85, 0.82, 0.8])
    assert [i for i, _, _ in corroborated_changes(f, primary, secondary)] == [0, 2, 6]
    assert [i for i, _, _ in corroborated_changes(f, primary, secondary, limit=1)] == [0]
    assert [i for i, _, _ in corroborated_changes(f, primary, secondary, blocked=[(2, 1)])] == [0, 6]


def test_draft_keeps_assignments_and_only_masks_short_fragments():
    rows, colors = game()
    rows = rows.with_columns(
        segment_id=pl.when((pl.col('track_id') == 0) & (pl.col('frame_id') >= 50))
        .then(4)
        .otherwise(pl.col('track_id')),
        review_track_id=pl.col('track_id'),
        needs_review=pl.lit(False),
    )
    features = candidate_features(rows, colors).with_columns(
        pl.lit(0.5).alias('m0.5_residual'), pl.lit(0.5).alias('m1.2_residual')
    )
    features = features.with_columns(pl.when(pl.col('track_id') == 3).then(1.0).otherwise(0.04).alias('m_gap'))
    targets = [(0, 50), (1, 1), (1, 96), (2, 51), (3, 51)]
    scores = np.array([0.9 if k in targets else 0 for k in features.select('track_id', 'frame_id').iter_rows()])
    assert proposals(rows, features, scores, limit=1, minimum=0.8) == []
    todo = proposals(rows, features, scores, limit=10, minimum=0.8)
    actions = plan(rows, features, todo)
    assert [x['action'] for x in actions] == ['mask_start', 'mask_end', 'split', 'hold']
    assert plan(rows, features, []) == []
    out = draft(rows, actions)
    assert out['review_track_id'].equals(rows['review_track_id'])
    assert out.filter(pl.col('exclude_from_identity'))['frame_id'].to_list() == [0, 96, 97, 98, 99]
    assert out['segment_id'].n_unique() == rows['segment_id'].n_unique() + 1
    assert out.filter(pl.col('split_reason') == 'manual')['frame_id'].to_list() == [50]
    selected = identity_tracks(out)
    assert selected.height == rows.height - 5
    assert selected['track_id'].equals(selected['segment_id'])
    assert selected['source_track_id'].equals(out.filter(~pl.col('exclude_from_identity'))['track_id'])
    with pytest.raises(ValueError, match='original'):
        draft(out, [])


def test_command_exports_new_tables_without_overwriting_inputs(tmp_path, monkeypatch):
    import json
    import sys

    from scripts import rank_switches

    rows, colors = game()
    rows = rows.with_columns(
        segment_id=pl.col('track_id'), review_track_id=pl.col('track_id'), needs_review=pl.lit(False)
    )
    features = candidate_features(rows, colors)
    monkeypatch.setattr(rank_switches, 'features_for_game', lambda *args: features)
    monkeypatch.chdir(tmp_path)
    rows.write_parquet('rows.parquet')
    meta = tmp_path / 'meta.json'
    meta.write_text(json.dumps(dict(source_sha256='test', target_fps=25)))
    train = training_rows(features, [dict(track_id=0, ts=2.0)])
    train.with_columns(pl.lit('other').alias('source_sha256')).write_parquet('training.parquet')
    cmd = 'test --tracks rows.parquet --video video.mp4 --meta meta.json --train training.parquet --draft draft.parquet --identity identity.parquet --output result.json'
    monkeypatch.setattr(sys, 'argv', cmd.split())
    rank_switches.main()
    assert json.loads((tmp_path / 'result.json').read_text())['method'] == 'dual'
    assert pl.read_parquet('rows.parquet').equals(rows)
    assert identity_tracks(pl.read_parquet('draft.parquet')).equals(pl.read_parquet('identity.parquet'))
    with pytest.raises(FileExistsError):
        rank_switches.main()
    meta.write_text(json.dumps(dict(source_sha256='test', target_fps=15)))
    monkeypatch.setattr(
        sys,
        'argv',
        cmd.replace('draft.parquet', 'draft2.parquet')
        .replace('identity.parquet', 'id2.parquet')
        .replace('result.json', 'new.json')
        .split(),
    )
    with pytest.raises(SystemExit):
        rank_switches.main()
    assert not (tmp_path / 'draft2.parquet').exists()
