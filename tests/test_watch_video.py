"""Public static projection of replayed actions. Synthetic records only."""

import json

import pytest
from scripts.watch_video import add_video_results, project, retain_public_movement, view


def test_pass_counts_include_missing_positions_and_keep_private_evidence_out():
    base = dict(
        source=dict(run_published=True, run_id=None, published=True, revision=1, analysis_scope='full'),
        periods=[dict(key='all', label='Весь матч')],
        period='all',
        pitch=None,
        positions=[],
        positions_orientation=None,
    )
    event = dict(
        id='private-event',
        kind='pass',
        side='home',
        period=1,
        player_id=None,
        recipient_id=None,
        start_xy=[1, 2],
        end_xy=[4, 6],
        success=True,
        shot_id=None,
        start_ms=1000,
        direction='unknown',
        track_id=13,
        evidence='private-evidence',
    )
    result = view(base, [event, dict(event, id='second', success=False, end_xy=None)], 'match')
    rows = {r['key']: r for r in result['rows']}
    assert rows['passes_total']['home']['value'] == 2
    assert rows['passes_accurate']['home']['value'] == 50
    assert rows['passes_accurate']['away']['value'] is None
    assert len(result['passes']) == 1
    assert result['passes'][0]['length_m'] == 5
    assert result['passes'][0]['verified'] is False
    assert 'track_id' not in json.dumps(result)
    assert 'private-' not in json.dumps(result)


def test_wrong_run_rejected_before_package_access(tmp_path):
    root = tmp_path / 'public/matches/example'
    for folder in ('analysis', 'match-rating'):
        (root / folder).mkdir(parents=True)
    (root / 'index.json').write_text('{"id":"example","public_protocol_id":"p"}')
    (root / 'analysis/index.json').write_text('{"match_id":"example","run_id":"other","players":[]}')
    (root / 'match-rating/index.json').write_text('{}')
    frozen = tmp_path / 'frozen.json'
    frozen.write_text('{"match_id":"example","run_id":"first"}')
    with pytest.raises(ValueError, match='Missing public match'):
        project(tmp_path, tmp_path / 'source', tmp_path / 'package', frozen, 5)


def test_unpublished_match_cannot_enable_view(tmp_path):
    root = tmp_path / 'static-api/new'
    root.mkdir(parents=True)
    pointer = root.parent / 'current.json'
    pointer.write_text('{"root":"/static-api/new"}')
    (root / 'matches.json').write_text('[]')
    (tmp_path / 'frozen.json').write_text('{"match_id":"unpublished"}')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('[{"source":"s.zip","package":"p.zip","frozen":"frozen.json","players_on_pitch":5}]')
    with pytest.raises(ValueError, match='Unknown or duplicate'):
        add_video_results(tmp_path, manifest)
    assert 'video_matches' not in json.loads(pointer.read_bytes())


def test_prior_movement_requires_same_publication_and_player_and_keeps_only_public_fields():
    metrics = dict(distance_m=54, observed_s=52, m_per_min=62, hsr_m=0, sprints=0, vmax_ms=4, heatmap_s=None)
    player = dict(player_id='p', side='home', metrics=dict(metrics, distance_m=None))
    data = dict(match_id='m', run_id='r', players=[player])
    old = dict(data, players=[dict(player, metrics=dict(metrics, track_id=27))])
    with pytest.raises(ValueError, match='Different published analysis'):
        retain_public_movement(data, dict(old, run_id='different'))
    with pytest.raises(ValueError, match='Player identity changed'):
        retain_public_movement(data, dict(old, players=[dict(player, side='away')]))
    retain_public_movement(data, old)
    assert player['metrics'] == metrics
    player['metrics']['distance_m'] = 73
    retain_public_movement(data, old)
    assert player['metrics']['distance_m'] == 73
