"""Public static projection of replayed actions. Synthetic records only."""

import json
from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4

import pytest
from scripts.watch_video import add_video_results, project, restore_public_halves, retain_public_movement, view


def test_pass_counts_include_missing_positions_and_keep_private_evidence_out():
    base = dict(
        source=dict(run_published=True, run_id=None, published=True, revision=1, analysis_scope='full'),
        periods=[dict(key='all', label='Весь матч')],
        period='all',
        pitch=None,
        positions=[],
        positions_orientation=None,
        player_actions=[{'side': 'home', 'player_id': str(uuid4()), 'shots_total': 15}],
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
    assert result['player_actions'] == []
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


def test_prior_movement_keeps_current_halves_and_whitelists_compatible_missing_halves():
    metrics = dict(distance_m=20, observed_s=10, m_per_min=120, hsr_m=0, sprints=0, vmax_ms=3, heatmap_s=[[10]])
    player = dict(player_id='p', side='home', metrics=metrics, period_metrics={'1': metrics})
    current = dict(match_id='m', run_id='r', periods=[{'key': 'h1'}, {'key': 'h2'}], players=[player])
    legacy = dict(current, players=[dict(player_id='p', side='home', metrics=metrics)])
    retain_public_movement(current, legacy)
    assert player['period_metrics'] == {'1': metrics}
    old = dict(metrics, distance_m=80, track_id=27, metric_notes={'distance_m': 'private'})
    previous = dict(current, players=[dict(player, period_metrics={'1': old, '2': old, '3': old})])
    retain_public_movement(current, previous)
    assert player['period_metrics'] == {'1': metrics, '2': dict(metrics, distance_m=80, heatmap_partial=False)}


def _published_halves():
    source_video = {'sha256': 'a' * 64}
    periods = [
        {'key': 'all', 'spans': [[0, 100]]},
        {'key': 'h1', 'spans': [[0, 50]]},
        {'key': 'h2', 'spans': [[50, 100]]},
    ]
    pitch = dict(length_m=2, width_m=1, cell_m=1, orientation='camera')
    public = dict(
        match_id='match',
        run_id='run',
        side_map={'A': 'home', 'B': 'away'},
        pitch=pitch,
        primary_period_key='all',
        periods=periods,
        players=[dict(player_id='p', side='home', metrics={'heatmap_s': [[9], [4]]})],
    )
    tracks = [
        {'track_id': 1, 'team': 'A', 'role': 'player', 'intervals': [[10, 19]]},
        {'track_id': 2, 'team': 'A', 'role': 'player', 'intervals': [[50, 54]]},
        {'track_id': 3, 'team': 'A', 'role': 'player', 'intervals': [[61, 62]]},
    ]
    source = SimpleNamespace(
        manifest=dict(match_id='match', run_id='original', primary_period_key='all', source_video=source_video),
        report={'pitch': pitch, 'periods': deepcopy(periods)},
        tracks={'tracks': deepcopy(tracks)},
        content_hash='b' * 64,
    )
    source.report['periods'][1]['players'] = [
        dict(track_id=1, team='A', observed_s=9, distance_m=10, heatmap_s=[[9], [0]], label='private')
    ]
    source.report['periods'][2]['fragments'] = [
        dict(track_id=2, team='A', observed_s=4, distance_m=8, heatmap_cells=[[1, 0, 4]])
    ]
    snapshot = dict(
        match_id='match',
        run_id='run',
        video=source_video,
        side_map={'A': 'home', 'B': 'away'},
        lineup=[dict(player_id='p', side='home')],
        assigned={'1': 'p', '2': 'p', '3': 'p'},
        tracks=tracks,
        splits=[],
    )
    return public, source, snapshot


def test_restore_public_halves_preserves_only_observed_cells_and_excludes_private_data():
    public, source, snapshot = _published_halves()
    restore_public_halves(public, source, snapshot)
    first, second = public['players'][0]['period_metrics'].values()
    assert first['heatmap_s'] == [[9], [0]] and first['heatmap_partial'] is False
    assert second['heatmap_s'] == [[0], [4]] and second['heatmap_partial'] is True
    assert second['distance_m'] is None and second['m_per_min'] is None
    assert 'track_id' not in json.dumps(public) and 'private' not in json.dumps(public)
    copied = deepcopy(public)
    restore_public_halves(copied, source, snapshot)
    assert copied == public


@pytest.mark.parametrize(
    'change',
    [
        lambda analysis, source, frozen: frozen.update(run_id='other'),
        lambda analysis, source, frozen: frozen.update(match_id='other'),
        lambda analysis, source, frozen: frozen.update(video={'sha256': 'c' * 64}),
        lambda analysis, source, frozen: frozen['assigned'].update({'1': 'unpublished'}),
        lambda analysis, source, frozen: frozen['tracks'][0].update(team='B'),
        lambda analysis, source, frozen: frozen['tracks'][0].update(intervals=[[11, 19]]),
        lambda analysis, source, frozen: source.report['periods'][1].update(spans=[[1, 50]]),
        lambda analysis, source, frozen: source.report['periods'][1]['players'][0].update(heatmap_s=[[8], [1]]),
    ],
)
def test_restore_public_halves_rejects_mismatched_release_before_updates(change):
    public, source, snapshot = _published_halves()
    change(public, source, snapshot)
    saved = deepcopy(public)
    with pytest.raises(ValueError):
        restore_public_halves(public, source, snapshot)
    assert public == saved


@pytest.mark.parametrize('mode', ['default', 'source', 'archive', 'wrong_archive', 'wrong_options'])
def test_manifest_restores_halves_only_on_request_and_before_marking_complete(tmp_path, monkeypatch, mode):
    public, source, snapshot = _published_halves()
    root = tmp_path / 'static-api/new'
    target = root / 'public/matches/match/analysis/index.json'
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(public))
    pointer = root.parent / 'current.json'
    pointer.write_text('{"root":"/static-api/new"}')
    (root / 'matches.json').write_text('[{"id":"match"}]')
    private = tmp_path / 'private'
    private.mkdir()
    (private / 'frozen.json').write_text(json.dumps(snapshot))
    record = dict(source='source.zip', package='actions.zip', frozen='frozen.json', players_on_pitch=5)
    saved = deepcopy(source)
    saved.manifest['run_id'] = snapshot['run_id']
    if mode == 'source':
        record['restore_halves'] = {}
    if mode in ('archive', 'wrong_archive'):
        record['restore_halves'] = {'archive': 'saved.zip', 'attachment_root': 'media'}
        # Older source is missing the short fragments. Only the matching archive can supply them.
        source.report['periods'][2]['fragments'] = []
    if mode == 'wrong_archive':
        saved.tracks['tracks'][0]['role'] = 'goalkeeper'
    if mode == 'wrong_options':
        record['restore_halves'] = {'wrong_key': True}
    manifest = private / 'manifest.json'
    manifest.write_text(json.dumps([record]))
    packages = {private / 'source.zip': source, private / 'saved.zip': saved}
    monkeypatch.setattr('scripts.watch_video.validate_result', packages.__getitem__)
    monkeypatch.setattr('scripts.watch_video.project', lambda *args, **kwargs: 'match')
    if mode.startswith('wrong'):
        with pytest.raises(ValueError, match='Incompatible movement archive|Invalid restore_halves'):
            add_video_results(tmp_path, manifest)
        assert 'video_matches' not in json.loads(pointer.read_bytes())
        assert json.loads(target.read_bytes()) == public
        return
    assert add_video_results(tmp_path, manifest) == ['match']
    result = json.loads(target.read_bytes())
    if mode == 'default':
        assert result == public
    else:
        halves = result['players'][0]['period_metrics']
        assert halves['1']['heatmap_s'] == [[9], [0]]
        assert halves['2']['heatmap_s'] == [[0], [4]]
        assert 'track_id' not in json.dumps(result)


def _video_rating():
    from aifootball.ratings.match_points import load_policy

    pid = str(uuid4())
    player = dict(player_id=pid, side='away', display_name='Public')
    ratings = dict(
        model_version='match-points-v2',
        ready=True,
        ready_sides=['away'],
        complete=False,
        items=[dict(player, display_name='Internal', rating=7.0, goalkeeper=False, parts=[])],
        missing=dict(
            goals_total=1,
            goals_without_author=0,
            actions_without_player=0,
            goalkeeper_unknown=[],
            without_on_court=0,
            partial_categories=[],
            goals_by_side=dict(away=dict(total=1, without_author=0)),
            unlabelled_sides=['home'],
        ),
        best_player_id=pid,
        on_court_source='video',
        policy=load_policy(),
    )
    original = dict(ratings, items=[], ready=False, ready_sides=[], best_player_id=None)
    return dict(
        auto=dict(rating=original, video_rating_preview=ratings),
        original=original,
        protocol=dict(lineup=[player.copy()]),
        allowed={pid: player},
        preview_sides=['away'],
    )


def test_preview_is_opt_in_and_only_uses_public_names():
    from scripts.watch_video import _rating

    args = _video_rating()
    previous = deepcopy(args)
    assert _rating(**dict(args, preview_sides=None))['items'] == []
    result = _rating(**args)
    assert result['video_preview'] and not result['complete']
    assert [r['display_name'] for r in result['items']] == ['Public']
    assert args == previous


@pytest.mark.parametrize(
    'bad', ['side', 'roster', 'cv', 'private', 'original', 'wrong_player', 'wrong_best', 'no_preview']
)
def test_preview_cannot_broaden_or_replace_a_public_cohort(bad):
    from scripts.watch_video import _rating

    args = _video_rating()
    preview = args['auto']['video_rating_preview']
    if bad == 'side':
        args['preview_sides'] = ['home']
    elif bad == 'roster':
        args['protocol']['lineup'] = []
    elif bad == 'cv':
        args['allowed'].clear()
    elif bad == 'private':
        args['protocol']['lineup'][0]['display_name'] = 'Redacted'
    elif bad == 'original':
        args['original'] = preview
    elif bad == 'wrong_player':
        preview['items'][0]['player_id'] = str(uuid4())
    elif bad == 'wrong_best':
        preview['best_player_id'] = str(uuid4())
    elif bad == 'no_preview':
        args['auto'].pop('video_rating_preview')
    with pytest.raises(ValueError):
        _rating(**args)


def test_reviewed_goals_count_each_shot_once_without_inventing_a_position():
    from scripts.watch_video import _reviewed_finishes, totals

    preview = _video_rating()['auto']['video_rating_preview']
    pid = preview['items'][0]['player_id']
    shot = dict(
        kind='shot', side='away', start_ms=2000, player_id=pid, period=1, track_id=8, start_xy=[22, 5], on_target=False
    )
    hint = dict(
        side='away', player_id=pid, assist_player_id=None, at_ms=2000, period=1, assist_ms=None, assist_track_id=None
    )
    new = dict(hint, period=2, at_ms=4000)
    rows = _reviewed_finishes([shot], [hint, new], preview, dict(away=2))
    assert totals(rows) == {'shot': 2, 'on_target': 2}
    assert [r['start_xy'] for r in rows] == [[22, 5], None]
    assert all(r['goal'] for r in rows) and not shot['on_target']
    with pytest.raises(ValueError):
        _reviewed_finishes([shot], [hint], preview, dict(away=2))
    with pytest.raises(ValueError):
        _reviewed_finishes([shot], [dict(hint, assist_player_id=str(uuid4()))], preview, dict(away=1))
