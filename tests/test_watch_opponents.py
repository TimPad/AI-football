"""The input ZIPs, frozen decisions and all players in these tests are synthetic."""

import hashlib
import json
from copy import deepcopy
from uuid import UUID

import polars as pl
import pytest
from scripts.watch_opponents import add_opponent_positions, extend_rating, replay_opponents
from scripts.watch_video import _opponent_events, add_video_results

from aifootball.analytics.kit_identity import make_identities
from aifootball.analytics.opponent_movement import movement_report
from aifootball.analytics.opponent_stats import opponent_stats
from aifootball.service.ratings.schemas import MatchPointsView
from test_opponent_stats import HOME, event, game  # noqa: F401


@pytest.fixture
def report(game, tmp_path):
    package, frozen = game
    match, run = [str(UUID(int=n)) for n in (55, 66)]
    package.manifest.update(match_id=match, run_id=run)
    frozen['match_id'] = match
    frozen['lineup'][0]['display_name'] = 'Private roster label'
    for tracks in (package.tracks['tracks'], frozen['tracks']):
        tracks.extend([dict(tracks[1], track_id=i) for i in [4, 5, 6, 7]])
    # Four of five observed goals were assigned. An unrelated idle profile has no action.
    package.events['ledger'] = [
        event('shot', 5000, on_target=True, start_xy=[2.5, 3.0]),
        event('carry', 34000, period=2),
    ]
    windows = [
        dict(mode=mode, track_id=i + mode * 3, start_ms=a, end_ms=b)
        for mode in (0, 1)
        for i, a, b in [(2, 0, 40000), (3, 40000, 43000), (4, 43000, 46000)]
    ]
    evidence = make_identities(match, run, 'away', windows, [])
    view = opponent_stats(
        package, frozen, evidence['bindings'], side='away', players_on_pitch=5, aliases=evidence['aliases']
    )
    raw = json.dumps(frozen).encode()
    report = dict(
        match_id=match,
        run_id=run,
        players_on_pitch=5,
        side='away',
        evidence=evidence,
        view=view,
        diagnostics=dict(source_sha256='v', readings=['Private OCR']),
        snapshot_sha256=hashlib.sha256(raw).hexdigest(),
        content_hash=package.content_hash,
    )
    path = tmp_path / 'private.json'

    def read(**kwargs):
        path.write_text(json.dumps(report))
        return replay_opponents(package, frozen, raw, 5, 'away', json.loads(path.read_bytes()), **kwargs)

    original = opponent_stats(package, frozen, [], side='away', players_on_pitch=5)['rating']
    baseline = MatchPointsView.model_validate(original).model_dump(mode='json')
    baseline['items'][0]['display_name'] = 'Public name'
    return report, read, baseline


def test_replay_exports_only_observed_aliases_and_keeps_unattributed_goal_in_team_total(report):
    private, read, baseline = report
    alias, idle = private['evidence']['aliases']
    alias.update(shirt_number='03', display_name='Private OCR')
    current, active = read()
    pid = alias['player_id']
    assert list(active) == [pid]
    scoring = extend_rating(baseline, current, active, 'away')
    assert scoring['items'][0] == baseline['items'][0]
    assert scoring['items'][0]['player_id'] == HOME
    assert scoring['video_aliases'] == [dict(player_id=pid, side='away', display_name='Игрок ID-' + pid[:6].upper())]
    assert scoring['items'][1]['display_name'] == scoring['video_aliases'][0]['display_name']
    assert scoring['video_preview'] and not scoring['complete']
    assert scoring['missing']['goals_by_side']['away'] == dict(total=5, without_author=1)
    assert all(
        x not in json.dumps(scoring) for x in ('Private', idle['player_id'], 'shirt_number', 'track_id', 'evidence')
    )
    rows, goals = _opponent_events(current, active, 'away', {'away': 5})
    assert goals and sum(bool(r.get('goal')) for r in rows) == 5
    assert sum(r['player_id'] == pid and r.get('goal', False) for r in rows) == 4
    assert [r['start_xy'] for r in rows if r.get('goal') and r.get('start_xy')] == [[2.5, 3.0]]


@pytest.mark.parametrize(
    'bad',
    [
        'match_id',
        'run_id',
        'content_hash',
        'players_on_pitch',
        'side',
        'snapshot_sha256',
        'video',
        'score',
        'rename',
        'named',
        'overlap',
        'duplicate',
        'wrong_side',
        'frozen',
        'unknown_binding',
    ],
)
def test_stale_private_or_inconsistent_report_is_refused(report, bad):
    private, read, _ = report
    evidence = private['evidence']
    if bad == 'video':
        private['diagnostics']['source_sha256'] = 'different'
    elif bad == 'score':
        private['view']['rating']['items'][0]['rating'] = 1.0
    elif bad == 'rename':
        private['view']['rating']['items'][-1]['display_name'] = 'Do not publish'
    elif bad == 'named':
        evidence['roster_candidates'] = [dict(player_id=HOME)]
    elif bad == 'overlap':
        evidence['bindings'][1]['start_ms'] -= 1
    elif bad == 'duplicate':
        evidence['aliases'].append(evidence['aliases'][0])
    elif bad == 'wrong_side':
        evidence['aliases'][0]['side'] = 'home'
    elif bad == 'frozen':
        evidence['bindings'][0]['track_id'] = 1
    elif bad == 'unknown_binding':
        evidence['bindings'][0]['player_id'] = HOME
    else:
        private[bad] = 'different'
    with pytest.raises(ValueError):
        read()


@pytest.mark.parametrize('bad', ['changed', 'side', 'coverage', 'policy', 'extra'])
def test_publication_does_not_replace_an_existing_rating_or_override_the_gate(report, bad):
    _, read, baseline = report
    current, active = read()
    if bad == 'changed':
        baseline['items'][0]['parts'] = []
    elif bad == 'side':
        baseline['ready_sides'].append('away')
    elif bad == 'coverage':
        current['rating']['missing']['goals_by_side']['away']['without_author'] = 2
    elif bad == 'policy':
        baseline['policy']['goal_authors_min'] = 0.2
    elif bad == 'extra':
        extra = deepcopy(current['rating']['items'][0])
        extra['player_id'] = str(UUID(int=100))
        current['rating']['items'].append(extra)
    with pytest.raises(ValueError):
        extend_rating(baseline, current, active, 'away')


@pytest.mark.parametrize(
    'option',
    [
        {},
        {'side': 'both', 'file': 'bad'},
        {'side': 'away', 'file': 'site/static-api/data/private.json'},
        {'side': 'away', 'file': 'private.json', 'artifacts': 'site/static-api/data'},
    ],
)
def test_no_private_inputs_in_public_tree_or_implicit_side(tmp_path, option):
    root = tmp_path / 'site/static-api/data'
    root.mkdir(parents=True)
    pointer = root.parent / 'current.json'
    pointer.write_text('{"root":"/static-api/data"}')
    (root / 'matches.json').write_text('[{"id":"m"}]')
    (tmp_path / 'frozen.json').write_text('{"match_id":"m"}')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps(
            [
                dict(
                    video_opponents=option,
                    frozen='frozen.json',
                    source='source.zip',
                    package='result.zip',
                    players_on_pitch=5,
                )
            ]
        )
    )
    with pytest.raises(ValueError):
        add_video_results(tmp_path / 'site', manifest)
    assert 'video_matches' not in pointer.read_text()


def test_movement_replayed_only_for_active_ids_using_published_halves(game, report, tmp_path):
    package, frozen = game
    private, read, baseline = report
    package.manifest['camera_profile_id'] = 'camera'
    meta = dict(source_sha256='v', camera_profile_id='camera', target_fps=2, context_hash='context')
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    spans = [[0, 29], [31, 60]]
    periods = [dict(key='all', spans=spans)] + [dict(key=f'h{i}', spans=[span]) for i, span in enumerate(spans, 1)]
    analysis = dict(
        primary_period_key='all', periods=periods, pitch=package.report['pitch'], side_map=frozen['side_map']
    )
    state = pl.DataFrame(
        [
            (tid, t, x, 3, False)
            for tid in (2, 5)
            for t, x in [(1.0, 4), (1.5, 5), (29.0, 20), (29.5, 21), (32.0, 32), (32.5, 33), (33.0, 34)]
        ],
        schema=['track_id', 'ts', 'x_m', 'y_m', 'interpolated'],
        orient='row',
    )
    state.write_parquet(tmp_path / 'state.parquet')
    private['movement'] = movement_report(state, tmp_path, meta, package, private['evidence']['bindings'], spans)
    assert len(private['movement']['players']) == 2
    current, active = read(artifacts=tmp_path, analysis=analysis)
    scoring = extend_rating(baseline, current, active, 'away')
    [alias] = scoring['video_aliases']
    assert alias['metrics']['distance_m'] == 3 and alias['metrics']['observed_s'] == 1.5
    assert alias['period_metrics']['2']['distance_m'] == 2
    assert not any('metrics' in item for item in scoring['items'])
    stats = dict(period='all', positions=[], positions_orientation='halves')
    add_opponent_positions(stats, analysis, [alias])
    [pos] = stats['positions']
    assert pos == dict(player_id=alias['player_id'], side='away', x=5.83, y=12.17, observed_s=1.5)
    with pytest.raises(ValueError, match='orientation'):
        add_opponent_positions(dict(stats, positions_orientation='attack'), analysis, [alias])
    with pytest.raises(ValueError, match='periods'):
        read(artifacts=tmp_path, analysis=dict(analysis, periods=periods[:-1]))
    private['movement']['players'][alias['player_id']]['metrics']['distance_m'] = 9999
    with pytest.raises(ValueError, match='does not match'):
        read(artifacts=tmp_path, analysis=analysis)
    assert 'metrics' not in next(iter(read()[1].values()))
