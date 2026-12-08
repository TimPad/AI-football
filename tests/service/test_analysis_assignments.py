from uuid import uuid4

from test_analysis_exchange import events_doc, result_zip

from .test_analysis_import import upload
from .test_analysis_jobs import analytics_match, grant, new_job  # noqa: F401


def import_run(client, match, mutate=None):
    job = new_job(client, match)
    response = upload(client, match, result_zip(job, mutate=mutate))
    assert response.status_code == 200, response.text
    return response.json()


def assignments(run, overlap=False):
    home = next(p['player_id'] for p in run['context']['rosters'] if p['side'] == 'home')
    away = next(p['player_id'] for p in run['context']['rosters'] if p['side'] == 'away')
    return [{'track_id': 1, 'player_id': home}, {'track_id': 2, 'player_id': home}, {'track_id': 3, 'player_id': away}]


def save_assignments(client, match, run, values=None, absent=None):
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': {'A': 'home', 'B': 'away'},
        'assignments': values if values is not None else assignments(run),
    }
    if absent is not None:
        body['absent_players'] = absent
    return client.put(f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/assignments', json=body)


def command(client, match, run, kind, request_id=None, analysis_revision=None):
    if analysis_revision is None:
        analysis_revision = client.get(f'/api/v1/matches/{match["id"]}/analysis').json()['analysis_revision']
    return client.post(
        f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/{kind}',
        json={
            'request_id': request_id or str(uuid4()),
            'expected_revision': run['revision'],
            'expected_analysis_revision': analysis_revision,
        },
    )


def test_confirm_identity_aggregate_and_idempotence(admin_client, analytics_match):
    run = import_run(admin_client, analytics_match)
    saved = save_assignments(admin_client, analytics_match, run)
    assert saved.status_code == 200, saved.text
    run = saved.json()
    request_id = str(uuid4())
    confirmed = command(admin_client, analytics_match, run, 'confirm', request_id, 0)
    assert confirmed.status_code == 200, confirmed.text
    result = confirmed.json()
    home = next(p for p in result['players'] if p['side'] == 'home')
    assert home['metrics']['distance_m'] == 210
    assert home['metrics']['observed_s'] == 180
    assert home['metrics']['m_per_min'] == 70
    assert len(home['track_ids']) == 2
    assert command(admin_client, analytics_match, run, 'confirm', request_id, 0).json() == result
    assert save_assignments(admin_client, analytics_match, result).status_code == 409
    history = admin_client.get(f'/api/v1/players/{home["player_id"]}/analysis').json()
    assert history['match_count'] == 1
    assert history['matches'][0]['metrics']['distance_m'] == 210


def test_overlapping_fragments_block_confirm_without_erasing_prior(admin_client, analytics_match):
    def overlap(m, r, t, c):
        t['tracks'][1]['intervals'] = [[30, 150]]

    run = import_run(admin_client, analytics_match, overlap)
    saved = save_assignments(admin_client, analytics_match, run)
    assert saved.status_code == 200, saved.text
    assert command(admin_client, analytics_match, saved.json(), 'confirm').status_code == 422
    assert admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').json()['active_run_id'] is None
    values = assignments(run)
    values[1] = {'track_id': 2, 'excluded_reason': 'Дублирующий трек'}
    corrected = save_assignments(admin_client, analytics_match, saved.json(), values)
    assert corrected.status_code == 200
    assert command(admin_client, analytics_match, corrected.json(), 'confirm').status_code == 200


def test_confirm_accepts_a_short_track_inside_a_longer_track(admin_client, analytics_match):
    def nested(m, r, t, c):
        t['tracks'][1]['intervals'] = [[20, 20.7]]
        r['periods'][0]['players'][1].update(observed_s=0.7, distance_m=1.4, m_per_min=120)

    run = import_run(admin_client, analytics_match, nested)
    saved = save_assignments(admin_client, analytics_match, run)
    assert saved.status_code == 200, saved.text
    confirmed = command(admin_client, analytics_match, saved.json(), 'confirm')
    assert confirmed.status_code == 200, confirmed.text
    home = next(p for p in confirmed.json()['players'] if p['side'] == 'home')
    assert home['track_ids'] == [1, 2]


def test_split_can_assign_both_parts_in_one_revision(admin_client, analytics_match):
    match = analytics_match
    run = import_run(admin_client, match)
    values = assignments(run)
    home, away = values[0]['player_id'], values[-1]['player_id']
    path = f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/track-split'
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': values,
        'track_id': 1,
        'at_s': 20,
        'part_player_ids': [home, away],
    }
    assert admin_client.post(path, json=body).json()['error']['code'] == 'foreign_side'
    assert admin_client.get(path.removesuffix('/track-split')).json()['revision'] == run['revision']
    body['part_player_ids'] = [home, home]
    response = admin_client.post(path, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    parts = [t['track_id'] for t in result['tracks'] if t['split_from'] == 1]
    assert [a['track_id'] for a in result['assignments'] if a['player_id'] == home] == [2, *parts]
    assert admin_client.post(path, json=body).json() == result


def test_restores_movement_for_confirmed_split_tracks_using_source_positions(admin_client, analytics_match):
    import polars as pl
    from sqlalchemy.orm import Session

    from aifootball.service.analysis.models import AnalysisRun, PlayerMatchMetric
    from aifootball.service.analysis.review_frames import review_folder

    run = import_run(admin_client, analytics_match)
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    values = assignments(run)
    home = values[0]['player_id']
    split = admin_client.post(
        path + '/track-split',
        json={
            'request_id': str(uuid4()),
            'expected_revision': run['revision'],
            'side_map': run['side_map'],
            'assignments': values,
            'track_id': 1,
            'at_s': 20,
            'part_player_ids': [home, home],
        },
    ).json()
    confirmed = command(admin_client, analytics_match, split, 'confirm')
    assert confirmed.is_success, confirmed.text
    assert next(p for p in confirmed.json()['players'] if p['side'] == 'home')['metrics']['distance_m'] is None

    with Session(admin_client.app.state.engine) as db:
        key = db.get(AnalysisRun, run['id']).storage_key
    folder = review_folder(admin_client.app.state.settings.attachment_root, key)
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            'frame_id': [18, 19, 20, 21],
            'track_id': [1, 1, 1, 1],
            'ts': [18.0, 19.0, 20.0, 21.0],
            'x_m': [0.0, 1.0, 35.0, 37.0],
            'y_m': [2.0] * 4,
            'team': ['A'] * 4,
            'role': ['player'] * 4,
            'speed': [2.0] * 4,
        }
    ).write_parquet(folder / 'state.parquet')
    restored = admin_client.get(path)
    assert restored.is_success, restored.text
    metrics = next(p for p in restored.json()['players'] if p['side'] == 'home')['metrics']
    assert metrics['distance_m'] == 93.0  # 90 m from the untouched track, 3 m within the two split parts.
    assert metrics['missing_track_ids'] == []
    with Session(admin_client.app.state.engine) as db:
        assert db.get(PlayerMatchMetric, (run['id'], home)).metrics['distance_m'] is None

    review = command(admin_client, analytics_match, confirmed.json(), 'reviews').json()
    stored = command(admin_client, analytics_match, review, 'confirm')
    assert stored.is_success, stored.text
    assert next(p for p in stored.json()['players'] if p['side'] == 'home')['metrics']['distance_m'] == 93.0


def test_split_track_in_several_places_assigns_each_part(admin_client, analytics_match):
    # Трек 1 (0–60 с) резать в трёх местах: четыре части по порядку времени, игрок на каждую — одной командой.
    run = import_run(admin_client, analytics_match)
    values = assignments(run)
    home = values[0]['player_id']
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-split'
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': values,
        'track_id': 1,
        'cuts': [15, 30, 45],
        'part_player_ids': [home, None, None, home],
    }
    response = admin_client.post(path, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    parts = sorted((t for t in result['tracks'] if t.get('split_from') == 1), key=lambda t: t['intervals'][0][0])
    assert [t['intervals'] for t in parts] == [[[0, 15]], [[15, 30]], [[30, 45]], [[45, 60]]]
    assert all(t['track_id'] != 1 for t in result['tracks'])
    by_track = {a['track_id']: a['player_id'] for a in result['assignments']}
    assert [by_track.get(t['track_id']) for t in parts] == [home, None, None, home]
    assert result['revision'] == run['revision'] + 1
    assert admin_client.post(path, json=body).json() == result


def test_several_cuts_are_all_or_nothing(admin_client, analytics_match):
    run = import_run(admin_client, analytics_match)
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-split'
    base = {
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': assignments(run),
        'track_id': 1,
    }
    for broken in (
        {'cuts': [30, 15]},  # не по возрастанию
        {'cuts': [15, 30], 'part_player_ids': [None, None]},  # игроков меньше, чем частей
        {'at_s': 20, 'cuts': [30]},  # два способа сразу
    ):
        response = admin_client.post(path, json={**base, **broken, 'request_id': str(uuid4())})
        assert response.status_code == 422, response.text
    # Второй разрез вне трека: первый тоже не применяется.
    response = admin_client.post(path, json={**base, 'cuts': [15, 70], 'request_id': str(uuid4())})
    assert response.json()['error']['code'] == 'track_split'
    current = admin_client.get(path.removesuffix('/track-split')).json()
    assert current['revision'] == run['revision']
    assert not any(t.get('split_from') for t in current['tracks'])


def test_split_assigns_second_part_to_the_other_team_when_explicitly_chosen(admin_client, analytics_match):
    run = import_run(admin_client, analytics_match)
    values = assignments(run)
    home, away = values[0]['player_id'], values[-1]['player_id']
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-split'
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': values[:2],
        'track_id': 1,
        'at_s': 20,
        'part_player_ids': [home, away],
        'use_player_teams': True,
    }
    response = admin_client.post(path, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    parts = [t for t in result['tracks'] if t['split_from'] == 1]
    assert [t['team'] for t in parts] == ['A', 'B']
    assert {a['track_id']: a['player_id'] for a in result['assignments']}[parts[1]['track_id']] == away
    assert admin_client.post(path, json=body).json() == result


def test_split_mixed_track_preserves_other_decisions_and_moves_events(admin_client, analytics_match):
    from sqlalchemy.orm import Session

    from aifootball.service.analysis.models import AnalysisRun

    match = analytics_match
    job = new_job(admin_client, match)
    run = upload(
        admin_client,
        match,
        result_zip(
            job,
            mutate=lambda m, _r, _t, _c: m.update(contract_version='3'),
            extras={'events.json': events_doc()},
        ),
    ).json()
    path = f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/track-split'
    values = assignments(run)
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': values,
        'track_id': 1,
        'at_s': 20,
    }
    assert run['track_event_counts'] == {'1': 2}
    assert admin_client.post(path, json={**body, 'at_s': 60}).status_code == 422
    result = admin_client.post(path, json=body)
    assert result.status_code == 200, result.text
    split = result.json()
    assert split['assignments'] == [{**a, 'excluded_reason': None} for a in values[1:]]
    parts = [t for t in split['tracks'] if t['split_from'] == 1]
    assert [t['track_id'] for t in parts] == [4, 5]
    assert all(t['track_id'] != 1 for t in split['tracks'])
    assert [t['intervals'] for t in parts] == [[[0, 20]], [[20, 60]]]
    assert all(not t['has_metrics'] and t['appearance'] is None and t['thumb'] is None for t in parts)
    assert split['track_event_counts'] == {str(t['track_id']): 1 for t in parts}
    assert admin_client.post(path, json=body).json() == split
    assert admin_client.post(path, json={**body, 'request_id': str(uuid4())}).status_code == 409
    with Session(admin_client.app.state.engine) as db:
        stored = db.get(AnalysisRun, run['id'])
        assert [e['track_id'] for e in stored.events['events']] == [t['track_id'] for t in parts]
        assert stored.events['events'][0]['recipient_track_id'] == 2
    fixed = save_assignments(
        admin_client,
        match,
        split,
        [*values[1:], {'track_id': parts[0]['track_id'], 'player_id': values[0]['player_id']}],
    )
    assert fixed.status_code == 200, fixed.text
    confirmed = command(admin_client, match, fixed.json(), 'confirm')
    assert confirmed.status_code == 200, confirmed.text
    home = next(p for p in confirmed.json()['players'] if p['side'] == 'home')
    assert home['metrics']['observed_s'] == 140
    assert home['metrics']['distance_m'] is None
    assert home['metrics']['missing_track_ids'] == [parts[0]['track_id']]
    assert (
        admin_client.post(
            path, json={**body, 'request_id': str(uuid4()), 'expected_revision': confirmed.json()['revision']}
        ).status_code
        == 409
    )

    def new_package(m, _r, _t, checks):
        m.update(contract_version='3')
        checks['warnings'].append('Новый пакет с теми же треками')

    imported = upload(
        admin_client,
        match,
        result_zip(job, mutate=new_package, extras={'events.json': events_doc()}),
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()['assignments'] == fixed.json()['assignments']
    assert imported.json()['track_event_counts'] == split['track_event_counts']
    assert imported.json()['published_run_id'] is None


def test_split_maps_an_exact_millisecond_and_removes_episode_links_in_gaps():
    from types import SimpleNamespace

    from aifootball.service.analysis.splits import split_track

    def review(intervals, episode):
        return SimpleNamespace(
            tracks={'tracks': [{'track_id': 1, 'intervals': intervals, 'team': 'A', 'role': 'player'}]},
            report={'periods': [], 'thumbs': {'1': {'ts': 2}}},
            events={'events': [{'track_id': 1, 'start_s': 2.007}]},
            understanding={
                'observations': [{'track_id': 1, 'video_ms': 2007}],
                'identity_suggestions': [],
                'summary': [],
                'events': [{'id': 'event', 'track_ids': [1], 'start_ms': episode[0], 'end_ms': episode[1]}],
            },
            understanding_reviews={},
            checks={},
        )

    exact = review([[1, 4]], (2007, 2200))
    split_track(exact, 1, 2.007)
    assert exact.events['events'][0]['track_id'] == exact.understanding['observations'][0]['track_id'] == 3
    assert exact.understanding['events'][0]['track_ids'] == [3]
    assert exact.report['thumbs'] == {}
    gap = review([[0, 5], [10, 20]], (9000, 9400))
    split_track(gap, 1, 9.5)
    assert gap.understanding['events'][0]['track_ids'] == []


def test_break_wrong_track_group_link_preserves_other_links_and_metrics(admin_client, analytics_match):
    def package(m, report, index, checks):
        # Three nonconcurrent tracks of the same team, with two real boundaries.
        index['tracks'].append({**index['tracks'][0], 'track_id': 4, 'intervals': [[70, 100]], 'has_metrics': False})
        index['groups'] = [
            {
                'track_ids': [1, 4, 2],
                'links': [
                    {'from': 1, 'to': 4, 'cost': 2},
                    {'from': 4, 'to': 2, 'cost': 4},
                ],
            }
        ]

    match = analytics_match
    job = new_job(admin_client, match)
    run = upload(admin_client, match, result_zip(job, mutate=package)).json()
    path = f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/track-group'
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': assignments(run),
        'break_after_track_ids': [1],
    }
    bad = admin_client.post(path, json={**body, 'break_after_track_ids': [1, 2]})
    assert bad.status_code == 422
    res = admin_client.post(path, json=body)
    assert res.status_code == 200, res.text
    edited = res.json()
    assert edited['groups'] == [[4, 2]]
    assert edited['assignments'] == [{**a, 'excluded_reason': None} for a in assignments(run)]
    assert edited['report'] == run['report']
    assert edited['tracks'] == run['tracks']
    assert admin_client.post(path, json=body).json() == edited

    def updated_package(m, report, index, checks):
        package(m, report, index, checks)
        checks['warnings'].append('Новая выгрузка с той же группой')

    carried = upload(admin_client, match, result_zip(job, mutate=updated_package)).json()
    assert carried['groups'] == edited['groups']
    assert carried['assignments'] == edited['assignments']


def test_confirm_and_join_tracks_keeps_ids_and_unrelated_assignments(admin_client, analytics_match):
    def package(m, report, index, checks):
        index['tracks'].append({**index['tracks'][0], 'track_id': 4, 'intervals': [[70, 100]], 'has_metrics': False})
        index['groups'] = [{'track_ids': [1, 4], 'links': [{'from': 1, 'to': 4, 'cost': 1.08}]}]

    job = new_job(admin_client, analytics_match)
    run = upload(admin_client, analytics_match, result_zip(job, mutate=package)).json()
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/'
    path = base + run['id'] + '/track-join'
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': [a for a in assignments(run) if a['track_id'] != 2],
        'before_track_id': 1,
        'after_track_id': 4,
    }
    assert admin_client.post(path, json={**body, 'after_track_id': 3}).status_code == 422
    response = admin_client.post(path, json=body)
    assert response.is_success, response.text
    first = response.json()
    assert first['groups'] == [[1, 4]]
    assert first['group_joins'] == [[1, 4]]
    assert admin_client.post(path, json=body).json() == first
    response = admin_client.post(
        path,
        json={
            **body,
            'request_id': str(uuid4()),
            'expected_revision': first['revision'],
            'assignments': first['assignments'],
            'before_track_id': 4,
            'after_track_id': 2,
        },
    )
    assert response.is_success, response.text
    joined = response.json()
    assert joined['groups'] == [[1, 4, 2]]
    assert joined['group_joins'] == [[1, 4], [4, 2]]
    assert joined['tracks'] == run['tracks']
    assert joined['report'] == run['report']
    assert joined['assignments'] == [
        {**a, 'excluded_reason': None} for a in [*assignments(run), {**assignments(run)[0], 'track_id': 4}]
    ]

    def refreshed(m, report, index, checks):
        package(m, report, index, checks)
        checks['warnings'].append('Обновлённые метрики на той же записи')

    carried = upload(admin_client, analytics_match, result_zip(job, mutate=refreshed)).json()
    assert carried['groups'] == joined['groups']
    assert carried['group_joins'] == joined['group_joins']
    assert carried['assignments'] == joined['assignments']
    undone = admin_client.post(
        base + carried['id'] + '/track-group',
        json={
            'request_id': str(uuid4()),
            'expected_revision': carried['revision'],
            'side_map': carried['side_map'],
            'assignments': carried['assignments'],
            'break_after_track_ids': [4],
        },
    ).json()
    assert undone['groups'] == [[1, 4]]
    assert undone['group_joins'] == [[1, 4]]
    assert undone['assignments'] == carried['assignments']


def test_foreign_identity_side_and_stale_revision(admin_client, analytics_match):
    run = import_run(admin_client, analytics_match)
    values = assignments(run)
    values[0]['player_id'] = str(uuid4())
    assert save_assignments(admin_client, analytics_match, run, values).status_code == 422
    values = assignments(run)
    values[0]['player_id'] = values[2]['player_id']
    assert save_assignments(admin_client, analytics_match, run, values).status_code == 422
    saved = save_assignments(admin_client, analytics_match, run)
    assert saved.status_code == 200
    assert save_assignments(admin_client, analytics_match, run).status_code == 409


def test_critical_quality_and_ordinary_admin_cannot_confirm(admin_client, analytics_match):
    def bad(m, r, t, c):
        c.update(passed=False, critical_errors=['Камера не прошла проверку'])

    run = import_run(admin_client, analytics_match, bad)
    saved = save_assignments(admin_client, analytics_match, run).json()
    assert command(admin_client, analytics_match, saved, 'confirm').status_code == 422
    grant(admin_client, False)
    assert command(admin_client, analytics_match, saved, 'confirm').status_code == 403


def test_average_from_sums_and_unknown_not_zero():
    from aifootball.service.analysis.aggregation import aggregate_player

    first = {'distance_m': 120, 'observed_s': 60, 'hsr_m': 10, 'sprints': 1, 'vmax_ms': 5}
    second = {'distance_m': 90, 'observed_s': 180, 'hsr_m': 10, 'sprints': 1, 'vmax_ms': 4}
    assert aggregate_player([first, second])['m_per_min'] == 52.5
    assert aggregate_player([])['distance_m'] is None


def test_player_history_has_catalog_detail(admin_client, analytics_match):
    person = analytics_match['lineup'][0]['player_id']
    response = admin_client.get(f'/api/v1/players/{person}')
    assert response.status_code == 200
    assert response.json()['id'] == person


def test_track_groups_are_shown_and_a_short_handoff_confirms(admin_client, analytics_match):
    # Трекер передал игрока между треками с дублем 0,8 с: это один человек, подтверждение проходит.
    def handoff(m, r, t, c):
        t['tracks'][1]['intervals'] = [[59.2, 240]]
        t['groups'] = [{'track_ids': [1, 2], 'links': [{'from': 1, 'to': 2, 'cost': 0.5}]}]

    run = import_run(admin_client, analytics_match, handoff)
    view = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}').json()
    assert view['groups'] == [[1, 2]]
    saved = save_assignments(admin_client, analytics_match, view)
    assert saved.status_code == 200, saved.text
    confirmed = command(admin_client, analytics_match, saved.json(), 'confirm')
    assert confirmed.status_code == 200, confirmed.text


def test_player_metrics_sum_short_fragments_too(admin_client, analytics_match):
    from test_analysis_exchange import _with_fragment

    run = import_run(admin_client, analytics_match, mutate=_with_fragment())
    home = next(p['player_id'] for p in run['context']['rosters'] if p['side'] == 'home')
    values = [*assignments(run), {'track_id': 4, 'player_id': home}]
    saved = save_assignments(admin_client, analytics_match, run, values)
    assert saved.status_code == 200, saved.text
    confirmed = command(admin_client, analytics_match, saved.json(), 'confirm')
    assert confirmed.status_code == 200, confirmed.text
    metrics = next(p for p in confirmed.json()['players'] if p['side'] == 'home')['metrics']
    # Треки 1 и 2 из таблицы игроков (210 м за 180 с) и короткий фрагмент 4 (20 м за 9 с, скорость не измерена).
    assert (metrics['distance_m'], metrics['observed_s'], metrics['vmax_ms']) == (230, 189, 2)
    assert metrics['missing_track_ids'] == []


def test_absent_players_are_kept_and_get_no_fragments(admin_client, analytics_match):
    run = import_run(admin_client, analytics_match)
    home = [p['player_id'] for p in run['context']['rosters'] if p['side'] == 'home']
    saved = save_assignments(admin_client, analytics_match, run, absent=[home[1]])
    assert saved.status_code == 200, saved.text
    run = saved.json()
    assert run['absent_players'] == [home[1]]
    # Без поля участие не меняется.
    kept = save_assignments(admin_client, analytics_match, run)
    assert kept.status_code == 200, kept.text
    run = kept.json()
    assert run['absent_players'] == [home[1]]
    refused = save_assignments(admin_client, analytics_match, run, [{'track_id': 1, 'player_id': home[1]}])
    assert refused.status_code == 422
    assert refused.json()['error']['code'] == 'absent_player'
    stranger = save_assignments(admin_client, analytics_match, run, absent=[str(uuid4())])
    assert stranger.status_code == 422
    assert stranger.json()['error']['code'] == 'foreign_player'


def test_only_the_newest_version_takes_labelling(admin_client, analytics_match):
    old = import_run(admin_client, analytics_match)
    new = import_run(admin_client, analytics_match)
    stale = save_assignments(admin_client, analytics_match, old)
    assert stale.status_code == 409
    assert stale.json()['error']['code'] == 'stale_analysis_run'
    assert stale.json()['error']['fields'] == {'newest_run_id': new['id']}
    assert save_assignments(admin_client, analytics_match, new).status_code == 200


def test_split_part_without_player_takes_the_team_of_its_kit(admin_client, analytics_match):
    # Трек 1 команды A: до 30 с человек в тёмной форме A, после — в светлой форме B. Часть после разреза без игрока
    # переходит в B, часть с игроком остаётся командой игрока.
    import polars as pl
    from sqlalchemy.orm import Session

    from aifootball.service.analysis.models import AnalysisRun
    from aifootball.service.analysis.review_frames import review_folder

    run = import_run(admin_client, analytics_match)
    with Session(admin_client.app.state.engine) as db:
        key = db.get(AnalysisRun, run['id']).storage_key
    folder = review_folder(admin_client.app.state.settings.attachment_root, key)
    folder.mkdir(parents=True)
    dark, light = (10.0, 128.0, 128.0), (120.0, 132.0, 122.0)
    rows = [(2, 'A', i / 2, dark) for i in range(100)] + [(3, 'B', i / 2, light) for i in range(100)]
    rows += [(1, 'A', i / 2, dark if i < 60 else light) for i in range(120)]
    pl.DataFrame(
        {
            'track_id': [r[0] for r in rows],
            'team': [r[1] for r in rows],
            'role': ['player'] * len(rows),
            'ts': [r[2] for r in rows],
            **{name: [r[3][k] for r in rows] for k, name in enumerate(('torso_l', 'torso_a', 'torso_b'))},
        }
    ).write_parquet(folder / 'tracks.parquet')
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-split'
    home = next(p['player_id'] for p in run['context']['rosters'] if p['side'] == 'home')
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': [a for a in assignments(run) if a['track_id'] != 1],
        'track_id': 1,
        'cuts': [30, 45],
        'part_player_ids': [None, home, None],
    }
    response = admin_client.post(path, json=body)
    assert response.status_code == 200, response.text
    parts = sorted((t for t in response.json()['tracks'] if t.get('split_from') == 1), key=lambda t: t['intervals'][0])
    # Тёмная часть остаётся в A; светлая с игроком хозяев — командой игрока (A); светлая без игрока уходит в B.
    assert [(t['team'], t['role']) for t in parts] == [('A', 'player'), ('A', 'player'), ('B', 'player')]
    assert admin_client.post(path, json=body).json() == response.json()
    stored = admin_client.get(path.removesuffix('/track-split')).json()
    assert [t['team'] for t in sorted(stored['tracks'], key=lambda t: t['track_id']) if t.get('split_from') == 1] == [
        'A',
        'A',
        'B',
    ]


def test_split_parts_lose_the_fragment_group(admin_client, analytics_match):
    run = import_run(
        admin_client, analytics_match, mutate=lambda m, r, t, c: t['tracks'][0].update(cluster=0, cluster_fit=0.9)
    )
    assert run['tracks'][0]['cluster'] == 0
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': [],
        'track_id': 1,
        'at_s': 20,
    }
    result = admin_client.post(
        f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-split', json=body
    )
    assert result.status_code == 200, result.text
    parts = [t for t in result.json()['tracks'] if t['split_from'] == 1]
    assert len(parts) == 2 and all(t['cluster'] is None and t['cluster_fit'] is None for t in parts)
