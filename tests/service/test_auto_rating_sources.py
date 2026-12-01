"""Этап E: подтверждённый видеоанализ сам даёт версии участия и действий для оценок."""

from uuid import uuid4

from aifootball.service.ratings.auto import presence

from .test_analysis_assignments import command
from .test_analysis_import import upload
from .test_analysis_jobs import analytics_match, new_job  # noqa: F401
from .test_ratings_snapshots import base, calculate, publish_sources, revision


def _track(*spans):
    return {'intervals': [list(s) for s in spans]}


def test_presence_bridges_tracker_breaks_but_not_substitutions_or_a_sixth_player():
    tracks = {1: _track((0, 40)), 2: _track((45, 90)), 3: _track((150, 200))}
    # 5 с разрыва — обрыв трекера; 60 с — игрок уходил.
    assert presence(tracks, {1: 'p', 2: 'p', 3: 'p'}, {'p': 'home'}, 300000, 5) == {'p': [[0, 90000], [150000, 200000]]}
    # Пока игрок «пропал», на площадке уже пятеро других — разрыв не время на площадке.
    others = {10 + i: _track((0, 300)) for i in range(4)}
    tracks = {1: _track((0, 40)), 2: _track((45, 90)), 9: _track((40.5, 44.5)), **others}
    sides = {'p': 'home', 'q': 'home', **{f'o{i}': 'home' for i in range(4)}}
    people = presence(tracks, {1: 'p', 2: 'p', 9: 'q', **{10 + i: f'o{i}' for i in range(4)}}, sides, 300000, 5)
    assert people['p'] == [[0, 40000], [45000, 90000]] and people['q'] == [[40500, 44500]]


def test_presence_drops_the_handoff_duplicate_instead_of_six_on_pitch():
    others = {10 + i: _track((0, 100)) for i in range(4)}
    # Замена: уходящий виден до 50.8 с, вышедший — с 50.0 с.
    tracks = {1: _track((0, 50.8)), 2: _track((50, 100)), **others}
    sides = {'out': 'home', 'in': 'home', **{f'o{i}': 'home' for i in range(4)}}
    people = presence(tracks, {1: 'out', 2: 'in', **{10 + i: f'o{i}' for i in range(4)}}, sides, 100000, 5)
    on_pitch = lambda t: sum(any(a <= t < b for a, b in spans) for spans in people.values())
    assert max(on_pitch(t) for t in range(0, 100000, 100)) == 5
    assert people['out'][0][0] == 0 and people['in'][-1][1] == 100000


def _protocol(client, match, send, publish=False):
    for kind, payload in [
        ('set_completeness', {'goals': 'complete', 'assists': 'complete', 'fouls': 'complete', 'cards': 'complete'}),
        ('set_status', {'status': 'ended'}),
        ('confirm', {'acknowledge_incomplete': True}),
    ]:
        response = send(match, kind, payload)
        assert response.status_code == 200, response.text
        match = response.json()
    protocol = client.get(f'/api/v1/matches/{match["id"]}/versions').json()['items'][0]
    if publish:
        response = send(match, 'publish', {'version_id': protocol['id']})
        assert response.status_code == 200, response.text
        match = response.json()
    return match, protocol


def _video(client, match, *, publish=False):
    """Пакет версии 3: трек 1 (A, 0–60 с) и 2 (A, 120–240 с) — разные игроки хозяев, трек 3 — гость.
    Две передачи трека 1: точная треку 2 и неточная."""
    from test_analysis_exchange import events_doc, result_zip

    job = new_job(client, match)
    run = upload(
        client,
        match,
        result_zip(job, mutate=lambda m, r, t, c: m.update(contract_version='3'), extras={'events.json': events_doc()}),
    )
    assert run.status_code == 200, run.text
    run = run.json()
    roster = run['context']['rosters']
    home = [p['player_id'] for p in roster if p['side'] == 'home']
    away = [p['player_id'] for p in roster if p['side'] == 'away']
    players = {1: home[0], 2: home[1], 3: away[0]}
    saved = client.put(
        f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/assignments',
        json={
            'request_id': str(uuid4()),
            'expected_revision': run['revision'],
            'side_map': {'A': 'home', 'B': 'away'},
            'assignments': [{'track_id': tid, 'player_id': pid} for tid, pid in players.items()],
        },
    )
    assert saved.status_code == 200, saved.text
    run = command(client, match, saved.json(), 'confirm')
    assert run.status_code == 200, run.text
    run = run.json()
    if publish:
        run = command(client, match, run, 'publish')
        assert run.status_code == 200, run.text
        run = run.json()
    return run, players


def test_confirming_video_creates_participation_and_passes_for_ratings(admin_client, analytics_match, send_command):
    match, protocol = _protocol(admin_client, analytics_match, send_command)
    run, players = _video(admin_client, match)
    auto = run['auto_sources']
    assert (auto['participation_revision'], auto['action_revision'], auto['players'], auto['passes'], auto['note']) == (
        1,
        1,
        3,
        2,
        None,
    )
    part = admin_client.get(f'/api/v1/matches/{match["id"]}/participation').json()['current']
    assert part['auto'] is True and part['provenance']['source_kind'] == 'cv_auto'
    doc = part['document']
    assert (doc['clock_basis'], doc['time_basis'], doc['analysis_scope'], doc['duration_ms']) == (
        'video',
        'running_clock',
        'full_match',
        240000,
    )
    assert doc['source_analysis_run_id'] == run['id'] and doc['source_protocol_version_id'] == protocol['id']
    presence = {p['player_id']: p['presence'] for p in doc['players']}
    assert presence[players[1]] == [[0, 60000]] and presence[players[2]] == [[120000, 240000]]
    # Игрок без назначенного фрагмента — участие неизвестно, а не «не играл».
    unknown = [p for p in doc['players'] if p['player_id'] not in players.values()]
    assert unknown and all(
        p['presence'] is None and p['completeness'] == 'unknown' and p['appeared'] is None for p in unknown
    )
    actions = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()['current']
    assert actions['auto'] is True and actions['document']['source_participation_version_id'] == part['id']
    passes = [a for a in actions['document']['actions'] if a['kind'] == 'pass']
    assert [(a['player_id'], a['recipient_id'], a['success'], a['start_ms']) for a in passes] == [
        (players[1], players[2], True, 10000),
        (players[1], None, False, 30000),
    ]
    assert actions['document']['completeness'] == {
        'passes': [{'status': 'partial', 'intervals': [[0, 240000]], 'player_ids': None}]
    }
    record = next(a for a in actions['canonical_actions'] if a['kind'] == 'pass')
    assert record['source_kind'] == 'cv_auto' and record['source_refs'][0]['kind'] == 'cv_auto'
    # Командная сводка по-прежнему из событий прогона, без удвоения передач.
    stats = admin_client.get(f'/api/v1/matches/{match["id"]}/action-stats').json()
    assert (
        stats['source']['kind'] == 'cv_auto'
        and next(r for r in stats['rows'] if r['key'] == 'passes_total')['home']['value'] == 2
    )


def test_ratings_use_video_minutes_with_presence_time_basis(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command)
    _, players = _video(admin_client, match)
    effective = calculate(admin_client, match)
    assert effective.status_code == 200, effective.text
    history = lambda snapshot: admin_client.get(
        f'/api/v1/players/{players[1]}/ratings',
        params={'tournament_id': match['tournament_id'], 'snapshot_id': snapshot},
    )
    rows = history(effective.json()['snapshot_id'])
    assert rows.status_code == 200, rows.text
    assert all(m['eligible_play_minutes'] is None for m in rows.json()['matches'])
    running = calculate(admin_client, match, time_basis='running_clock')
    assert running.status_code == 200, running.text
    played = history(running.json()['snapshot_id']).json()['matches'][0]
    assert played['eligible_play_minutes'] == 1.0 and played['source'] == 'cv_auto'
    assert played['explanation']['source_note'].startswith('По автоматическим данным видео')
    # Неполная категория передач не превращается в ноль и не считается точностью.
    assert played['facts']['pass_completion_pct']['reason'] == 'incomplete_category'
    assert played['facts']['pass_completion_unresolved_count']['value'] == 0


def test_manual_versions_win_over_automatic_ones(admin_client, analytics_match, send_command):
    match, protocol = _protocol(admin_client, analytics_match, send_command)
    _video(admin_client, match)
    doc = {
        'clock_basis': 'game',
        'time_basis': 'reviewed_effective',
        'analysis_scope': 'full_match',
        'duration_ms': 2400000,
        'source_protocol_version_id': protocol['id'],
        'initial_five': {'home': [], 'away': []},
        'play_intervals': [[0, 2400000]],
        'players': [],
    }
    current = admin_client.get(f'/api/v1/matches/{match["id"]}/participation').json()
    manual = admin_client.put(
        f'/api/v1/matches/{match["id"]}/participation',
        json={
            'request_id': str(uuid4()),
            'expected_revision': current['revision'],
            'expected_match_revision': current['match_revision'],
            'status': 'confirmed',
            'document': doc,
        },
    )
    assert manual.status_code == 200, manual.text
    assert manual.json()['auto'] is False
    sources = admin_client.get(base(match) + '/analytics').json()['sources']
    source = next(s for s in sources if s['match_id'] == match['id'])
    assert source['participation_id'] == manual.json()['id'] and source['auto'] is False
    assert source['time_basis'] == 'reviewed_effective'
    overview = admin_client.get(f'/api/v1/matches/{match["id"]}/participation').json()
    assert [v['auto'] for v in overview['versions']] == [False, True]


def test_published_video_becomes_the_public_rating_source_unless_chosen_manually(
    admin_client, analytics_match, send_command
):
    match, protocol = _protocol(admin_client, analytics_match, send_command, publish=True)
    assert calculate(admin_client, match).status_code == 200  # рейтинг уже считали — его страницы должны устареть
    before = revision(admin_client, match)
    run, _ = _video(admin_client, match, publish=True)
    assert run['auto_sources']['note'] is None
    saved = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-publication').json()
    assert saved['participation_version_id'] == str(run['auto_sources']['participation_version_id'])
    assert saved['action_version_id'] == str(run['auto_sources']['action_version_id'])
    assert revision(admin_client, match) == before + 1
    # Ручной выбор администратора повторная публикация видео не трогает.
    match = admin_client.get(f'/api/v1/matches/{match["id"]}').json()
    doc = {
        'clock_basis': 'game',
        'time_basis': 'reviewed_effective',
        'analysis_scope': 'full_match',
        'duration_ms': 2400000,
        'source_protocol_version_id': protocol['id'],
        'initial_five': {'home': [], 'away': []},
        'play_intervals': [[0, 2400000]],
        'players': [],
    }
    current = admin_client.get(f'/api/v1/matches/{match["id"]}/participation').json()
    part = admin_client.put(
        f'/api/v1/matches/{match["id"]}/participation',
        json={
            'request_id': str(uuid4()),
            'expected_revision': current['revision'],
            'expected_match_revision': match['revision'],
            'status': 'confirmed',
            'document': doc,
        },
    ).json()
    adoc = {
        'clock_basis': 'game',
        'analysis_scope': 'full_match',
        'duration_ms': 2400000,
        'source_participation_version_id': part['id'],
        'actions': [],
    }
    current = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    actions = admin_client.put(
        f'/api/v1/matches/{match["id"]}/performance-actions',
        json={
            'request_id': str(uuid4()),
            'expected_revision': current['revision'],
            'expected_match_revision': match['revision'],
            'status': 'confirmed',
            'document': adoc,
        },
    ).json()
    assert publish_sources(admin_client, match, part, actions).status_code == 200
    review = command(admin_client, match, run, 'reviews')
    assert review.status_code == 200, review.text
    again = command(admin_client, match, review.json(), 'confirm')
    assert again.status_code == 200, again.text
    again = command(admin_client, match, again.json(), 'publish')
    assert again.status_code == 200, again.text
    saved = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-publication').json()
    assert (saved['participation_version_id'], saved['action_version_id']) == (part['id'], actions['id'])


def test_unpublished_protocol_is_reported_and_not_published(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command)
    run, _ = _video(admin_client, match, publish=True)
    assert run['auto_sources']['note'] == 'Протокол матча не опубликован'
    saved = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-publication').json()
    assert saved['participation_version_id'] is None and saved['action_version_id'] is None


def test_cabinet_ratings_follow_the_active_video_version(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command)
    first, _ = _video(admin_client, match)
    review = command(admin_client, match, first, 'reviews')
    assert review.status_code == 200, review.text
    second = command(admin_client, match, review.json(), 'confirm')
    assert second.status_code == 200, second.text
    source = lambda: next(
        s for s in admin_client.get(base(match) + '/analytics').json()['sources'] if s['match_id'] == match['id']
    )
    assert source()['participation_id'] == str(second.json()['auto_sources']['participation_version_id'])
    # Редактор старой версии получает собственные действия, но сохраняет с общей актуальной ревизией.
    path = f'/api/v1/matches/{match["id"]}/performance-actions'
    latest = admin_client.get(path).json()
    scoped = admin_client.get(path, params={'run_id': first['id']}).json()
    assert scoped['current']['document']['source_analysis_run_id'] == first['id']
    assert latest['current']['document']['source_analysis_run_id'] == second.json()['id']
    assert latest['revision'] == scoped['revision']
    # Администратор вернул активной первую версию — оценки берут её автоматические данные, а не последние по номеру.
    first = admin_client.get(f'/api/v1/matches/{match["id"]}/analysis/runs/{first["id"]}').json()
    assert command(admin_client, match, first, 'activate').status_code == 200
    assert source()['participation_id'] == str(first['auto_sources']['participation_version_id'])
    assert source()['action_id'] == str(first['auto_sources']['action_version_id'])


def test_pass_review_marks_video_passes_checked_and_stats_follow(admin_client, analytics_match, send_command):
    """Проверка передач: автоматическая версия → версия, где часть передач проверена, одна отклонена, одна
    исправлена. Сводка берёт проверенную версию: отклонённой нет, исправленная — неточная, непроверенная — без
    отметки проверки."""
    match, _ = _protocol(admin_client, analytics_match, send_command)
    run, players = _video(admin_client, match)
    overview = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    current = overview['current']
    passes = [a for a in current['document']['actions'] if a['kind'] == 'pass']
    assert {a['review'] for a in passes} == {'auto'}
    # Не хватает третьей передачи, чтобы показать все три исхода: добавим её копией первой (позже по времени).
    extra = {**passes[0], 'id': str(uuid4()), 'start_ms': 50000, 'end_ms': 50500}
    accepted, failed = passes
    doc = {
        **current['document'],
        'actions': [
            {**accepted, 'review': 'checked'},
            {**failed, 'review': 'checked', 'success': True, 'outcome': 'success', 'recipient_id': players[2]},
            {**extra, 'review': 'auto'},
        ],
    }
    body = {
        'request_id': str(uuid4()),
        'expected_revision': overview['revision'],
        'expected_match_revision': overview['match_revision'],
        'status': 'confirmed',
        'document': doc,
    }
    saved = admin_client.put(f'/api/v1/matches/{match["id"]}/performance-actions', json=body)
    assert saved.status_code == 200, saved.text
    assert saved.json()['auto'] is False
    stats = admin_client.get(f'/api/v1/matches/{match["id"]}/action-stats').json()
    assert stats['source']['kind'] == 'manual'
    by_time = {p['start_ms']: p for p in stats['passes']}
    assert by_time[30000]['success'] is True and by_time[30000]['verified'] is True
    assert by_time[50000]['verified'] is False
    assert stats['pass_players'][0]['verified'] == 2 and stats['pass_players'][0]['total'] == 3
    # Отклонённая передача не идёт в сводку.
    rejected = {**doc, 'actions': [{**doc['actions'][2], 'decision': 'rejected', 'review': 'checked'}]}
    again = admin_client.put(
        f'/api/v1/matches/{match["id"]}/performance-actions',
        json={**body, 'request_id': str(uuid4()), 'expected_revision': overview['revision'] + 1, 'document': rejected},
    )
    assert again.status_code == 200, again.text
    stats = admin_client.get(f'/api/v1/matches/{match["id"]}/action-stats').json()
    assert stats['passes'] == [] and stats['pass_players'] == []


def test_action_request_without_review_keeps_its_retry_hash(admin_client, analytics_match, send_command):
    """Запрос, отправленный до поля проверки, при повторе не конфликтует: поле без значения в хэш не входит."""
    match, protocol = _protocol(admin_client, analytics_match, send_command)
    overview = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    home = next(p['player_id'] for p in overview['lineup'] if p['side'] == 'home')
    body = {
        'request_id': str(uuid4()),
        'expected_revision': overview['revision'],
        'expected_match_revision': overview['match_revision'],
        'status': 'review',
        'document': {
            'clock_basis': 'game',
            'duration_ms': 2400000,
            'source_protocol_version_id': protocol['id'],
            'actions': [{'id': str(uuid4()), 'kind': 'pass', 'player_id': home, 'side': 'home', 'start_ms': 1000}],
        },
    }
    first = admin_client.put(f'/api/v1/matches/{match["id"]}/performance-actions', json=body)
    assert first.status_code == 200, first.text
    retry = admin_client.put(f'/api/v1/matches/{match["id"]}/performance-actions', json=body)
    assert retry.status_code == 200 and retry.json() == first.json()
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from aifootball.service.analysis.jobs import command_hash
    from aifootball.service.analysis.models import AnalysisCommand
    from aifootball.service.ratings.schemas import ActionsSave

    # Прежний код хэшировал документ без поля проверки — сохранённый хэш тот же.
    legacy = ActionsSave(**body).model_dump(mode='json', exclude={'request_id'})
    for action in legacy['document']['actions']:
        assert action.pop('review') is None
    with Session(admin_client.app.state.engine) as db:
        stored = db.scalar(select(AnalysisCommand).where(AnalysisCommand.request_id == body['request_id']))
        assert stored.request_hash == command_hash(match['id'], 'performance-actions', legacy)


def test_guest_sees_confirmed_pass_review_before_actions_are_published(admin_client, analytics_match, send_command):
    """Зритель видит передачи из видео после подтверждённой проверки, не дожидаясь публикации действий матча:
    черновик проверки ему не виден, проверенные передачи помечены cv_reviewed."""
    match, _ = _protocol(admin_client, analytics_match, send_command)
    run, players = _video(admin_client, match, publish=True)
    public = f'/api/v1/public/matches/{match["id"]}/action-stats'
    row = lambda stats, key: next(r for r in stats['rows'] if r['key'] == key)
    before = admin_client.get(public).json()
    assert row(before, 'passes_total')['source'] == 'cv_auto' and not any(p['verified'] for p in before['passes'])

    overview = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    accepted, failed = [a for a in overview['current']['document']['actions'] if a['kind'] == 'pass']
    doc = {
        **overview['current']['document'],
        'actions': [
            {**accepted, 'review': 'checked'},
            {**failed, 'review': 'checked', 'success': True, 'outcome': 'success', 'recipient_id': players[2]},
        ],
    }

    def save(status, revision):
        body = {
            'request_id': str(uuid4()),
            'expected_revision': revision,
            'expected_match_revision': overview['match_revision'],
            'status': status,
            'document': doc,
        }
        response = admin_client.put(f'/api/v1/matches/{match["id"]}/performance-actions', json=body)
        assert response.status_code == 200, response.text

    save('review', overview['revision'])  # черновик проверки зрителю не виден
    assert row(admin_client.get(public).json(), 'passes_total')['source'] == 'cv_auto'
    save('confirmed', overview['revision'] + 1)
    after = admin_client.get(public).json()
    accurate = row(after, 'passes_accurate')
    assert accurate['source'] == 'cv_reviewed' and (accurate['home']['numerator'], accurate['home']['denominator']) == (
        2,
        2,
    )
    assert [(p['source'], p['verified'], p['success']) for p in after['passes']] == [('cv_reviewed', True, True)] * 2
    assert after['passes'][1]['recipient_id'] == players[2]
    assert after['pass_players'][0]['verified'] == 2
    # Действия матча при этом не опубликованы: публичных оценок по ним нет.
    assert after['source']['kind'] == 'cv_auto'


def test_opponent_who_took_an_inaccurate_pass_gets_an_interception(admin_client, analytics_match, send_command):
    """Проверка передач: у неточной передачи указан соперник, забравший мяч, — в рейтинге матча это его перехват."""
    match, _ = _protocol(admin_client, analytics_match, send_command, publish=True)
    run, players = _video(admin_client, match, publish=True)
    overview = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    accepted, failed = [a for a in overview['current']['document']['actions'] if a['kind'] == 'pass']
    doc = {
        **overview['current']['document'],
        'actions': [
            {**accepted, 'review': 'checked'},
            {**failed, 'review': 'checked', 'recipient_id': players[2], 'opponent_id': players[3]},
        ],
    }
    saved = admin_client.put(
        f'/api/v1/matches/{match["id"]}/performance-actions',
        json={
            'request_id': str(uuid4()),
            'expected_revision': overview['revision'],
            'expected_match_revision': overview['match_revision'],
            'status': 'confirmed',
            'document': doc,
        },
    )
    assert saved.status_code == 200, saved.text
    stats = admin_client.get(f'/api/v1/public/matches/{match["id"]}/action-stats').json()
    assert [p['opponent_id'] for p in stats['passes']] == [None, players[3]]
    rating = admin_client.get(f'/api/v1/public/matches/{match["id"]}/match-rating').json()
    items = {i['player_id']: i for i in rating['items']}
    assert {p['key']: p['count'] for p in items[players[3]]['parts']}.get('interception') == 1


def test_protocol_published_after_the_video_rebuilds_rating_sources(admin_client, analytics_match, send_command):
    # Как ВШЭ Ю — «Мархур»: видеоанализ подтверждён и опубликован, когда протокола ещё не было.
    run, players = _video(admin_client, analytics_match, publish=True)
    assert run['auto_sources']['note'] == 'Протокол матча не опубликован'
    stale = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/participation').json()['current']
    assert stale['document']['source_protocol_version_id'] is None
    match = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}').json()
    match, protocol = _protocol(admin_client, match, send_command, publish=True)
    part = admin_client.get(f'/api/v1/matches/{match["id"]}/participation').json()['current']
    assert part['auto'] is True and part['document']['source_protocol_version_id'] == protocol['id']
    actions = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()['current']
    assert actions['auto'] is True and actions['document']['source_participation_version_id'] == part['id']
    saved = admin_client.get(f'/api/v1/matches/{match["id"]}/performance-publication').json()
    assert (saved['participation_version_id'], saved['action_version_id']) == (part['id'], actions['id'])
    running = calculate(admin_client, match, time_basis='running_clock')
    assert running.status_code == 200, running.text
    played = admin_client.get(
        f'/api/v1/players/{players[1]}/ratings',
        params={'tournament_id': match['tournament_id'], 'snapshot_id': running.json()['snapshot_id']},
    ).json()['matches'][0]
    assert played['eligible_play_minutes'] == 1.0 and played['source'] == 'cv_auto'


def test_broadcast_recording_with_all_halves_is_a_full_match():
    from types import SimpleNamespace

    from aifootball.service.ratings.auto import video_scope

    def run(spans, partial=True):
        return SimpleNamespace(
            understanding=None,
            checks={'partial': partial},
            report={'periods': [{'key': 'all', 'spans': spans}]},
            manifest={'primary_period_key': 'all'},
        )

    # Обработаны только таймы (разминка и перерыв — нет): «частичная запись», но матч на ней полный.
    assert video_scope(run([[150, 1815], [1815, 3340]]), [1500, 1500]) == 'full_match'
    assert video_scope(run([[45, 1250], [1375, 2590]]), [1200, 1200]) == 'full_match'
    # Первый тайм короче 90% регламента — отрывок (JWH: 1166 с при 1500).
    assert video_scope(run([[326, 1492], [1650, 3222]]), [1500, 1500]) == 'continuous_excerpt'
    assert video_scope(run([[0, 3000]]), [1500, 1500]) == 'continuous_excerpt'
    assert video_scope(run([[0, 3000]]), None) == 'continuous_excerpt'
    assert video_scope(run([[0, 100]], partial=False), [1500, 1500]) == 'full_match'


def test_video_roles_give_one_goalkeeper_per_team_and_universal_to_others():
    from aifootball.service.ratings.auto import video_roles

    tracks = {
        1: {'role': 'goalkeeper', 'intervals': [[0, 100]]},
        2: {'role': 'player', 'intervals': [[100, 110]]},
        3: {'role': 'goalkeeper', 'intervals': [[0, 40]]},  # второй «вратарь» хозяев одновременно с первым
        4: {'role': 'player', 'intervals': [[0, 100]]},
        5: {'role': 'goalkeeper', 'intervals': [[0, 100]]},
    }
    assigned = {1: 'gk', 2: 'gk', 3: 'other', 4: 'field', 5: 'away_gk'}
    presence = {'gk': [[0, 110000]], 'other': [[0, 40000]], 'field': [[0, 100000]], 'away_gk': [[0, 100000]]}
    sides = {'gk': 'home', 'other': 'home', 'field': 'home', 'away_gk': 'away'}
    assert video_roles(tracks, assigned, presence, sides) == {
        'gk': 'goalkeeper',
        'other': 'universal',
        'field': 'universal',
        'away_gk': 'goalkeeper',
    }
