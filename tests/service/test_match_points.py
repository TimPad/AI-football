"""Публичный рейтинг матча по действиям: протокол, разметка по видео и передачи из видеоанализа."""

from uuid import uuid4

from .test_analysis_assignments import command
from .test_analysis_jobs import analytics_match, new_job  # noqa: F401
from .test_auto_rating_sources import _protocol
from .test_video_tagging import _run, _save, _tags


def _goal(send_command, match, **fields):
    goal = str(uuid4())
    event = {'id': goal, 'kind': 'goal', 'side': 'home', 'period': 1, 'elapsed_ms': 60000, **fields}
    added = send_command(match, 'add_event', {'event': event})
    assert added.status_code == 200, added.text
    return goal, added.json()


def _rating(client, match):
    response = client.get(f'/api/v1/public/matches/{match["id"]}/match-rating')
    assert response.status_code == 200, response.text
    return response.json()


def test_rating_waits_for_goal_authors_of_a_team_and_says_what_is_missing(admin_client, analytics_match, send_command):
    goal, match = _goal(send_command, analytics_match)
    match, _ = _protocol(admin_client, match, send_command, publish=True)
    _, home, away = _run(admin_client, match)
    actions, links = _tags(home, away, goal_id=goal)
    _save(admin_client, match, actions, links, complete=False)
    value = _rating(admin_client, match)
    # Гол хозяев без автора скрывает оценки хозяев; гости своих голов не забивали, их игроки размечены — оценены.
    assert value['ready'] is True and value['ready_sides'] == ['away']
    assert value['items'] and all(i['side'] == 'away' for i in value['items'])
    assert value['complete'] is False
    missing = value['missing']
    assert (missing['goals_total'], missing['goals_without_author']) == (1, 1)
    assert missing['goals_by_side']['home'] == {'total': 1, 'without_author': 1}
    # Сейв без вратаря, блок и отбор без игрока; возврат в момент отбора — часть отбора.
    assert missing['actions_without_player'] == 3
    assert missing['without_player'] == {'save': 1, 'shot_block': 1, 'tackle': 1}
    assert missing['goalkeeper_unknown'] == ['home', 'away']
    assert 'shots' in missing['partial_categories']
    assert value['policy']['points']['goal'] == 1.0


def test_rating_counts_goal_assist_tagged_shot_and_passes(admin_client, analytics_match, send_command):
    roster = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}').json()['lineup']
    # Задание обработки упорядочивает состав по player_id (а состав матча — по порядку добавления): трек 1 у _run — home[0].
    home = sorted(p['player_id'] for p in roster if p['side'] == 'home')
    goal, match = _goal(send_command, analytics_match, player_id=home[0], assist_id=home[1], assist_known=True)
    match, _ = _protocol(admin_client, match, send_command, publish=True)
    _, run_home, away = _run(admin_client, match)
    assert run_home[:2] == home[:2]
    actions, links = _tags(home, away, goal_id=goal)
    _save(admin_client, match, actions, links)
    value = _rating(admin_client, match)
    assert value['ready'] is True
    items = {i['player_id']: i for i in value['items']}
    scorer = {p['key']: (p['count'], p['points']) for p in items[home[0]]['parts']}
    assert scorer['goal'] == (1, 1.0) and scorer['shot_on_target'] == (1, 0.15)
    assert {p['key']: (p['count'], p['points']) for p in items[home[1]]['parts']}['assist'] == (1, 0.6)
    for item in items.values():
        total = 6.0 + sum(p['points'] for p in item['parts'])
        assert item['rating'] == round(min(10.0, max(3.0, total)) + 1e-9, 1)
    assert value['best_player_id'] == home[0]
    assert value['missing']['goals_without_author'] == 0


def test_rating_needs_a_published_protocol(admin_client, analytics_match):
    response = admin_client.get(f'/api/v1/public/matches/{analytics_match["id"]}/match-rating')
    assert response.status_code == 404


def test_rating_credits_the_chosen_blocker_and_goalkeeper(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command, publish=True)
    _, home, away = _run(admin_client, match)
    # Блок и сейв — тем гостям, кого выбрали в разметке, даже без вратаря в участии.
    actions, links = _tags(home, away, blocker=away[0], keeper=away[1])
    _save(admin_client, match, actions, links)
    value = _rating(admin_client, match)
    items = {i['player_id']: i for i in value['items']}
    parts = lambda pid: {p['key']: (p['count'], p['points']) for p in items[pid]['parts']}
    assert parts(away[0])['shot_block'] == (1, 0.15)
    assert parts(away[1])['save'] == (1, 0.2)
    assert value['missing']['without_player'] == {'tackle': 1}


def test_corrected_video_version_keeps_shots_and_defence_in_rating(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command, publish=True)
    run, home, away = _run(admin_client, match)
    actions, links = _tags(home, away, blocker=away[0], keeper=away[1])
    tagged = _save(admin_client, match, actions, links)
    before = {i['player_id']: i['parts'] for i in _rating(admin_client, match)['items']}
    # Правка подписей игроков — новая версия разбора того же видео: разметка ударов и защиты переходит в неё.
    review = command(admin_client, match, run, 'reviews').json()
    confirmed = command(admin_client, match, review, 'confirm')
    assert confirmed.status_code == 200, confirmed.text
    url = f'/api/v1/matches/{match["id"]}/performance-actions'
    current = admin_client.get(f'{url}?run_id={review["id"]}').json()['current']
    assert current['auto'] is False and current['status'] == 'confirmed'
    assert current['document']['source_analysis_run_id'] == review['id']
    assert current['provenance']['carried_from_version_id'] == tagged['id']
    assert current['canonical_actions'] == tagged['canonical_actions']
    published = command(admin_client, match, confirmed.json(), 'publish')
    assert published.status_code == 200, published.text
    after = {i['player_id']: i['parts'] for i in _rating(admin_client, match)['items']}
    assert after == before
    assert {p['key'] for p in after[away[1]]} >= {'save'} and {p['key'] for p in after[away[0]]} >= {'shot_block'}
    # Публикация не копирует разметку второй раз: у версии уже есть своя.
    versions = admin_client.get(url).json()['versions']
    assert sum(1 for v in versions if not v['auto']) == 2
