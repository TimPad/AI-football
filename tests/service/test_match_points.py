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


def test_v2_is_default_for_public_and_preview_and_v1_remains_available(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command, publish=True)
    run, home, away = _run(admin_client, match)
    possession = str(uuid4())

    def action(kind, player, sec, **kw):
        return dict(
            id=str(uuid4()),
            kind=kind,
            player_id=player,
            side='home' if player in home else 'away',
            start_ms=1000 * sec,
            end_ms=1000 * sec,
            attacking_direction='right' if player in home else 'left',
            **kw,
        )

    shot = action('shot', away[0], 191, start_xy=[4, 10], outcome='off_target', on_target=False)
    actions = [
        action('pass', home[1], 39, recipient_id=home[0], success=True, review='checked', possession_id=possession),
        action('shot', home[0], 41, start_xy=[36, 10], on_target=True, outcome='saved', possession_id=possession),
        action(
            'pass',
            home[1],
            150,
            success=False,
            review='checked',
            opponent_id=away[0],
            start_xy=[12, 10],
            end_xy=[6, 10],
        ),
        action('pass', home[1], 60, success=False, review='checked'),
        action('turnover', home[1], 190, start_xy=[5, 10], shot_id=shot['id']),
        shot,
        action('duel', home[1], 110, success=True, start_xy=[5, 10]),
    ]
    _save(admin_client, match, actions, [])
    mid = match['id']
    for path, query in [(f'public/matches/{mid}', {}), (f'matches/{mid}', {'run_id': run['id']})]:
        url = f'/api/v1/{path}/match-rating'
        response = admin_client.get(url, params=query)
        assert response.status_code == 200, response.text
        view = response.json()
        assert view['model_version'] == 'match-points-v2'
        items = {i['player_id']: i for i in view['items']}
        assert items[home[1]]['completed_passes'] == 1
        parts = {pid: {p['key']: (p['count'], p['points']) for p in item['parts']} for pid, item in items.items()}
        assert parts[home[1]] == {
            'pass': (3, 0.00),
            'chance_close': (1, 0.15),
            'loss_own': (1, -0.12),
            'loss_shot': (1, -0.18),
            'tackle': (1, 0.15),
            'defence_own': (1, 0.05),
        }
        assert parts[away[0]]['defence_attack'] == (1, -0.03)
        legacy = admin_client.get(url, params={**query, 'model_version': 'match-points-v1'}).json()
        assert legacy['model_version'] == 'match-points-v1'
        old = next(i for i in legacy['items'] if i['player_id'] == home[1])
        assert {p['key']: p['points'] for p in old['parts']} == {'pass': 0.03, 'tackle': 0.15}
        assert 'completed_passes' not in old and 'context' not in legacy['missing']
        assert admin_client.get(url, params={**query, 'model_version': 'other'}).status_code == 422


def test_v2_uses_confirmed_possession_and_known_outcomes_only():
    from aifootball.ratings.match_points import load_policy
    from aifootball.service.ratings.points_context import contextual_rating

    lineup = [dict(player_id=i, side=s) for i, s in [('p', 'home'), ('mate', 'home'), ('opp', 'away')]]
    passed = dict(kind='pass', side='home', player_id='p', id='p1', success=True, start_ms=1000)
    intercepted = dict(
        passed,
        id='p2',
        success=False,
        start_ms=15000,
        end_ms=16000,
        opponent_id='opp',
        end_xy=[9, 10],
        attacking_direction='right',
    )
    unknown = dict(passed, id='p3', success=None, start_ms=22000)
    turnover = dict(id='lost', kind='turnover', side='home', player_id='p', start_ms=16100)
    shot = dict(
        id='s',
        kind='shot',
        side='home',
        player_id='mate',
        start_ms=2000,
        start_xy=[38, 10],
        attacking_direction='right',
        possession_id='seq',
    )

    def calculate(complete_pass, extra=()):
        match = dict(
            lineup=lineup,
            goals=[],
            cards=[],
            actions=[dict(shot, at=2000, t=None)],
            passes={},
            goalkeepers={},
            presence={},
            partial=[],
            policy=load_policy(),
        )
        return contextual_rating(
            match,
            records=[complete_pass, intercepted, unknown],
            canonical=[shot, turnover, *extra],
            pitch=dict(length_m=40, width_m=20),
            run=None,
            pass_clock='video',
            action_clock='video',
        )

    result = calculate(passed)
    assert result['missing']['context'] == dict(chance_link=1, pass_outcome=1)
    assert result['items'][0]['parts'] == [
        dict(key='pass', count=2, points=0.01),
        dict(key='loss_own', count=1, points=-0.12),
    ]
    linked = dict(passed, possession_id='seq')
    assert calculate(linked)['items'][0]['parts'][-1]['key'] == 'chance_close'
    interruption = dict(id='other', kind='duel', side='away', player_id='opp', start_ms=1100)
    for result in (
        calculate(linked, [interruption]),
        calculate(dict(linked, clock_basis='game')),
        calculate(dict(linked, recipient_id='p')),
    ):
        assert not any(part['key'].startswith('chance_') for part in result['items'][0]['parts'])
