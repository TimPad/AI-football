"""Разметка ударов и защиты по видео в кабинете: закладки прогона и сводка для зрителя."""

import json
from uuid import uuid4

from .test_analysis_assignments import command
from .test_analysis_import import upload
from .test_analysis_jobs import analytics_match, new_job  # noqa: F401
from .test_auto_rating_sources import _protocol

BOARD = {
    'source': 'broadcast',
    'overlay': 'Мяч ТВ',
    'final': {'left': 1, 'right': 0},
    'goals': [{'t_s': 75.0, 'side': 'left', 'period': 1, 'elapsed_s': 75.0}],
}
SHOT = {'kind': 'shot', 'team': 'A', 'start_s': 40.0, 'on_target': True, 'confidence': 0.6}
# Трек бьющего (у кого мяч в момент удара) и точка удара — как в пакете обработчика.
SHOT_BY = {**SHOT, 'track_id': 1, 'start_xy': [30.54, 8.26]}


def _run(client, match, publish=True, candidates=(SHOT,)):
    """Видеоанализ с табло, повтором и ударами-кандидатами; треки 1–2 — хозяева, 3 — гость."""
    from test_analysis_exchange import events_doc, result_zip

    def mutate(m, r, t, c):
        m.update(contract_version='3')
        r['scoreboard'] = BOARD
        c['camera_registration'] = {'share': {'ok': 0.9}, 'replays': [[80.0, 90.0]], 'keyframes': 10}

    events = json.loads(events_doc())
    events['candidates'] = list(candidates)
    job = new_job(client, match)
    run = upload(client, match, result_zip(job, mutate=mutate, extras={'events.json': json.dumps(events).encode()}))
    assert run.status_code == 200, run.text
    run = run.json()
    roster = run['context']['rosters']
    home = [p['player_id'] for p in roster if p['side'] == 'home']
    away = [p['player_id'] for p in roster if p['side'] == 'away']
    saved = client.put(
        f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/assignments',
        json={
            'request_id': str(uuid4()),
            'expected_revision': run['revision'],
            'side_map': {'A': 'home', 'B': 'away'},
            'assignments': [{'track_id': 1, 'player_id': home[0]}, {'track_id': 3, 'player_id': away[0]}],
        },
    )
    assert saved.status_code == 200, saved.text
    run = command(client, match, saved.json(), 'confirm').json()
    if publish:
        run = command(client, match, run, 'publish').json()
    return run, home, away


def test_moments_give_halves_board_goals_replays_and_shot_candidates(admin_client, analytics_match):
    # Удар гостей с трека 3 — его игрок; удар хозяев с того же трека — игрок другой команды, не подсказка; трек 2
    # не размечен.
    away_shot = {**SHOT, 'team': 'B', 'start_s': 150.0, 'track_id': 3, 'start_xy': [12.0, 4.0]}
    stray = {**SHOT, 'start_s': 160.0, 'on_target': False, 'track_id': 3}
    unlabelled = {**SHOT, 'start_s': 170.0, 'on_target': None, 'track_id': 2}
    run, home, away = _run(
        admin_client, analytics_match, publish=False, candidates=(SHOT_BY, away_shot, stray, unlabelled)
    )
    moments = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/moments')
    assert moments.status_code == 200, moments.text
    body = moments.json()
    # Кто в кадре: размеченные игроки и отрезки их фрагментов — подсказка, кто сделал отметку.
    tracks = {t['track_id']: t['intervals'] for t in run['tracks']}
    on_screen = {p['player_id']: p['intervals'] for p in body.pop('on_screen')}
    assert on_screen == {home[0]: tracks[1], away[0]: tracks[3]}
    assert body == {
        'run_id': run['id'],
        'video_s': 240.0,
        'halves': [[0.0, 240.0]],
        'side_map': {'A': 'home', 'B': 'away'},
        'board_final': {'left': 1, 'right': 0},
        'board_goals': [{'t_s': 75.0, 'plate': 'left'}],
        'replays': [[80.0, 90.0]],
        'shots': [
            {'t_s': 40.0, 'side': 'home', 'on_target': True, 'player_id': home[0], 'xy': [30.5, 8.3]},
            {'t_s': 150.0, 'side': 'away', 'on_target': True, 'player_id': away[0], 'xy': [12.0, 4.0]},
            {'t_s': 160.0, 'side': 'home', 'on_target': False, 'player_id': None, 'xy': None},
            {'t_s': 170.0, 'side': 'home', 'on_target': None, 'player_id': None, 'xy': None},
        ],
        'interceptions': [],
    }


def test_shot_player_follows_the_part_of_a_split_track_at_the_shot():
    from aifootball.service.analysis.queries import shot_player

    # Трек 5 пользователь разрезал: до 10 с — хозяин, после — гость (перескок трекера на соперника).
    tracks = [
        {'track_id': 10, 'split_from': 5, 'intervals': [[0.0, 10.0]]},
        {'track_id': 11, 'split_from': 5, 'intervals': [[10.0, 20.0]]},
        {'track_id': 6, 'intervals': [[0.0, 30.0]]},
    ]
    assigned = {10: 'h', 11: 'a', 6: 'h2'}
    sides = {'h': 'home', 'a': 'away', 'h2': 'home'}

    assert shot_player(5, 4.0, tracks, assigned, sides, 'home') == 'h'
    assert shot_player(5, 12.0, tracks, assigned, sides, 'away') == 'a'
    assert shot_player(5, 20.03, tracks, assigned, sides, 'away') == 'a'  # рамка на конце отрезка
    assert shot_player(5, 12.0, tracks, assigned, sides, 'home') is None  # часть — игрок соперника
    assert shot_player(5, 25.0, tracks, assigned, sides, 'home') is None
    assert shot_player(None, 4.0, tracks, assigned, sides, 'home') is None


def _tags(home, away, goal_id=None, blocker=None, keeper=None):
    """В створ (с сейвом гостя), мимо, заблокирован (блок гостя), отбор гостя (с проигранным единоборством хозяев).
    blocker и keeper — игроки гостей у блока и сейва, как их выбирает разметка."""
    on, off, blocked = (str(uuid4()) for _ in range(3))
    at = lambda s: {'start_ms': s * 1000, 'end_ms': s * 1000}
    actions = [
        {
            'id': on,
            'kind': 'shot',
            'side': 'home',
            'player_id': home[0],
            'on_target': True,
            'outcome': 'saved',
            'start_xy': [30.0, 10.0],
            **at(40),
        },
        {
            'id': str(uuid4()),
            'kind': 'save',
            'side': 'away',
            'player_id': keeper,
            'shot_id': on,
            'outcome': 'success',
            'success': True,
            **at(40),
        },
        {'id': off, 'kind': 'shot', 'side': 'home', 'on_target': False, 'outcome': 'off_target', **at(100)},
        {'id': blocked, 'kind': 'shot', 'side': 'home', 'opponent_id': blocker, 'outcome': 'failure', **at(150)},
        {'id': str(uuid4()), 'kind': 'shot_block', 'side': 'away', 'player_id': blocker, 'shot_id': blocked, **at(150)},
        {'id': str(uuid4()), 'kind': 'duel', 'side': 'away', 'success': True, 'outcome': 'success', **at(200)},
        {'id': str(uuid4()), 'kind': 'duel', 'side': 'home', 'success': False, 'outcome': 'failure', **at(200)},
        {'id': str(uuid4()), 'kind': 'recovery', 'side': 'away', **at(200)},
    ]
    links = []
    if goal_id:
        shot = str(uuid4())
        actions.append(
            {
                'id': shot,
                'kind': 'shot',
                'side': 'home',
                'on_target': True,
                'outcome': 'goal',
                'start_xy': [36.0, 10.0],
                **at(70),
            }
        )
        links.append({'kind': 'canonical', 'canonical_event_id': goal_id, 'source_event_id': shot})
    return actions, links


def _save(client, match, actions, links, status='confirmed', complete=True):
    overview = client.get(f'/api/v1/matches/{match["id"]}/performance-actions').json()
    current = overview['current']['document']
    # Разметка заменяет свои прежние действия: в версии, на которой она основана, они уже могут быть.
    ids = {a['id'] for a in actions}
    current = {**current, 'actions': [a for a in current['actions'] if a['id'] not in ids]}
    coverage = [{'status': 'complete' if complete else 'partial', 'intervals': None, 'player_ids': None}]
    doc = {
        **current,
        'actions': current['actions'] + actions,
        'links': current.get('links', []) + links,
        'completeness': {
            **current['completeness'],
            **{c: coverage for c in ('shots', 'saves', 'shot_blocks', 'duels', 'recoveries')},
        },
    }
    saved = client.put(
        f'/api/v1/matches/{match["id"]}/performance-actions',
        json={
            'request_id': str(uuid4()),
            'expected_revision': overview['revision'],
            'expected_match_revision': overview['match_revision'],
            'status': status,
            'document': doc,
        },
    )
    assert saved.status_code == 200, saved.text
    return saved.json()


def _row(stats, key):
    return next(r for r in stats['rows'] if r['key'] == key)


def test_guest_sees_confirmed_tagging_before_actions_are_published(admin_client, analytics_match, send_command):
    match, _ = _protocol(admin_client, analytics_match, send_command)
    _, home, away = _run(admin_client, match)
    public = f'/api/v1/public/matches/{match["id"]}/action-stats'
    assert _row(admin_client.get(public).json(), 'shots_total')['source'] == 'cv_auto'
    actions, links = _tags(home, away)
    _save(admin_client, match, actions, links, status='review')  # черновик разметки зрителю не виден
    assert _row(admin_client.get(public).json(), 'shots_total')['source'] == 'cv_auto'
    _save(admin_client, match, actions, links)
    stats = admin_client.get(public).json()
    value = lambda key, side: _row(stats, key)[side]['value']
    assert [value(k, 'home') for k in ('shots_total', 'shots_on_target', 'shots_off_target', 'shots_blocked')] == [
        3,
        1,
        1,
        1,
    ]
    assert (value('saves', 'away'), value('shot_blocks', 'away'), value('recoveries', 'away')) == (1, 1, 1)
    duels = _row(stats, 'duels_won')
    assert (duels['away']['value'], duels['home']['value']) == (100.0, 0.0)
    assert {_row(stats, k)['source'] for k in ('shots_total', 'saves', 'duels_won')} == {'manual'}
    assert _row(stats, 'shots_total')['coverage'] == 'complete' and stats['coverage']['shots'] == 'complete'
    # Передачи остаются из видео; на карте ударов — удар с отмеченной точкой.
    assert _row(stats, 'passes_total')['source'] == 'cv_auto'
    assert [(s['x'], s['y'], s['on_target'], s['player_id']) for s in stats['shots']] == [(30.0, 10.0, True, home[0])]
    # Две отметки без исполнителя остаются только в командной сводке.
    assert len(stats['player_actions']) == 1
    shooter = stats['player_actions'][0]
    assert (shooter['player_id'], shooter['shots_total'], shooter['shots_on_target']) == (home[0], 1, 1)


def test_confirmed_shot_review_replaces_player_counts_including_removed_author(
    admin_client, analytics_match, send_command
):
    match, _ = _protocol(admin_client, analytics_match, send_command)
    _, home, away = _run(admin_client, match, candidates=[SHOT_BY])
    url = f'/api/v1/public/matches/{match["id"]}/action-stats'
    before = admin_client.get(url).json()['player_actions']
    assert [r['player_id'] for r in before] == [home[0]]
    actions, links = _tags(home, away, keeper=away[0], blocker=away[0])
    actions[0]['player_id'] = None
    for action in actions[:2]:
        action.update(start_ms=125000, end_ms=125000)
    _save(admin_client, match, actions, links, status='review')
    assert admin_client.get(url).json()['player_actions'] == before
    _save(admin_client, match, actions, links)
    after = {r['player_id']: r for r in admin_client.get(url).json()['player_actions']}
    assert set(after) == {away[0]}
    assert after[away[0]]['saves'] == after[away[0]]['shot_blocks'] == 1


def test_tagged_goal_links_to_the_protocol_goal(admin_client, analytics_match, send_command):
    goal = str(uuid4())
    added = send_command(
        analytics_match,
        'add_event',
        {'event': {'id': goal, 'kind': 'goal', 'side': 'home', 'period': 1, 'elapsed_ms': 60000}},
    )
    assert added.status_code == 200, added.text
    match, _ = _protocol(admin_client, added.json(), send_command)
    _, home, away = _run(admin_client, match)
    actions, links = _tags(home, away, goal_id=goal)
    _save(admin_client, match, actions, links, complete=False)
    stats = admin_client.get(f'/api/v1/public/matches/{match["id"]}/action-stats').json()
    # Гол — удар в створ; точка удара — из разметки, сам гол — из протокола.
    assert (_row(stats, 'shots_total')['home']['value'], _row(stats, 'shots_on_target')['home']['value']) == (4, 2)
    assert _row(stats, 'shots_total')['coverage'] == 'partial'
    goals = [s for s in stats['shots'] if s['goal']]
    assert [(s['x'], s['y']) for s in goals] == [(36.0, 10.0)]
