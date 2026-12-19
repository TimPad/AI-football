"""Снимок части зрителя: имена файлов как во фронтенде и обход открытых запросов на поддельном сайте."""

import json
from urllib.parse import quote

from aifootball.static_site import QUALIFICATIONS, RATING_PAGE, ROLES, build, static_file

T = '11111111-1111-1111-1111-111111111111'
M = '22222222-2222-2222-2222-222222222222'
TEAM = '33333333-3333-3333-3333-333333333333'
P1 = '44444444-4444-4444-4444-444444444444'
P2 = '55555555-5555-5555-5555-555555555555'
LOGO = '66666666-6666-6666-6666-666666666666'
PROTOCOL = '77777777-7777-7777-7777-777777777777'
SNAP = '88888888-8888-8888-8888-888888888888'


def test_file_names_match_the_frontend_vectors():
    # Те же векторы — в web/src/api/static.test.ts.
    assert static_file('/public/matches/m1') == '/public/matches/m1/index.json'
    assert static_file('/public/matches/m1/action-stats?period=all') == (
        '/public/matches/m1/action-stats/q-cGVyaW9kPWFsbA.json'
    )
    assert static_file('/public/x?offset=0&limit=50') == static_file('/public/x?limit=50&offset=0')
    assert static_file('/public/x?limit=50&offset=0') == '/public/x/q-bGltaXQ9NTAmb2Zmc2V0PTA.json'
    assert static_file(f'/public/x?stage_label={quote("Финал")}') == '/public/x/q-c3RhZ2VfbGFiZWw90KTQuNC90LDQuw.json'


def site():
    """Открытые ответы одного турнира: матч без видеоанализа, два тайма, 25 строк рейтинга, игроки в разных ответах."""
    match = {
        'id': M,
        'tournament': {'id': T, 'name': 'Лига'},
        'scheduled_at': '2026-12-06T12:00:00+00:00',
        'home_logo_id': LOGO,
        'away_logo_id': None,
        'public_protocol_id': PROTOCOL,
    }
    page = lambda items, total=None: {'items': items, 'total': len(items) if total is None else total}
    answers = {
        '/public/tournaments?limit=100&offset=0': page([{'id': T, 'name': 'Лига'}]),
        f'/public/tournaments/{T}': {'id': T},
        f'/public/tournaments/{T}/standings': {'groups': []},
        f'/public/tournaments/{T}/fixtures?limit=100&offset=0': page([]),
        f'/public/tournaments/{T}/teams?limit=100&offset=0': page([{'id': TEAM, 'logo_id': LOGO}]),
        f'/public/tournaments/{T}/teams/{TEAM}?limit=50&offset=0': {'players': page([{'player_id': P1}], 60)},
        f'/public/tournaments/{T}/teams/{TEAM}?limit=50&offset=50': {'players': page([], 60)},
        f'/public/tournaments/{T}/matches?limit=100&offset=0': page([match]),
        f'/public/matches/{M}': match,
        f'/public/matches/{M}/match-rating': {'rows': [{'player_id': P2}]},
        f'/public/matches/{M}/ratings': {'snapshot_id': SNAP},
        f'/public/protocols/{PROTOCOL}': {'regulation': {'rules': {'periods_s': [1200, 1200]}}},
        f'/public/matches/{M}/action-stats?period=all': {'periods': [{'key': 'all'}]},
    }

    def fetch(path):
        if path in answers:
            return 200, json.dumps(answers[path]).encode()
        base, _, query = path.partition('?')
        if base == f'/public/tournaments/{T}/ratings':
            return 200, json.dumps({'snapshot_id': SNAP, 'items': [], 'total': 25}).encode()
        if base.startswith(('/public/players/', f'/public/matches/{M}/')):
            if 'analysis' in path:
                return 404, json.dumps(
                    {'error': {'code': 'not_found', 'message': 'Видеоанализ не опубликован'}}
                ).encode()
            return 200, json.dumps({'appearances': {'total': 1}, 'teams': {'total': 1}}).encode()
        return 404, b'{"error": {"code": "not_found"}}'

    return fetch


def load(snapshot, path):
    return json.loads(snapshot.files[static_file(path)])


def test_snapshot_walks_public_answers_and_keeps_errors_like_the_server():
    s = build(site(), lambda logo: (200, b'PNG ' + logo.encode()))

    assert load(s, f'/public/matches/{M}') == json.loads(s.files['/matches.json'])[0]
    assert json.loads(s.files['/tournaments.json']) == [{'id': T, 'name': 'Лига'}]
    # Списки с фильтрами страница считает сама — их ответов в снимке нет.
    assert static_file('/public/tournaments?limit=100&offset=0') not in s.files
    assert static_file(f'/public/tournaments/{T}/matches?limit=100&offset=0') not in s.files
    # Нет видеоанализа — сохранён ответ сервера с кодом.
    assert load(s, f'/public/matches/{M}/analysis') == {
        '__static_error': {
            'status': 404,
            'body': {'error': {'code': 'not_found', 'message': 'Видеоанализ не опубликован'}},
        }
    }
    # Тайм из регламента протокола; состав команды постранично; рейтинг матча за выпуск.
    for path in (
        f'/public/matches/{M}/action-stats?period=1',
        f'/public/matches/{M}/action-stats?period=2',
        f'/public/tournaments/{T}/teams/{TEAM}?offset=50&limit=50',
        f'/public/matches/{M}/ratings?snapshot_id={SNAP}',
        f'/public/tournaments/{T}/ratings?qualification=qualified&limit=5&offset=0',
        f'/public/tournaments/{T}/ratings?snapshot_id={SNAP}&position=pivot&team_id={TEAM}&limit=20&offset=20',
    ):
        assert static_file(path) in s.files, path
    assert static_file(f'/public/matches/{M}/action-stats?period=3') not in s.files
    # Все сочетания фильтров рейтинга, каждое на две страницы по 20 строк.
    combos = (1 + len(ROLES)) * (1 + 1) * (1 + len(QUALIFICATIONS))
    rating_files = [n for n in s.files if n.startswith(f'/public/tournaments/{T}/ratings/')]
    assert len(rating_files) == combos * 2 + 2 and RATING_PAGE == 20
    # Игроки найдены и в составе, и в рейтинге матча — с турниром и без.
    for pid in (P1, P2):
        for scope in ('', f'&tournament_id={T}'):
            assert static_file(f'/public/players/{pid}?limit=50&offset=0&teams_offset=0{scope}') in s.files
        # История рейтинга игрока — текущий выпуск и выпуск по ссылке из таблицы.
        for sid in ('', f'&snapshot_id={SNAP}'):
            assert static_file(f'/public/players/{pid}/ratings?tournament_id={T}{sid}') in s.files
    assert s.logos == {LOGO: b'PNG ' + LOGO.encode()}
