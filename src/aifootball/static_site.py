"""Снимок части зрителя для статического хостинга (Object Storage).

Обходит только открытые запросы сайта (GET /api/v1/public/...) и раскладывает ответы по файлам: путь запроса без
/api/v1, затем index.json или q-<отсортированные параметры в base64url>.json — так же имя строит web/src/api/static.ts.
Закрытых данных в снимке быть не может: кабинетные запросы обходчик не делает. Ответ с ошибкой сохраняется как
{"__static_error": {...}}, чтобы страница вела себя как с сервером (например, «нет видеоанализа» — 404).

Списки с фильтрами (матч-центр по дням, «ближайшие» и «последние», каталог турниров, матчи турнира) страница
считает сама по matches.json и tournaments.json; остальные сочетания параметров снимаются заранее.
"""

import base64
import json
import re
from collections.abc import Callable
from urllib.parse import parse_qsl

# (статус, тело ответа) на путь вида /public/... — без /api/v1.
Fetch = Callable[[str], tuple[int, bytes]]

ALL_PAGE = 100  # шаг all() во фронтенде
TEAM_PAGE = 50  # состав на странице команды
PROFILE_PAGE = 50  # матчи и команды на странице игрока
RATING_PAGE = 20  # таблица рейтинга турнира
ROLES = ('goalkeeper', 'fixo', 'ala', 'pivot', 'universal')  # фильтр позиций таблицы рейтинга
QUALIFICATIONS = ('qualified', 'preliminary', 'unknown')
PERIOD = re.compile(r'^[1-9][0-9]?$')
UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')


def static_file(path):
    """Имя файла ответа в снимке; совпадает со staticFile во фронтенде."""
    base, _, search = path.partition('?')
    pairs = sorted(parse_qsl(search, keep_blank_values=True))
    canonical = '&'.join(f'{k}={v}' for k, v in pairs)
    name = 'q-' + base64.urlsafe_b64encode(canonical.encode()).decode().rstrip('=') if canonical else 'index'
    return f'{base}/{name}.json'


def _values(data, keys):
    """Все значения ключей keys на любой глубине ответа."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key in keys and isinstance(value, str):
                yield value
            else:
                yield from _values(value, keys)
    elif isinstance(data, list):
        for item in data:
            yield from _values(item, keys)


class Snapshot:
    """Обход открытых запросов: files — файлы снимка (путь → тело), logos — логотипы команд."""

    def __init__(self, fetch: Fetch):
        self.fetch = fetch
        self.files: dict[str, bytes] = {}
        self.logos: dict[str, bytes] = {}
        self.answers: dict[str, tuple[bool, int, object]] = {}
        self.requests = 0

    def get(self, path, store=True):
        """Ответ на путь (None при ошибке); с store=True он ложится в снимок, ошибка — тоже."""
        if path not in self.answers:
            self.requests += 1
            status, body = self.fetch(path)
            try:
                data = json.loads(body) if body else None
            except ValueError:
                data = None
            self.answers[path] = (200 <= status < 300, status, data)
        ok, status, data = self.answers[path]
        name = static_file(path)
        if store and name not in self.files:
            stored = data if ok else {'__static_error': {'status': status, 'body': data}}
            self.files[name] = json.dumps(stored, ensure_ascii=False).encode()
        return data if ok else None

    def collect(self, path, store=True):
        """Все элементы постраничного списка так же, как их собирает all() во фронтенде."""
        items = []
        sep = '&' if '?' in path else '?'
        while True:
            page = self.get(f'{path}{sep}limit={ALL_PAGE}&offset={len(items)}', store)
            if not page or not page['items']:
                return items
            items += page['items']
            if len(items) >= page['total']:
                return items

    def offsets(self, total, size):
        return range(0, max(total, 1), size)

    def tournament(self, t):
        tid = t['id']
        self.get(f'/public/tournaments/{tid}')
        self.get(f'/public/tournaments/{tid}/standings')
        self.collect(f'/public/tournaments/{tid}/fixtures')
        teams = self.collect(f'/public/tournaments/{tid}/teams')
        for team in teams:
            base = f'/public/tournaments/{tid}/teams/{team["id"]}'
            first = self.get(f'{base}?limit={TEAM_PAGE}&offset=0')
            for offset in self.offsets(first['players']['total'] if first else 0, TEAM_PAGE)[1:]:
                self.get(f'{base}?limit={TEAM_PAGE}&offset={offset}')
        return teams, self.collect(f'/public/tournaments/{tid}/matches', store=False)

    def match(self, m):
        mid = m['id']
        self.get(f'/public/matches/{mid}')
        analysis = self.get(f'/public/matches/{mid}/analysis')
        self.get(f'/public/matches/{mid}/match-rating')
        ratings = self.get(f'/public/matches/{mid}/ratings')
        if ratings and ratings.get('snapshot_id'):
            self.get(f'/public/matches/{mid}/ratings?snapshot_id={ratings["snapshot_id"]}')
        protocol = self.get(f'/public/protocols/{m["public_protocol_id"]}') if m.get('public_protocol_id') else None
        # Вкладки периодов: из статистики действий, из регламента протокола и из таймов видеоанализа.
        stats = self.get(f'/public/matches/{mid}/action-stats?period=all')
        periods = {str(p.get('key')) for p in (stats or {}).get('periods') or [] if isinstance(p, dict)}
        if protocol:
            periods |= {str(i + 1) for i in range(len(protocol['regulation']['rules'].get('periods_s') or []))}
        if analysis:
            periods |= {str(p['key'])[1:] for p in analysis.get('periods') or [] if re.match(r'^h\d$', str(p['key']))}
        for period in sorted(p for p in periods if PERIOD.match(p)):
            self.get(f'/public/matches/{mid}/action-stats?period={period}')

    def ratings(self, tid, team_ids, snapshot_ids):
        """Лидеры матч-центра и таблица рейтинга со всеми сочетаниями фильтров, кроме этапа (он вводится текстом)."""
        self.get(f'/public/tournaments/{tid}/ratings?qualification=qualified&limit=5&offset=0')
        first = self.get(f'/public/tournaments/{tid}/ratings?limit={RATING_PAGE}&offset=0')
        snapshots = set(snapshot_ids) | ({first['snapshot_id']} if first and first.get('snapshot_id') else set())
        for sid in sorted(snapshots):
            for role in ('', *ROLES):
                for team in ('', *team_ids):
                    for qualification in ('', *QUALIFICATIONS):
                        query = f'snapshot_id={sid}' + ''.join(
                            f'&{k}={v}'
                            for k, v in (('position', role), ('team_id', team), ('qualification', qualification))
                            if v
                        )
                        page = self.get(f'/public/tournaments/{tid}/ratings?{query}&limit={RATING_PAGE}&offset=0')
                        for offset in self.offsets(page['total'] if page else 0, RATING_PAGE)[1:]:
                            self.get(f'/public/tournaments/{tid}/ratings?{query}&limit={RATING_PAGE}&offset={offset}')
        return snapshots

    def player(self, pid, snapshots_of):
        """Профиль игрока (весь и по турниру) и история его рейтинга по каждому выпуску турнира."""
        for tid, snapshots in snapshots_of.items():
            for sid in ('', *sorted(snapshots)):
                self.get(f'/public/players/{pid}/ratings?tournament_id={tid}' + (f'&snapshot_id={sid}' if sid else ''))
        for tid in ('', *snapshots_of):
            scope = f'&tournament_id={tid}' if tid else ''
            first = self.get(f'/public/players/{pid}?limit={PROFILE_PAGE}&offset=0&teams_offset=0{scope}')
            if not first:
                continue
            for offset in self.offsets(first['appearances']['total'], PROFILE_PAGE):
                for teams_offset in self.offsets(first['teams']['total'], PROFILE_PAGE):
                    self.get(
                        f'/public/players/{pid}?limit={PROFILE_PAGE}&offset={offset}&teams_offset={teams_offset}{scope}'
                    )

    def stored(self):
        """Успешные ответы, попавшие в снимок."""
        for path, (ok, _, data) in list(self.answers.items()):
            if ok and static_file(path) in self.files:
                yield path, data


def build(fetch: Fetch, fetch_logo: Callable[[str], tuple[int, bytes]] | None = None) -> Snapshot:
    """Полный обход открытых данных; fetch_logo(logo_id) — байты PNG логотипа команды."""
    s = Snapshot(fetch)
    tournaments = s.collect('/public/tournaments', store=False)
    matches, teams_of, snapshots_of = [], {}, {}
    for t in tournaments:
        teams, found = s.tournament(t)
        teams_of[t['id']] = [team['id'] for team in teams]
        matches += found
    for m in sorted(matches, key=lambda m: (m['scheduled_at'], m['id'])):
        s.match(m)
    for t in tournaments:
        mine = [m['id'] for m in matches if m['tournament']['id'] == t['id']]
        snapshot_ids = {
            data['snapshot_id']
            for path, data in s.stored()
            if any(path.startswith(f'/public/matches/{mid}/ratings') for mid in mine) and data.get('snapshot_id')
        }
        snapshots_of[t['id']] = s.ratings(t['id'], teams_of[t['id']], snapshot_ids)
    players = {p for _, data in list(s.stored()) for p in _values(data, {'player_id'}) if UUID.match(p)}
    for pid in sorted(players):
        s.player(pid, snapshots_of)
    if fetch_logo:
        logos = {
            v
            for _, data in list(s.stored()) + [('', matches)]
            for v in _values(data, {'logo_id', 'home_logo_id', 'away_logo_id'})
            if UUID.match(v)
        }
        for logo in sorted(logos):
            status, body = fetch_logo(logo)
            if status == 200:
                s.logos[logo] = body
    s.files['/matches.json'] = json.dumps(matches, ensure_ascii=False).encode()
    s.files['/tournaments.json'] = json.dumps(tournaments, ensure_ascii=False).encode()
    return s
