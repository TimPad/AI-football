"""Обновление только интерфейса зрителя. По умолчанию проверяет данные и собирает сайт без записи в бакет."""

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import UUID

REPO = 'TimPad/AI-football'
STORAGE = 'https://storage.yandexcloud.net/aifootball-watch/'
CURRENT = 'static-api/current.json'
PACK = 'replay-pack.json'
DIST = Path('web/dist-static')
ASSETS = 'assets/viewer'
IMMUTABLE = 'public, max-age=31536000, immutable'
HTML = 'text/html; charset=utf-8'
TYPES = {
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.woff2': 'font/woff2',
}


def token():
    """Короткоживущий IAM-токен из GitHub Actions OIDC. Ключей в репозитории нет."""
    query = urlencode({'audience': f'https://github.com/{REPO}'})
    request = Request(
        os.environ['ACTIONS_ID_TOKEN_REQUEST_URL'] + '&' + query,
        headers={'Authorization': 'Bearer ' + os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']},
    )
    with urlopen(request, timeout=30) as response:
        jwt = json.load(response)['value']
    body = urlencode(
        {
            'grant_type': 'urn:ietf:params:oauth:grant-type:token-exchange',
            'requested_token_type': 'urn:ietf:params:oauth:token-type:access_token',
            'audience': os.environ['YC_VIEWER_SERVICE_ACCOUNT_ID'],
            'subject_token': jwt,
            'subject_token_type': 'urn:ietf:params:oauth:token-type:id_token',
        }
    ).encode()
    with urlopen('https://auth.yandex.cloud/oauth/token', data=body, timeout=30) as response:
        return json.load(response)['access_token']


def read(key, *, head=False):
    request = Request(STORAGE + key, method='HEAD' if head else 'GET', headers={'Cache-Control': 'no-cache'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                if int(response.headers['Content-Length']) <= 0:
                    raise ValueError(f'Пустой объект {key}')
                return response.read(), response.headers['ETag']
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code < 500 and error.code != 429):
                raise
            time.sleep(2**attempt)


def put(iam, key, data, etag=None):
    if re.fullmatch(r'assets/viewer/[\w.-]+', key) and Path(key).suffix in TYPES:
        kind, cache = TYPES[Path(key).suffix], IMMUTABLE
    elif key == 'index.html' or re.fullmatch(r'watch/matches/[a-f0-9-]{36}', key):
        kind, cache = HTML, 'no-cache'
    else:
        raise ValueError(f'Недопустимый путь записи {key}')
    condition = {'If-Match': etag} if etag else {'If-None-Match': '*'}
    headers = {'Authorization': f'Bearer {iam}', 'Content-Type': kind, 'Cache-Control': cache, **condition}
    with urlopen(Request(STORAGE + key, method='PUT', headers=headers, data=data), timeout=30):
        pass


def data_files():
    return {key: read(key)[0] for key in (CURRENT, PACK)}


def check_data(files):
    current, pack = json.loads(files[CURRENT]), json.loads(files[PACK])
    root = current['root']
    if not re.fullmatch(r'/static-api/\d{8}-\d{6}', root) or not re.fullmatch(r'replays-[a-f0-9]{20}', pack['name']):
        raise ValueError('Некорректный адрес снимка или повторов')
    root = root[1:]
    matches = {str(UUID(m['id'])) for m in json.loads(read(f'{root}/matches.json')[0])}
    videos = set(current.get('video_matches', []))
    if not pack['matches'] or not pack['matches'].keys() <= matches or not videos <= matches:
        raise ValueError('Список повторов или видео не соответствует снимку')
    prefix = f'assets/{pack["name"]}'
    required = [f'{prefix}/engine.js', f'{root}/tournaments.json']
    for mid in videos:
        required.append(f'{root}/public/matches/{mid}/analysis/index.json')
    count = 0
    for mid, entry in pack['matches'].items():
        detail = json.loads(read(f'{root}/public/matches/{mid}/index.json')[0])
        if (
            detail['id'] != mid
            or detail['status'] != 'ended'
            or not entry['protocol']
            or detail['public_protocol_id'] != entry['protocol']
        ):
            raise ValueError(f'Изменился протокол матча {mid}')
        size = len(entry['starts'])
        if not size or any(not 1 <= n <= size for nums in entry.get('events', {}).values() for n in nums):
            raise ValueError(f'Неверные номера повторов матча {mid}')
        required.extend(f'{prefix}/{mid}/{n}.json' for n in range(1, size + 1))
        count += size
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda key: read(key, head=True), required))
    print(f'{root} · матчей {len(matches)} · 3D-повторов {count}', flush=True)
    return [f'watch/matches/{mid}' for mid in sorted(matches)] + ['index.html']


def build(pack):
    manifest = json.dumps(json.loads(pack), separators=(',', ':'))
    subprocess.run(
        ['npm', '--prefix', 'web', 'run', 'build:static', '--', '--assetsDir', ASSETS],
        env={'PATH': os.environ['PATH'], 'HOME': os.environ['HOME'], 'VITE_REPLAY_PACK': manifest},
        check=True,
    )
    assets = {}
    for path in (DIST / ASSETS).iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix not in TYPES:
            raise ValueError(f'Неожиданный файл сборки {path}')
        assets[path.relative_to(DIST).as_posix()] = path.read_bytes()
    html = (DIST / 'index.html').read_bytes()
    if not any(manifest.encode() in body for key, body in assets.items() if key.endswith('.js')):
        raise ValueError('В сборке отсутствует манифест 3D-повторов')
    links = re.findall(r'(?:src|href)="/([^"]+)"', html.decode())
    if not any(key.endswith('.js') for key in links) or not set(links) <= assets.keys():
        raise ValueError('Страница ссылается на отсутствующие файлы')
    return html, assets


def still_main():
    sha = subprocess.check_output(
        ['git', 'ls-remote', '--exit-code', 'origin', 'refs/heads/main'], text=True, timeout=25
    ).split()[0]
    return sha == os.environ['GITHUB_SHA']


def publish(files, pages, html, assets):
    if not still_main():
        print('В main появился новый коммит, пропускаем публикацию')
        return
    iam = token()
    for key, data in assets.items():
        try:
            put(iam, key, data)
        except HTTPError as error:
            if error.code != 412:  # Файл с этим хешем уже есть. Сверяем его содержимое ниже.
                raise
        if read(key)[0] != data:
            raise RuntimeError(f'Содержимое {key} отличается от сборки')

    previous = {key: read(key) for key in pages}
    if not still_main() or data_files() != files:
        raise RuntimeError('Во время сборки изменились main, статистика или повторы')
    changed = []
    try:
        # Сначала прямые ссылки, главная последней. If-Match защищает от параллельной ручной выгрузки.
        for key, (old, etag) in previous.items():
            if old == html:
                continue
            changed.append(key)
            put(iam, key, html, etag)
            if read(key)[0] != html:
                raise RuntimeError(f'Не обновилась страница {key}')
        if data_files() != files:
            raise RuntimeError('Во время публикации изменились данные')
    except Exception:
        for key in reversed(changed):
            try:
                body, etag = read(key)
                if body == html:
                    put(iam, key, previous[key][0], etag)
            except Exception:
                print(f'Не удалось проверить откат {key}', flush=True)
        raise
    print(f'Проверено страниц {len(pages)}, обновлено {len(changed)}. Статистика и повторы сохранены.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='Публикация из GitHub Actions после проверок main')
    args = parser.parse_args()
    if args.publish and (os.getenv('GITHUB_REPOSITORY'), os.getenv('GITHUB_EVENT_NAME'), os.getenv('GITHUB_REF')) != (
        REPO,
        'push',
        'refs/heads/main',
    ):
        parser.error('Публикация разрешена только при push в main')
    files = data_files()
    pages = check_data(files)
    html, assets = build(files[PACK])
    if args.publish:
        publish(files, pages, html, assets)


if __name__ == '__main__':
    main()
