"""Снимок части зрителя для Object Storage: выгрузка открытых данных сайта и, с --bucket, загрузка в бакет.

  npm --prefix web run build:static
  python scripts/export_static_site.py --site http://127.0.0.1:8000 --web web/dist-static \\
      --out data/static-site [--bucket <бакет>]

Каждая выгрузка — отдельный каталог static-api/<время>/ (файлы неизменны и кэшируются), страница находит его по
static-api/current.json. При загрузке указатель и index.html идут последними, затем прежние выгрузки удаляются:
снятый с публикации матч пропадает и из бакета. Загрузка — через yc (yc storage s3) с его профилем по умолчанию.
"""

import argparse
import json
import mimetypes
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from aifootball.static_site import build

IMMUTABLE = 'public, max-age=31536000, immutable'


def fetcher(site):
    def fetch(path):
        try:
            with urllib.request.urlopen(f'{site}/api/v1{path}', timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    return fetch


def write(out, web, snapshot, stamp, generated):
    if out.exists():
        raise SystemExit(f'Каталог {out} уже есть')
    shutil.copytree(web, out)
    root = out / 'static-api' / stamp
    for name, body in snapshot.files.items():
        target = root / name.lstrip('/')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    for logo, body in snapshot.logos.items():
        target = out / 'api/v1/public/catalog/team-logos' / logo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    (out / 'static-api' / 'current.json').write_text(
        json.dumps({'root': f'/static-api/{stamp}', 'generated_at': generated}), encoding='utf-8'
    )


# yc угадывает тип файлов как text/plain, а модуль JS с таким типом браузер не исполнит: тип задаётся явно.
TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.ico': 'image/x-icon',
    '.woff2': 'font/woff2',
    '.webmanifest': 'application/manifest+json',
}


def yc(*args):
    subprocess.run(['yc', 'storage', *args], check=True)


def put(path, key, bucket, cache, kind=None):
    kind = kind or TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
    yc('s3', 'cp', '--only-show-errors', '--no-guess-mime-type', str(path), f's3://{bucket}/{key}',
       '--content-type', kind, '--cache-control', cache)  # fmt: skip


def upload(out, bucket, stamp):
    """Загрузка снимка; возвращает удалённые прежние выгрузки."""
    current = f'static-api/{stamp}/'
    # Кадры и JSON публикуются с разными типами и сроками кэширования.
    portraits = out / current / 'portraits'
    if portraits.is_dir():
        yc('s3', 'cp', '--recursive', '--only-show-errors', '--no-guess-mime-type', '--no-follow-symlinks',
           str(portraits), f's3://{bucket}/{current}portraits/', '--content-type', TYPES['.jpg'],
           '--cache-control', 'no-cache')  # fmt: skip
    yc('s3', 'cp', '--recursive', '--only-show-errors', '--no-guess-mime-type', '--no-follow-symlinks',
       '--exclude', 'portraits/*', str(out / current),
       f's3://{bucket}/{current}', '--content-type', TYPES['.json'], '--cache-control', IMMUTABLE)  # fmt: skip
    for path in sorted((out / 'assets').rglob('*')):
        if path.is_file():
            put(path, path.relative_to(out).as_posix(), bucket, IMMUTABLE)
    logos = out / 'api/v1/public/catalog/team-logos'
    for path in sorted(logos.iterdir()) if logos.exists() else []:
        put(path, path.relative_to(out).as_posix(), bucket, 'public, max-age=86400', 'image/png')
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != 'index.html':
            put(path, path.name, bucket, 'no-cache')
    # Указатель и страница — последними: до этого зрители видят прежний снимок целиком.
    put(out / 'index.html', 'index.html', bucket, 'no-cache')
    put(out / 'static-api/current.json', 'static-api/current.json', bucket, 'no-cache')
    listing = subprocess.run(
        [
            'yc',
            'storage',
            's3api',
            'list-objects',
            '--bucket',
            bucket,
            '--prefix',
            'static-api/',
            '--delimiter',
            '/',
            '--format',
            'json',
        ],  # fmt: skip
        check=True,
        capture_output=True,
        text=True,
    )
    prefixes = [p['prefix'] for p in json.loads(listing.stdout).get('common_prefixes') or []]
    if current not in prefixes:
        raise SystemExit(f'В бакете не видно {current}: прежние выгрузки не удаляю')
    old = [p for p in prefixes if p != current]
    for prefix in old:
        yc('s3', 'rm', '--recursive', '--only-show-errors', f's3://{bucket}/{prefix}')
    return old


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--site', default='http://127.0.0.1:8000', help='адрес работающего сайта')
    p.add_argument('--web', type=Path, required=True, help='сборка npm run build:static')
    p.add_argument('--out', type=Path, required=True, help='каталог для выгрузок; снимок ляжет в <out>/<время>')
    p.add_argument('--bucket', help='бакет Object Storage с хостингом сайта')
    p.add_argument('--video-manifest', type=Path, help='Локальный список проверенных пакетов для расчёта по видео')
    args = p.parse_args()
    if not (args.web / 'index.html').is_file():
        raise SystemExit(f'Нет сборки в {args.web}: выполните npm --prefix web run build:static')
    now = datetime.now(UTC)
    stamp, generated = now.strftime('%Y%m%d-%H%M%S'), now.isoformat()
    fetch = fetcher(args.site.rstrip('/'))
    snapshot = build(fetch, lambda logo: fetch(f'/public/catalog/team-logos/{logo}'))
    out = args.out / stamp
    write(out, args.web, snapshot, stamp, generated)
    if args.video_manifest:
        from scripts.watch_video import add_video_results

        ids = add_video_results(out, args.video_manifest)
        print(f'Дополнено статистикой по видео матчей {len(ids)}')
    errors = sum(1 for body in snapshot.files.values() if body.startswith(b'{"__static_error"'))
    size = sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
    print(
        f'Снимок {out}: {len(snapshot.files)} базовых файлов данных ({errors} — ответы с ошибкой, как у сервера), '
        f'{len(snapshot.logos)} логотипов, всего {size / 1024 / 1024:.1f} МБ, запросов {snapshot.requests}'
    )
    if args.bucket:
        removed = upload(out, args.bucket, stamp)
        print(f'Загружено в бакет {args.bucket}; удалены прежние выгрузки: {", ".join(removed) or "нет"}')


if __name__ == '__main__':
    sys.exit(main())
