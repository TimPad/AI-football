"""Loopback-only pass and shot annotation tool. See docs/pass-marker.md."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import polars as pl

from aifootball import schemas

STATIC = Path(__file__).resolve().parents[3] / 'web/pass-marker'
HSE = STATIC.parent / 'src/vendor/hse'
ASSETS = {
    '/': (STATIC / 'index.html', 'text/html; charset=utf-8'),
    '/marker.css': (STATIC / 'marker.css', 'text/css'),
    '/marker.js': (STATIC / 'marker.js', 'text/javascript'),
    '/hse/hse-tokens.css': (HSE / 'hse-tokens.css', 'text/css'),
    '/hse/fonts.css': (HSE / 'fonts.css', 'text/css'),
    '/favicon.svg': (STATIC.parent / 'favicon.svg', 'image/svg+xml'),
    **{
        f'/hse/HSESans-{weight}.woff2': (HSE / f'HSESans-{weight}.woff2', 'font/woff2')
        for weight in ('Regular', 'SemiBold', 'Bold')
    },
}


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def probe(video):
    """MP4/H.264 has one access unit per packet. Sort by presentation, never decode order."""
    output = subprocess.check_output(
        [
            'ffprobe',
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-show_packets',
            '-show_entries',
            'packet=pts_time,flags',
            '-of',
            'csv=p=0',
            str(video),
        ],
        text=True,
    )
    stamps = []
    for row in output.splitlines():
        if not row.strip():
            continue
        timestamp, flags, *_ = row.split(',')
        if 'D' not in flags:
            stamps.append(round(float(timestamp) * 1_000_000))
    stamps.sort()
    if not stamps or stamps[0] < 0 or len(set(stamps)) != len(stamps):
        raise ValueError(f'Некорректные временные метки {video.name}')
    return stamps


@dataclass
class Recording:
    id: str
    title: str
    video: Path
    sha: str
    pts: list[int]
    directory: Path
    stamp: tuple[int, int]
    halves: tuple[float, ...] = ()

    @property
    def path(self):
        return self.directory / 'events.json'

    def unchanged(self):
        stat = self.video.stat()
        return (stat.st_size, stat.st_mtime_ns) == self.stamp


def recording(item, output):
    uid = str(UUID(item['id']))
    video = Path(item['video']).expanduser().resolve(strict=True)
    stat = video.stat()
    if video.suffix.lower() != '.mp4':
        raise ValueError('Нужен файл MP4')
    stamp = (stat.st_size, stat.st_mtime_ns)
    cache = output / uid / 'timeline-v1.json'
    cached = json.loads(cache.read_bytes()) if cache.exists() else {}
    if cached.get('video') == str(video) and cached.get('stamp') == list(stamp):
        sha = cached['sha256']
        pts = cached['pts']
    else:
        with video.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        pts = probe(video)
        atomic(cache, encode(dict(video=str(video), stamp=stamp, sha256=sha, pts=pts)))
    if item.get('sha256', sha) != sha:
        raise ValueError(f'Исходный файл изменился {video.name}')
    rec = Recording(uid, item['title'], video, sha, pts, output / uid / sha, stamp, tuple(item.get('halves', ())))
    if not rec.unchanged():
        raise ValueError('Видео изменилось при построении индекса')
    return rec


def state(rec):
    if rec.path.exists():
        saved = json.loads(rec.path.read_bytes())
        if saved['match_id'] != rec.id or saved['sha256'] != rec.sha:
            raise ValueError('Источник не совпадает')
        return saved
    return dict(match_id=rec.id, title=rec.title, sha256=rec.sha, revision=0, events=[])


class Conflict(Exception):
    pass


def update(rec, body):
    """Compare revisions under the server lock. Replaying a lost response is safe."""
    if not isinstance(body, dict) or body.get('sha256') != rec.sha or not rec.unchanged():
        raise Conflict
    if type(body.get('revision')) is not int or not isinstance(body.get('events'), list):
        raise ValueError
    found = {}
    for row in body['events']:
        if not isinstance(row, dict):
            raise ValueError
        i = row.get('frame_id')
        event = row.get('event')
        if type(i) is not int or i in found or not 0 <= i < len(rec.pts) or event not in ('pass', 'shot'):
            raise ValueError
        found[i] = event
    events = [dict(frame_id=i, ts=rec.pts[i] / 1e6, event=found[i]) for i in sorted(found)]
    old = state(rec)
    if old['events'] == events:
        return old['revision']
    if old['revision'] != body['revision']:
        raise Conflict
    new = dict(old, revision=old['revision'] + 1, events=events)
    if old['revision']:
        atomic(rec.directory / 'previous.json', encode(old))
    atomic(rec.path, encode(new))
    return new['revision']


def parquet(rec):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'events.parquet'
        schemas.write(pl.DataFrame(state(rec)['events'], schema=schemas.TOUCHES), path, 'touches')
        return path.read_bytes()


def bounds(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()):
        raise ValueError
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(int(last), size - 1) if first and last else size - 1
    if not 0 <= start <= end < size:
        raise ValueError
    return start, end


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, records, port):
        self.items = {v.id: v for v in records}
        if not self.items or len(self.items) != len(records):
            raise ValueError('Проверьте список матчей')
        self.lock = threading.Lock()
        super().__init__(('127.0.0.1', port), Handler)
        self.host = f'127.0.0.1:{self.server_port}'


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        super().end_headers()

    def send(self, data, kind='application/json', code=200, filename=None):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def serve_video(self, rec):
        size = rec.stamp[0]
        request = self.headers.get('Range')
        try:
            start, end = bounds(request, size)
        except ValueError:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.end_headers()
            return
        self.send_response(206 if request else 200)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Length', str(end - start + 1))
        if request:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        if self.command == 'HEAD':
            return
        with rec.video.open('rb') as f:
            f.seek(start)
            while start <= end:
                block = f.read(min(256 * 1024, end - start + 1))
                if not block:
                    break
                self.wfile.write(block)
                start += len(block)

    def route(self):
        if (
            self.headers.get('Host') != self.server.host
            or self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site')
            and self.headers.get('Sec-Fetch-Mode') != 'navigate'
        ):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if self.command != 'POST':
            if path in ASSETS:
                asset, mime = ASSETS[path]
                return self.send(asset.read_bytes(), mime)
            if path == '/api/matches':
                return self.send(
                    encode([dict(id=r.id, title=r.title, halves=r.halves) for r in self.server.items.values()])
                )
        match = re.fullmatch('/api/([a-f0-9-]+)/([a-z.]+)', path)
        if not match or (rec := self.server.items.get(match[1])) is None:
            return self.send_error(404)
        key = match[2]
        if not rec.unchanged():
            return self.send_error(409)
        if self.command == 'POST':
            if (
                self.headers.get('Origin') != 'http://' + self.server.host
                or key != 'events'
                or self.headers.get_content_type() != 'application/json'
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4_000_000:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size))
                with self.server.lock:
                    rev = update(rec, body)
                return self.send(encode(dict(revision=rev)))
            except Conflict:
                return self.send_error(409)
            except ValueError:
                return self.send_error(400)
        if key == 'video':
            return self.serve_video(rec)
        if key == 'timeline':
            return self.send(encode(rec.pts))
        if key == 'events':
            return self.send(encode(state(rec)))
        if key == 'events.parquet':
            return self.send(parquet(rec), 'application/octet-stream', filename=f'{rec.id}-events.parquet')
        return self.send_error(404)

    def handle_request_safely(self):
        try:
            return self.route()
        except (BrokenPipeError, ConnectionResetError):
            return None
        except OSError:
            return self.send_error(500)

    do_GET = do_POST = do_HEAD = handle_request_safely


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/gt/pass-marker'))
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    records = [recording(i, args.output) for i in json.loads(args.manifest.read_bytes())]
    with Server(records, args.port) as httpd:
        url = 'http://' + httpd.host + '/'
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        httpd.serve_forever()


if __name__ == '__main__':
    main()
