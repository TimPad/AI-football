"""Проверки публикации на синтетическом снимке, без доступа к облаку."""

import json
from urllib.error import HTTPError

import pytest
from scripts import deploy_viewer as deploy

MID = '00000000-0000-4000-8000-000000000001'
OTHER = '00000000-0000-4000-8000-000000000002'
ROOT = 'static-api/20260101-120000'
PACK = 'replays-0123456789abcdef0123'
PAGE = f'watch/matches/{MID}'
ASSET = 'assets/viewer/index-hash.js'
SCENE = f'assets/{PACK}/{MID}/1.json'
STATS = f'{ROOT}/public/matches/{MID}/analysis/index.json'
DETAIL = f'{ROOT}/public/matches/{MID}/index.json'


def encoded(data):
    return json.dumps(data).encode()


@pytest.fixture
def storage(monkeypatch):
    objects = {
        deploy.CURRENT: encoded({'root': f'/{ROOT}', 'video_matches': [MID]}),
        deploy.PACK: encoded(
            {'name': PACK, 'matches': {MID: {'protocol': 'v1', 'starts': [0], 'events': {'goal': [1]}}}}
        ),
        f'{ROOT}/matches.json': encoded([{'id': MID}, {'id': OTHER}]),
        f'{ROOT}/tournaments.json': b'[]',
        DETAIL: encoded({'id': MID, 'public_protocol_id': 'v1', 'status': 'ended'}),
        STATS: b'stats',
        SCENE: b'scene',
        f'assets/{PACK}/engine.js': b'engine',
        PAGE: b'old match',
        f'watch/matches/{OTHER}': b'other',
        'index.html': b'old home',
    }
    writes = []

    def read(key, *, head=False):
        data = objects[key]
        return b'' if head else data, data.hex()

    def put(iam, key, data, etag=None):
        if key in objects and objects[key].hex() != etag:
            raise HTTPError('test', 412, 'precondition failed', {}, None)
        writes.append(key)
        objects[key] = data

    monkeypatch.setattr(deploy, 'read', read)
    monkeypatch.setattr(deploy, 'put', put)
    monkeypatch.setattr(deploy, 'token', lambda: 'test')
    monkeypatch.setattr(deploy, 'still_main', lambda: True)
    return objects, writes


def test_publish_preserves_data_and_all_match_links(storage):
    objects, writes = storage
    files = deploy.data_files()
    pages = deploy.check_data(files)
    before = objects.copy()
    assert pages == [PAGE, f'watch/matches/{OTHER}', 'index.html']
    for _ in range(2):
        deploy.publish(files, pages, b'new', {ASSET: b'js'})
    assert writes == [ASSET, *pages]
    assert objects == {**before, ASSET: b'js', **dict.fromkeys(pages, b'new')}


@pytest.mark.parametrize('key', [deploy.PACK, SCENE, STATS, f'assets/{PACK}/engine.js'])
def test_missing_data_blocks_publication(storage, key):
    objects, writes = storage
    del objects[key]
    with pytest.raises(KeyError):
        deploy.check_data(deploy.data_files())
    assert not writes


def test_protocol_change_blocks_publication(storage):
    objects, _ = storage
    objects[DETAIL] = encoded({'id': MID, 'public_protocol_id': 'v2', 'status': 'ended'})
    with pytest.raises(ValueError, match='протокол'):
        deploy.check_data(deploy.data_files())


@pytest.mark.parametrize(
    'key', [deploy.CURRENT, deploy.PACK, SCENE, STATS, 'assets/viewer/../engine.js', 'watch/matches/index.html']
)
def test_write_allowlist(key):
    with pytest.raises(ValueError, match='путь'):
        deploy.put('test', key, b'data')


def test_skip_outdated_commit(storage, monkeypatch):
    _, writes = storage
    monkeypatch.setattr(deploy, 'still_main', lambda: False)
    deploy.publish(deploy.data_files(), [PAGE], b'new', {ASSET: b'js'})
    assert not writes


@pytest.mark.parametrize('key', [deploy.CURRENT, deploy.PACK, ASSET])
def test_changed_snapshot_or_asset_collision_keeps_old_pages(storage, key):
    objects, writes = storage
    files = deploy.data_files()
    objects[key] = b'changed'
    with pytest.raises(RuntimeError):
        deploy.publish(files, [PAGE, 'index.html'], b'new', {ASSET: b'js'})
    assert PAGE not in writes and 'index.html' not in writes
    assert objects[key] == b'changed'


def test_rollback_after_lost_response(storage, monkeypatch):
    objects, writes = storage
    before = objects.copy()
    put = deploy.put

    def fail(iam, key, data, etag):
        put(iam, key, data, etag)
        if key == 'index.html' and data == b'new':
            raise TimeoutError

    monkeypatch.setattr(deploy, 'put', fail)
    with pytest.raises(TimeoutError):
        deploy.publish(deploy.data_files(), [PAGE, 'index.html'], b'new', {})
    assert writes == [PAGE, 'index.html', 'index.html', PAGE]
    assert objects == before


def test_rollback_does_not_overwrite_parallel_publication(storage, monkeypatch):
    objects, _ = storage
    put = deploy.put

    def update(iam, key, data, etag):
        if key == 'index.html':
            objects[key] = b'manual'
        put(iam, key, data, etag)

    monkeypatch.setattr(deploy, 'put', update)
    with pytest.raises(HTTPError):
        deploy.publish(deploy.data_files(), [PAGE, 'index.html'], b'new', {})
    assert objects[PAGE] == b'old match'
    assert objects['index.html'] == b'manual'


def test_build_without_replays_is_rejected(monkeypatch, tmp_path):
    assets = tmp_path / deploy.ASSETS
    assets.mkdir(parents=True)
    (tmp_path / 'index.html').write_bytes(f'<script src="/{ASSET}"></script>'.encode())
    (tmp_path / ASSET).write_bytes(b'no replays')
    monkeypatch.setattr(deploy, 'DIST', tmp_path)
    monkeypatch.setattr(deploy.subprocess, 'run', lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match='манифест'):
        deploy.build(b'{"name":"demo"}')
