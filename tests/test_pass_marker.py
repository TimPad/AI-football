"""Synthetic timestamps and local-only HTTP. Never use organizer sessions or media."""

import json
from http.client import HTTPConnection
from threading import Thread
from uuid import uuid4

import pytest

from aifootball import schemas
from aifootball.tools import pass_marker as marker


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / 'test.mp4'
    path.write_bytes(b'0123456789')
    return marker.Recording(
        str(uuid4()),
        'Test',
        path,
        'a' * 64,
        [40000, 62667, 82667, 83400],
        tmp_path / 'labels',
        (10, path.stat().st_mtime_ns),
    )


def save(rec, rev, *events):
    return marker.update(
        rec, dict(sha256=rec.sha, revision=rev, events=[dict(frame_id=i, ts=-99, event=k) for i, k in events])
    )


def test_order_excludes_edit_list_preroll(monkeypatch):
    monkeypatch.setattr(
        marker.subprocess, 'check_output', lambda *_a, **_k: '-0.123,KD_\n0.040,K__\n0.082667,___\n0.062667,___\n'
    )
    assert marker.probe('synthetic') == [40000, 62667, 82667]


def test_uses_actual_time_and_saves_replayable_snapshot(recording, tmp_path):
    r = recording
    assert marker.state(r)['events'] == [] and not r.path.exists()
    assert save(r, 0, (3, 'shot'), (1, 'pass')) == 1
    assert save(r, 0, (1, 'pass'), (3, 'shot')) == 1
    assert marker.state(r)['events'] == [
        dict(frame_id=1, event='pass', ts=0.062667),
        dict(frame_id=3, event='shot', ts=0.0834),
    ]
    path = tmp_path / 'export.parquet'
    path.write_bytes(marker.parquet(r))
    assert schemas.read(path, 'touches').to_dicts() == marker.state(r)['events']
    before = r.path.read_bytes()
    with pytest.raises(marker.Conflict):
        save(r, 0, (0, 'pass'))
    assert r.path.read_bytes() == before
    assert save(r, 1) == 2
    assert (r.directory / 'previous.json').read_bytes() == before
    assert not marker.state(r)['events']


@pytest.mark.parametrize(
    'bad', [[(-1, 'shot')], [(4, 'pass')], [(False, 'pass')], [(1, 'A')], [(1, 'pass'), (1, 'shot')]]
)
def test_bad_event_does_not_replace_labels(recording, bad):
    save(recording, 0, (1, 'pass'))
    old = recording.path.read_bytes()
    with pytest.raises(ValueError):
        save(recording, 1, *bad)
    assert recording.path.read_bytes() == old


def test_video_replacement(recording):
    recording.video.write_bytes(b'new')
    with pytest.raises(marker.Conflict):
        save(recording, 0, (0, 'shot'))


def test_local_server_video_seek_and_isolation(recording):
    with marker.Server([recording], 0) as srv:
        worker = Thread(target=srv.serve_forever, daemon=True)
        worker.start()
        root = f'/api/{recording.id}/'

        def request(method, path, headers=None, data=None):
            client = HTTPConnection(srv.host, timeout=5)
            try:
                client.request(method, path, body=data, headers=headers or {})
                response = client.getresponse()
                return response.status, response.read()
            finally:
                client.close()

        try:
            assert request('GET', root + 'video', {'Range': 'bytes=3-5'}) == (206, b'345')
            assert request('GET', root + 'video', {'Range': 'bytes=-2'}) == (206, b'89')
            assert request('GET', root + 'video', {'Range': 'bytes=9-'}) == (206, b'9')
            assert request('GET', root + 'video', {'Range': 'bytes=11-'})[0] == 416
            assert request('GET', root + '../test.mp4')[0] == 404
            assert request('GET', root + 'events', {'Host': 'other.test'})[0] == 403
            data = json.dumps(dict(revision=0, sha256=recording.sha, events=[dict(frame_id=2, event='pass')]))
            headers = {'Content-Type': 'application/json'}
            assert request('POST', root + 'events', headers, data)[0] == 403
            headers['Origin'] = 'http://' + srv.host
            assert request('POST', root + 'events', headers, data) == (200, b'{"revision":1}')
            assert json.loads(request('GET', root + 'events')[1])['events'][0]['ts'] == 0.082667
            status, html = request('GET', '/')
            assert status == 200 and b'href="/favicon.svg"' in html
            assert request('GET', '/favicon.svg')[1].startswith(b'<svg')
            assert b'--hse-color-brand:' in request('GET', '/hse/hse-tokens.css')[1]
            assert request('GET', '/hse/HSESans-Regular.woff2')[1].startswith(b'wOF2')
            assert request('GET', '/hse/../index.html')[0] == 404
        finally:
            srv.shutdown()
            worker.join()
