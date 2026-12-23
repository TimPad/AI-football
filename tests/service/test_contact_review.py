from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from aifootball.service.analysis.contact_review import ContactEpisode, ContactReport, fingerprint, folder
from aifootball.service.analysis.models import AnalysisRun

from .test_analysis_assignments import import_run
from .test_analysis_jobs import analytics_match, grant  # noqa: F401


def test_v20_review_is_scoped_private_and_independent(admin_client, analytics_match, service_settings):
    c = admin_client
    run = import_run(c, analytics_match)
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    url = base + '/contacts-v20'
    assert c.get(url).json() is None
    original = c.get(base).json()
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, UUID(run['id']))
        path = folder(service_settings.attachment_root, item.match_id, item.id)
        fp = fingerprint(item)
    path.mkdir(parents=True)
    episode = ContactEpisode(
        key='200-1',
        team='A',
        at=8,
        source=1,
        candidate=2,
        source_review=1,
        candidate_review=3,
        kind='short',
        support=[203, 204],
        focus=3.1,
        fps=25,
    )
    report = ContactReport(fingerprint=fp, windows={'A': 2, 'B': 0}, protected=1, episodes=[episode])
    (path / 'report.json').write_text(report.model_dump_json())
    (path / '200-1.mp4').write_bytes(b'synthetic')
    key = url + '/200-1'
    body = {'verdict': 'correct', 'revision': 0, 'fingerprint': fp}
    assert c.get(url).json()['decisions'] == {}
    clip = c.get(key + '/clip', headers={'Range': 'bytes=1-3'})
    assert clip.status_code == 206 and clip.content == b'ynt'
    assert 'no-store' in clip.headers['Cache-Control']
    assert c.get(url + '/200-3/clip').status_code == 404
    assert c.put(url + '/200-3', json=body).status_code == 404
    assert c.put(key, json=body, headers={'X-CSRF-Token': 'bad'}).status_code == 403
    assert c.put(key, json=body | {'verdict': 'apply'}).status_code == 422
    first = c.put(key, json=body)
    assert first.status_code == 200, first.text
    assert first.json()['decisions'] == {'200-1': 'correct'}
    assert c.put(key, json=body).json()['revision'] == 1
    assert c.put(key, json=body | {'verdict': 'wrong'}).status_code == 409
    assert c.get(url).json()['decisions'] == {'200-1': 'correct'}
    assert c.put(key, json=body | {'verdict': None, 'revision': 1}).json()['decisions'] == {}
    assert c.get(base).json() == original
    assert c.get(url.replace(analytics_match['id'], str(uuid4()))).json() is None
    grant(c, False)
    assert c.get(url).status_code == c.get(key + '/clip').status_code == c.put(key, json=body).status_code == 403
    grant(c)
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, UUID(run['id']))
        item.tracks = {**item.tracks, 'manual_splits': [{'track_id': 1, 'at_s': 1}]}
        db.commit()
    assert c.get(url).status_code == c.get(key + '/clip').status_code == c.put(key, json=body).status_code == 409


def test_v21_inherits_votes_once_and_writes_only_its_own_review(admin_client, analytics_match, service_settings):
    import pytest
    from scripts.prepare_contact_review_v21 import install

    c = admin_client
    run = import_run(c, analytics_match)
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    original = c.get(base).json()
    a, b = base + '/contacts-v20', base + '/contacts-v21'
    key = '200-1'
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, UUID(run['id']))
        old = folder(service_settings.attachment_root, item.match_id, item.id)
        dest = folder(service_settings.attachment_root, item.match_id, item.id, 'v21')
        stage = dest.parent / 'staging'
        one = ContactEpisode(
            key=key,
            team='A',
            at=8,
            source=1,
            candidate=2,
            source_review=1,
            candidate_review=3,
            kind='short',
            support=[203, 204],
            focus=3.1,
            fps=25,
        )
        two = one.model_copy(update={'team': 'B', 'key': '300-1', 'kind': 'outage', 'support': [325, 326]})
        for path, version, episodes in [(old, 'v20', [one]), (stage, 'v21', [one, two])]:
            path.mkdir(parents=True)
            data = ContactReport(
                fingerprint=fingerprint(item, version), windows={'A': 2, 'B': 0}, protected=1, episodes=episodes
            )
            (path / 'report.json').write_text(data.model_dump_json())
            for episode in episodes:
                (path / f'{episode.key}.mp4').write_bytes(b'synthetic')
        assert c.get(b).json() is None
        vote = dict(revision=0, verdict='unsure', fingerprint=fingerprint(item))
        assert c.put(f'{a}/{key}', json=vote).status_code == 200
        saved = (old / 'verdicts.json').read_bytes()
        install(item, old, stage, dest)
        assert (dest / 'verdicts.json').read_bytes() == saved
        with pytest.raises(FileExistsError):
            install(item, old, stage, dest)
    report = c.get(b).json()
    assert report['decisions'] == {key: 'unsure'} and report['revision'] == 1
    assert len(report['episodes']) == 2 and report['fingerprint'] != vote['fingerprint']
    assert c.get(b + '/300-1/clip', headers={'Range': 'bytes=1-3'}).content == b'ynt'
    assert c.get(a + '/300-1/clip').status_code == 404
    assert c.put(f'{b}/{key}', json=vote | dict(revision=1)).status_code == 409
    updated = dict(revision=1, verdict='correct', fingerprint=report['fingerprint'])
    assert c.put(b + '/300-1', json=updated).json()['decisions'] == {key: 'unsure', '300-1': 'correct'}
    assert c.put(b + '/300-1', json=updated).json()['revision'] == 2
    assert c.put(f'{b}/{key}', json=updated).status_code == 409
    assert c.put(f'{b}/{key}', json=updated | dict(revision=2, verdict=None)).json()['decisions'] == {
        '300-1': 'correct'
    }
    assert c.get(a).json()['decisions'] == {key: 'unsure'}
    assert (old / 'verdicts.json').read_bytes() == saved
    assert c.get(base).json() == original
    grant(c, False)
    assert (
        c.get(b).status_code
        == c.get(b + '/300-1/clip').status_code
        == c.put(b + '/300-1', json=updated).status_code
        == 403
    )


def test_v26_separate_votes_and_stale_links(admin_client, analytics_match, service_settings):
    import pytest
    from scripts.prepare_link_review_v26 import install

    c = admin_client
    run = import_run(c, analytics_match)
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    data = c.get(base).json()
    url = base + '/contacts-v26'
    assert c.get(url).json() is None
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, UUID(run['id']))
        dest = folder(service_settings.attachment_root, item.match_id, item.id, 'v26')
        stage = dest.parent / 'staging'
        stage.mkdir(parents=True)
        episode = ContactEpisode(
            key='1-3',
            team='B',
            at=5,
            source=1,
            candidate=2,
            source_review=1,
            candidate_review=3,
            kind='edge',
            support=[],
            focus=1.6,
            resume=2.4,
            fps=25,
        )
        fp = fingerprint(item, 'v26')
        report = ContactReport(fingerprint=fp, windows={'A': 0, 'B': 3}, protected=1, episodes=[episode])
        (stage / 'report.json').write_text(report.model_dump_json())
        with pytest.raises(ValueError, match='Missing review'):
            install(item, stage, dest)
        (stage / '1-3.mp4').write_bytes(b'synthetic')
        (stage / 'verdicts.json').write_text('{"items": {}, "revision": 0}')
        with pytest.raises(ValueError, match='seed'):
            install(item, stage, dest)
        (stage / 'verdicts.json').unlink()
        old = folder(service_settings.attachment_root, item.match_id, item.id, 'v21')
        old.mkdir(parents=True)
        prev = fingerprint(item, 'v21')
        (old / 'report.json').write_text(report.model_copy(update={'fingerprint': prev}).model_dump_json())
        saved = b'{"revision":7,"items":{"1-3":{"verdict":"wrong","actor":"test","at":"then"}}}'
        (old / 'verdicts.json').write_bytes(saved)
        install(item, stage, dest)
        with pytest.raises(FileExistsError):
            install(item, stage, dest)
    assert c.get(url).json()['decisions'] == {}
    assert c.get(url).json()['episodes'][0]['resume'] == 2.4
    key = url + '/1-3'
    assert c.get(key + '/clip', headers={'Range': 'bytes=1-3'}).content == b'ynt'
    body = {'revision': 0, 'verdict': 'correct', 'fingerprint': fp}
    assert c.put(key, json=body | {'fingerprint': prev}).status_code == 409
    assert c.put(key, json=body).json()['decisions'] == {'1-3': 'correct'}
    assert c.put(key, json=body).json()['revision'] == 1
    assert c.put(key, json=body | {'verdict': 'wrong'}).status_code == 409
    assert c.put(key, json=body | {'verdict': None, 'revision': 1}).json()['decisions'] == {}
    assert (old / 'verdicts.json').read_bytes() == saved
    assert c.get(base).json() == data
    grant(c, False)
    assert c.get(url).status_code == c.get(key + '/clip').status_code == c.put(key, json=body).status_code == 403
    grant(c)
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, UUID(run['id']))
        item.tracks = {**item.tracks, 'manual_splits': [{'track_id': 1, 'at_s': 1}]}
        db.commit()
    assert c.get(url).status_code == c.get(key + '/clip').status_code == c.put(key, json=body).status_code == 409
