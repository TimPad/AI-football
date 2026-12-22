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
