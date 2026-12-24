import json
from uuid import UUID, uuid4

import pytest
from scripts.prepare_consensus_review import install, side_rows
from sqlalchemy.orm import Session

from aifootball.service.analysis.consensus_review import ConsensusReport, ConsensusRow, assignments, folder, source
from aifootball.service.analysis.models import AnalysisRun

from .test_analysis_assignments import import_run, save_assignments
from .test_analysis_jobs import analytics_match, grant  # noqa: F401


def test_v30_review_preserves_assignments_and_previous_verdicts(admin_client, analytics_match, service_settings):
    c = admin_client
    run = import_run(c, analytics_match)
    mid, rid = UUID(analytics_match['id']), UUID(run['id'])
    root = service_settings.attachment_root
    base = f'/api/v1/matches/{mid}/analysis/runs/{rid}'
    url = base + '/identity-v30'
    original = c.get(base).json()
    assert c.get(url).json() is None
    old = root / 'contacts-v26' / str(mid) / str(rid) / 'verdicts.json'
    old.parent.mkdir(parents=True)
    old.write_bytes(b'{"revision":7}')
    with Session(c.app.state.engine) as db:
        item = db.get(AnalysisRun, rid)
        row = ConsensusRow(
            track_id=1,
            team='A',
            kind='free',
            label='Visual profile',
            player_id=None,
            current=None,
            examples=(2, 3, 4),
            votes=3,
            tested=4,
            alternatives=0,
            overlap=False,
        )
        report = ConsensusReport(source=source(item, assignments(db, rid)), trials=4, rows=[row])
        install(root, db, mid, rid, report)
    view = c.get(url)
    assert 'no-store' in view.headers['Cache-Control']
    assert view.json()['decisions'] == {}
    assert c.get(url.replace(str(mid), str(uuid4()))).json() is None
    body = dict(fingerprint=view.json()['fingerprint'], revision=0, verdict='correct')
    assert c.put(url + '/1', json=body, headers={'X-CSRF-Token': 'bad'}).status_code == 403
    assert c.put(url + '/2', json=body).status_code == 404
    assert c.put(url + '/1', json=body | {'verdict': 'apply'}).status_code == 422
    assert c.put(url + '/1', json=body | {'fingerprint': 'unknown'}).status_code == 409
    for _ in range(2):
        assert c.put(url + '/1', json=body).json() == dict(revision=1, decisions={'1': 'correct'})
    assert c.put(url + '/1', json=body | {'verdict': 'wrong'}).status_code == 409
    assert c.put(url + '/1', json=body | {'verdict': 'unsure', 'revision': 1}).json()['revision'] == 2
    assert c.get(url).json()['decisions'] == {'1': 'unsure'}
    with Session(c.app.state.engine) as db:
        install(root, db, mid, rid, report)
        with pytest.raises(FileExistsError):
            install(root, db, mid, rid, report.model_copy(update={'trials': 10}))
    assert c.put(url + '/1', json=body | {'revision': 2, 'verdict': None}).json() == dict(revision=3, decisions={})
    path = folder(root, mid, rid) / 'verdicts.json'
    previous = path.read_bytes()
    assert [row['verdict'] for row in json.loads(previous)['history']] == ['correct', 'unsure', None]
    assert c.get(base).json() == original
    assert save_assignments(c, analytics_match, run).status_code == 200
    assert c.get(url).status_code == 409
    assert c.put(url + '/1', json=body).status_code == 409
    assert path.read_bytes() == previous and old.read_bytes() == b'{"revision":7}'


def test_summary_distinguishes_alternatives_and_ignores_exclusions_and_visible_examples():
    a, b = str(uuid4()), str(uuid4())
    refs = {a: [1, 2, 3], b: [4, 5, 6]}
    tracks = {i: dict(team='A', intervals=[[i, i + 1]]) for i in range(1, 11)}
    tracks[9]['intervals'] = tracks[1]['intervals']
    owners = {i: o for o, ids in refs.items() for i in ids} | {7: None, 8: a, 10: b}

    def trial(pred, examples=None):
        return {'v30': {'examples': examples or refs, 'predictions': pred}}

    data = [trial({'7': a, '8': a, '9': a, '10': b}), trial({'8': b, '9': a}), trial({'9': b}, {**refs, a: [1, 2, 8]})]
    players = {a: 'First', b: 'Second'}
    alt, new, same = list(side_rows(tracks, owners, players, {}, data))
    assert (alt.track_id, alt.kind, alt.votes, alt.tested, alt.alternatives) == (8, 'different', 1, 2, 1)
    assert alt.current == 'First' and alt.label == 'Second'
    assert new.kind == 'free' and new.overlap and new.votes == 2
    assert same.kind == 'same' and same.label == 'Second'
    with pytest.raises(ValueError):
        list(side_rows(tracks, owners, players, {}, [trial({'1': a})]))
    visual = list(side_rows(tracks, owners, {}, {a: 'Blue', b: 'White'}, data))
    assert len(visual) == 1 and visual[0].track_id == 9 and visual[0].player_id is None and visual[0].label == 'Blue'
