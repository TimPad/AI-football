import json
from hashlib import sha256
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import pytest
from sqlalchemy.orm import Session

from aifootball.service.auth.models import Admin

from .test_halls import camera_body, create_hall


def grant(client, enabled=True):
    with Session(client.app.state.engine) as db:
        admin = db.query(Admin).filter_by(login='admin').one()
        admin.can_manage_analytics = enabled
        db.commit()


@pytest.fixture
def analytics_match(admin_client, match_factory):
    grant(admin_client)
    hall = create_hall(admin_client)
    r = admin_client.post(f'/api/v1/halls/{hall["id"]}/camera-profiles', json=camera_body(hall))
    assert r.status_code == 201, r.text
    return match_factory(hall_id=hall['id'], camera_profile_id=r.json()['id'])


def new_job(client, match):
    response = client.post(f'/api/v1/matches/{match["id"]}/analysis/jobs', json={'request_id': str(uuid4())})
    assert response.status_code == 200, response.text
    return response.json()


def test_ordinary_admin_has_no_analytics_permission(admin_client, match_factory):
    assert admin_client.get('/api/v1/auth/me').json()['can_manage_analytics'] is False
    match = match_factory()
    response = admin_client.post(f'/api/v1/matches/{match["id"]}/analysis/jobs', json={'request_id': str(uuid4())})
    assert response.status_code == 403


def test_job_context_export_and_retry(admin_client, analytics_match):
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/jobs'
    body = {'request_id': str(uuid4())}
    first = admin_client.post(path, json=body)
    assert first.status_code == 200, first.text
    job = first.json()
    assert job['match_id'] == analytics_match['id']
    assert len(job['context']['rosters']) == 4
    assert job['context']['pitch'] == {'length_m': 41, 'width_m': 15.5}
    assert admin_client.post(path, json=body).json() == job
    archive = admin_client.get(path + f'/{job["id"]}/package')
    assert archive.status_code == 200, archive.text
    with ZipFile(BytesIO(archive.content)) as zipped:
        contract = json.loads(zipped.read('job.json'))
        assert contract['contract_version'] == '1'
        assert contract['job_id'] == job['id']
        assert contract['context_hash'] == job['context_hash']
        assert 'homography.json' in zipped.namelist()
        assert 'match.mp4' not in zipped.namelist()


def test_context_ignores_schedule_but_tracks_lineup(admin_client, analytics_match, send_command):
    job = new_job(admin_client, analytics_match)
    changed = send_command(analytics_match, 'update_match', {'scheduled_at': '2026-10-21T18:00:00+03:00'})
    assert changed.status_code == 200, changed.text
    other = new_job(admin_client, changed.json())
    assert other['context_hash'] == job['context_hash']
    from aifootball.service.matches.models import LineupMember

    with Session(admin_client.app.state.engine) as db:
        member = db.query(LineupMember).filter_by(match_id=analytics_match['id']).first()
        member.shirt_number = '99'
        db.commit()
    assert new_job(admin_client, changed.json())['context_hash'] != job['context_hash']


def test_missing_camera_and_revoked_capability(admin_client, analytics_match, match_factory):
    no_camera = match_factory()
    path = f'/api/v1/matches/{no_camera["id"]}/analysis/jobs'
    assert admin_client.post(path, json={'request_id': str(uuid4())}).status_code == 422
    grant(admin_client, False)
    assert admin_client.get('/api/v1/auth/me').json()['can_manage_analytics'] is False
    assert admin_client.post(path, json={'request_id': str(uuid4())}).status_code == 403


def test_significant_context_hash():
    from aifootball.service.analysis.context import context_hash

    context = {'pitch': {'length_m': 40, 'width_m': 20}, 'rosters': []}
    assert context_hash(context) == context_hash(dict(context))
    assert context_hash(context) != context_hash({**context, 'rosters': [{'player_id': 'p1'}]})


def test_video_upload_queues_one_job_and_imports_result(admin_client, analytics_match, monkeypatch):
    from test_analysis_exchange import result_zip

    settings = admin_client.app.state.settings
    monkeypatch.setattr(settings, 'analysis_video_enabled', True)
    mid = analytics_match['id']
    base = f'/api/v1/matches/{mid}/analysis'
    headers = {'X-Request-ID': str(uuid4())}

    def upload(video=b'\x00\x00\x00\x18ftyp synthetic recording'):
        return admin_client.post(base + '/videos', files={'file': ('game.mp4', video, 'video/mp4')}, headers=headers)

    response = upload()
    assert response.status_code == 202, response.text
    task = response.json()
    assert task['status'] == 'queued'
    assert upload().json() == task
    assert upload(b'\x00\x00\x00\x18ftyp different recording').status_code == 409

    from aifootball.service.analysis.video import cleanup_finished_videos, process_next_video

    def process(job, video, output):
        assert video.read_bytes() == b'\x00\x00\x00\x18ftyp synthetic recording'
        with ZipFile(job) as archive:
            contract = json.loads(archive.read('job.json'))
        coordinates = output.parent / 'processor/artifacts/tracks.parquet'
        coordinates.parent.mkdir(parents=True)
        coordinates.write_bytes(b'synthetic coordinates')
        fingerprint = sha256(video.read_bytes()).hexdigest()
        output.write_bytes(
            result_zip(
                {**contract, 'id': contract['job_id']},
                mutate=lambda m, r, t, c: m['source_video'].update(sha256=fingerprint),
            )
        )

    assert process_next_video(admin_client.app.state.engine, settings, process)
    status = admin_client.get(base + '/videos').json()['task']
    assert status['status'] == 'ready', status
    overview = admin_client.get(base).json()
    assert len(overview['jobs']) == len(overview['runs']) == 1
    assert overview['runs'][0]['id'] == status['run_id']
    saved_video = admin_client.get(base + f'/runs/{status["run_id"]}/source-video')
    assert saved_video.content == b'\x00\x00\x00\x18ftyp synthetic recording'
    spool = settings.attachment_root / 'video-queue'
    assert not list(spool.glob('*/recording.*'))
    # Emulate a worker exit after committing the completed job but before unlinking its MP4.
    leftover = spool / task['id']
    leftover.mkdir()
    (leftover / 'recording.mp4').write_bytes(b'incomplete cleanup')
    cleanup_finished_videos(admin_client.app.state.engine, settings)
    assert not leftover.exists()
