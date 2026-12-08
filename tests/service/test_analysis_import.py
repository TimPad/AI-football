from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from aifootball.service.analysis.models import AnalysisRun
from test_analysis_exchange import result_zip

from .test_analysis_jobs import analytics_match, grant, new_job  # noqa: F401


def upload(client, match, package, request_id=None):
    return client.post(
        f'/api/v1/matches/{match["id"]}/analysis/imports',
        files={'file': ('result.zip', package, 'application/zip')},
        headers={'X-Request-ID': request_id or str(uuid4())},
    )


def test_private_review_source_serves_matching_bytes_with_ranges(admin_client, analytics_match, tmp_path, monkeypatch):
    from hashlib import sha256

    video = b'synthetic-video-data'
    fingerprint = sha256(video).hexdigest()
    job = new_job(admin_client, analytics_match)
    run = upload(
        admin_client,
        analytics_match,
        result_zip(job, mutate=lambda m, r, t, c: m['source_video'].update(sha256=fingerprint)),
    ).json()
    monkeypatch.setattr(admin_client.app.state.settings, 'analysis_review_video_root', tmp_path, raising=False)
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/source-video'
    (tmp_path / f'{fingerprint}.mp4').write_bytes(b'not the source')
    assert admin_client.get(path).status_code == 404
    (tmp_path / f'{fingerprint}.mp4').write_bytes(video)
    response = admin_client.get(path, headers={'Range': 'bytes=2-6'})
    assert response.status_code == 206
    assert response.content == video[2:7]
    assert response.headers['cache-control'] == 'private, no-store'
    assert admin_client.get(path.replace(analytics_match['id'], str(uuid4()))).status_code == 404
    grant(admin_client, False)
    assert admin_client.get(path).status_code == 403


def test_review_frames_use_video_time_and_track_boxes(admin_client, analytics_match, tmp_path, monkeypatch):
    from hashlib import sha256

    import cv2
    import numpy as np
    import polars as pl

    from aifootball.service.analysis import review_frames
    from aifootball.service.analysis.review_frames import review_folder

    # Стык страниц проверяется на маленькой странице: 30 кадров трека — три страницы по 12.
    monkeypatch.setattr(review_frames, 'PAGE_SIZE', 12)
    video = tmp_path / 'recording.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))
    assert writer.isOpened()
    try:
        for frame in range(36):
            writer.write(np.full((96, 96, 3), frame * 5, dtype=np.uint8))
    finally:
        writer.release()
    fingerprint = sha256(video.read_bytes()).hexdigest()
    video.rename(tmp_path / f'{fingerprint}.mp4')
    settings = admin_client.app.state.settings
    monkeypatch.setattr(settings, 'analysis_review_video_root', tmp_path)
    job = new_job(admin_client, analytics_match)
    imported = upload(
        admin_client,
        analytics_match,
        result_zip(job, mutate=lambda m, r, t, c: m['source_video'].update(sha256=fingerprint)),
    )
    assert imported.is_success, imported.text
    rid = imported.json()['id']
    with Session(admin_client.app.state.engine) as db:
        storage_key = db.scalar(select(AnalysisRun.storage_key).where(AnalysisRun.id == rid))
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{rid}/track-frames/1'
    assert admin_client.get(path).json() is None
    boxes_path = path.replace('/track-frames/', '/track-boxes/')
    assert admin_client.get(boxes_path).json() is None
    folder = review_folder(settings.attachment_root, storage_key)
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            'track_id': [1] * 30,
            'ts': [i / 25 for i in range(30)],
            'x1': [30.0] * 30,
            'y1': [25.0] * 30,
            'x2': [56.0] * 30,
            'y2': [65.0] * 30,
        }
    ).write_parquet(folder / 'tracks.parquet')
    summary = admin_client.get(path)
    assert summary.headers['cache-control'] == 'private, no-store'
    assert [frame['at_s'] for frame in summary.json()['frames']] == [0, 0.52, 1.04, 1.16]
    page = admin_client.get(path, params={'dense': True, 'near_s': 0.52}).json()
    assert page['page'] == 2 and page['pages'] == 3
    assert page['previous']['at_s'] == 0.44
    assert page['frames'][0]['at_s'] == 0.48
    assert all(frame['image'].startswith('data:image/jpeg;base64,') for frame in page['frames'])
    boxes = admin_client.get(boxes_path)
    assert boxes.headers['cache-control'] == 'private, no-store'
    track_data = boxes.json()
    assert track_data['hold_s'] == pytest.approx(0.038)
    assert [box[0] for box in track_data['boxes']] == [i / 25 for i in range(30)]
    assert track_data['boxes'][0][1:] == [0.03, 0.05, 0.056, 0.13]
    assert admin_client.get(path.removesuffix('/1') + '/999').status_code == 404
    grant(admin_client, False)
    assert admin_client.get(path).status_code == 403
    assert admin_client.get(boxes_path).status_code == 403


def test_split_part_thumbnail_and_glimpse_are_cut_from_the_recording(
    admin_client, analytics_match, tmp_path, monkeypatch
):
    # У частей разреза нет кадра в пакете: миниатюра вырезается из записи по рамкам исходного трека.
    from hashlib import sha256

    import cv2
    import numpy as np
    import polars as pl

    from aifootball.service.analysis.review_frames import review_folder

    video = tmp_path / 'recording.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))
    assert writer.isOpened()
    try:
        for frame in range(36):
            writer.write(np.full((96, 96, 3), frame * 5, dtype=np.uint8))
    finally:
        writer.release()
    fingerprint = sha256(video.read_bytes()).hexdigest()
    video.rename(tmp_path / f'{fingerprint}.mp4')
    settings = admin_client.app.state.settings
    monkeypatch.setattr(settings, 'analysis_review_video_root', tmp_path)
    job = new_job(admin_client, analytics_match)
    imported = upload(
        admin_client,
        analytics_match,
        result_zip(job, mutate=lambda m, r, t, c: m['source_video'].update(sha256=fingerprint)),
    )
    assert imported.is_success, imported.text
    run = imported.json()
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    split = admin_client.post(
        base + '/track-split',
        json={
            'request_id': str(uuid4()),
            'expected_revision': run['revision'],
            'side_map': run['side_map'],
            'assignments': [],
            'track_id': 1,
            'at_s': 0.6,
        },
    )
    assert split.status_code == 200, split.text
    part = next(t for t in split.json()['tracks'] if t.get('split_from') == 1 and t['intervals'][0][0] == 0.6)
    assert part['thumb'] is None
    assert admin_client.get(f'{base}/thumbs/{part["track_id"]}').status_code == 404  # рамок ещё нет
    with Session(admin_client.app.state.engine) as db:
        storage_key = db.scalar(select(AnalysisRun.storage_key).where(AnalysisRun.id == run['id']))
    folder = review_folder(settings.attachment_root, storage_key)
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            'track_id': [1] * 30,
            'ts': [i / 25 for i in range(30)],
            'x1': [30.0] * 30,
            'y1': [25.0] * 30,
            'x2': [56.0] * 30,
            'y2': [65.0] * 30,
        }
    ).write_parquet(folder / 'tracks.parquet')
    thumb = admin_client.get(f'{base}/thumbs/{part["track_id"]}')
    assert thumb.status_code == 200, thumb.text
    assert thumb.headers['content-type'] == 'image/jpeg'
    assert thumb.headers['cache-control'] == 'private, no-store'
    image = cv2.imdecode(np.frombuffer(thumb.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[0] > image.shape[1]  # кадр человека: выше, чем шире
    assert admin_client.get(f'{base}/thumbs/2').status_code == 404  # целый трек без кадра в пакете — как раньше
    glimpse = admin_client.get(f'{base}/track-glimpse/{part["track_id"]}')
    assert glimpse.headers['cache-control'] == 'private, no-store'
    assert [frame['at_s'] for frame in glimpse.json()['frames']] == [0.6, 0.88, 1.16]  # начало, середина, конец части
    assert all(frame['image'].startswith('data:image/jpeg;base64,') for frame in glimpse.json()['frames'])
    assert admin_client.get(f'{base}/track-glimpse/999').status_code == 404
    grant(admin_client, False)
    assert admin_client.get(f'{base}/track-glimpse/{part["track_id"]}').status_code == 403


def test_pass_and_moment_frames_snap_to_recorded_frames(admin_client, analytics_match, tmp_path, monkeypatch):
    # Время событий в пакете округлено до 1 мс и не совпадает с меткой кадра: кадр берётся по ближайшей метке рамок.
    from hashlib import sha256

    import cv2
    import numpy as np
    import polars as pl

    from aifootball.service.analysis.review_frames import review_folder
    from aifootball.service.ratings.auto import auto_action_id
    from test_analysis_exchange import events_doc

    video = tmp_path / 'recording.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))
    assert writer.isOpened()
    try:
        for frame in range(36):
            writer.write(np.full((96, 96, 3), frame * 5, dtype=np.uint8))
    finally:
        writer.release()
    fingerprint = sha256(video.read_bytes()).hexdigest()
    video.rename(tmp_path / f'{fingerprint}.mp4')
    settings = admin_client.app.state.settings
    monkeypatch.setattr(settings, 'analysis_review_video_root', tmp_path)
    events = events_doc(**{'events__0__start_s': 0.31, 'events__0__end_s': 0.89, 'events__1__start_s': 1.0})
    job = new_job(admin_client, analytics_match)

    def package(m, r, t, c):
        m['source_video'].update(sha256=fingerprint)
        m.update(contract_version='3')

    imported = upload(admin_client, analytics_match, result_zip(job, mutate=package, extras={'events.json': events}))
    assert imported.is_success, imported.text
    run = imported.json()
    base = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    passed, missed = auto_action_id(run['id'], 0), auto_action_id(run['id'], 1)
    assert admin_client.get(f'{base}/action-frames/{passed}').json() is None  # рамок ещё нет
    with Session(admin_client.app.state.engine) as db:
        storage_key = db.scalar(select(AnalysisRun.storage_key).where(AnalysisRun.id == run['id']))
    folder = review_folder(settings.attachment_root, storage_key)
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            'track_id': [1] * 30 + [2] * 30,
            'ts': [i / 25 for i in range(30)] * 2,
            'x1': [10.0] * 30 + [50.0] * 30,
            'y1': [20.0] * 60,
            'x2': [30.0] * 30 + [70.0] * 30,
            'y2': [60.0] * 60,
        }
    ).write_parquet(folder / 'tracks.parquet')
    frames = admin_client.get(f'{base}/action-frames/{passed}')
    assert frames.headers['cache-control'] == 'private, no-store'
    assert [(f['label'], f['at_s']) for f in frames.json()['frames']] == [('Удар по мячу', 0.32), ('Приём', 0.88)]
    assert all(f['image'].startswith('data:image/jpeg;base64,') for f in frames.json()['frames'])
    lost = admin_client.get(f'{base}/action-frames/{missed}').json()['frames']
    assert [f['label'] for f in lost] == ['Удар по мячу', 'Куда ушёл мяч']
    assert admin_client.get(f'{base}/action-frames/{uuid4()}').status_code == 404
    moment = admin_client.get(f'{base}/moment-frames', params={'t': 0.61}).json()['frames']
    assert [(f['label'], f['at_s']) for f in moment] == [('за 0,5 с', 0.12), ('момент', 0.6), ('через 0,6 с', 1.16)]
    assert admin_client.get(f'{base}/moment-frames', params={'t': 10_000}).status_code == 404
    grant(admin_client, False)
    assert admin_client.get(f'{base}/action-frames/{passed}').status_code == 403
    assert admin_client.get(f'{base}/moment-frames', params={'t': 0.61}).status_code == 403


def test_import_retry_content_dedup_and_same_uuid_conflict(admin_client, analytics_match):
    job = new_job(admin_client, analytics_match)
    package = result_zip(job)
    request_id = str(uuid4())
    first = upload(admin_client, analytics_match, package, request_id)
    assert first.status_code == 200, first.text
    assert first.json()['status'] == 'review'
    assert 'storage_key' not in first.json()
    assert upload(admin_client, analytics_match, package, request_id).json() == first.json()
    assert upload(admin_client, analytics_match, package).json()['id'] == first.json()['id']
    assert upload(admin_client, analytics_match, result_zip(job), request_id).status_code == 409
    with Session(admin_client.app.state.engine) as db:
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 1
    assert admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').json()['active_run_id'] is None


@pytest.mark.parametrize('change', ['match', 'job', 'context', 'pitch', 'camera', 'resolution'])
def test_wrong_result_context_rejected(admin_client, analytics_match, change):
    job = new_job(admin_client, analytics_match)

    def mutate(m, r, t, c):
        if change == 'match':
            m['match_id'] = str(uuid4())
        if change == 'job':
            m['job_id'] = str(uuid4())
        if change == 'context':
            m['context_hash'] = 'f' * 64
        if change == 'camera':
            m['camera_profile_id'] = str(uuid4())
        if change == 'resolution':
            m['source_video']['width'] = 2000
        if change == 'pitch':
            r['pitch']['length_m'] = 42

    response = upload(admin_client, analytics_match, result_zip(job, mutate=mutate))
    assert response.status_code in (404, 422), response.text
    with Session(admin_client.app.state.engine) as db:
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 0


def test_changed_roster_but_not_schedule_and_permissions(admin_client, analytics_match, send_command):
    job = new_job(admin_client, analytics_match)
    package = result_zip(job)
    changed = send_command(analytics_match, 'update_match', {'scheduled_at': '2026-10-21T18:00:00+03:00'}).json()
    assert upload(admin_client, changed, package).status_code == 200
    from aifootball.service.matches.models import LineupMember

    with Session(admin_client.app.state.engine) as db:
        db.query(LineupMember).filter_by(match_id=analytics_match['id']).first().shirt_number = '99'
        db.commit()
    assert upload(admin_client, changed, result_zip(job)).status_code == 422
    grant(admin_client, False)
    assert upload(admin_client, changed, package).status_code == 403
    assert admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').status_code == 200


def test_import_limits_and_unknown_track_leave_no_artifacts(admin_client, analytics_match, monkeypatch):
    job = new_job(admin_client, analytics_match)
    root = admin_client.app.state.settings.attachment_root / 'analysis'
    before = set(root.glob('*.zip')) if root.exists() else set()
    bad = result_zip(job, mutate=lambda m, r, t, c: r['periods'][0]['players'][0].update(track_id=999))
    assert upload(admin_client, analytics_match, bad).status_code == 422
    monkeypatch.setattr(admin_client.app.state.settings, 'analysis_zip_limit', 100)
    assert upload(admin_client, analytics_match, result_zip(job)).status_code == 413
    assert (set(root.glob('*.zip')) if root.exists() else set()) == before


def test_import_request_is_bounded_before_multipart_spooling(admin_client, analytics_match, monkeypatch):
    settings = admin_client.app.state.settings
    monkeypatch.setattr(settings, 'analysis_zip_limit', 100)
    r = admin_client.post(
        f'/api/v1/matches/{analytics_match["id"]}/analysis/imports',
        headers={'Content-Length': str(2 * 1024 * 1024)},
        content=b'x',
    )
    assert r.status_code == 413


def test_run_view_carries_fragment_appearance(admin_client, analytics_match):
    import base64

    look = base64.b64encode(bytes(range(156))).decode()

    def mutate(m, r, t, c):
        t['tracks'][0]['appearance'] = look

    job = new_job(admin_client, analytics_match)
    run = upload(admin_client, analytics_match, result_zip(job, mutate=mutate))
    assert run.status_code == 200, run.text
    tracks = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run.json()["id"]}').json()[
        'tracks'
    ]
    assert tracks[0]['appearance'] == look and all(t['appearance'] is None for t in tracks[1:])


def test_run_view_carries_fragment_group(admin_client, analytics_match):
    def mutate(m, r, t, c):
        t['tracks'][1].update(cluster=2, cluster_fit=0.81)

    job = new_job(admin_client, analytics_match)
    run = upload(admin_client, analytics_match, result_zip(job, mutate=mutate))
    assert run.status_code == 200, run.text
    tracks = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run.json()["id"]}').json()[
        'tracks'
    ]
    by_id = {t['track_id']: t for t in tracks}
    assert (by_id[2]['cluster'], by_id[2]['cluster_fit']) == (2, 0.81)
    assert all(t['cluster'] is None and t['cluster_fit'] is None for t in tracks if t['track_id'] != 2)
