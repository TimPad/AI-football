from uuid import uuid4

import pytest

from aifootball.service.analysis.review_frames import paint_indexes
from test_analysis_exchange import result_zip

from .test_analysis_assignments import assignments, import_run
from .test_analysis_import import upload
from .test_analysis_jobs import analytics_match, new_job  # noqa: F401


def players(run, side):
    return [p['player_id'] for p in run['context']['rosters'] if p['side'] == side]


def paint(client, match, run, tracks, values=None):
    body = {
        'request_id': str(uuid4()),
        'expected_revision': run['revision'],
        'side_map': run['side_map'],
        'assignments': assignments(run) if values is None else values,
        'tracks': tracks,
    }
    path = f'/api/v1/matches/{match["id"]}/analysis/runs/{run["id"]}/track-paint'
    return client.post(path, json=body), body, path


def parts_of(result, source):
    return sorted((t for t in result['tracks'] if t.get('split_from') == source), key=lambda t: t['intervals'][0][0])


def test_paint_cuts_a_track_into_player_opponent_excluded_and_open_parts(admin_client, analytics_match):
    # Трек 1 команды A (0–60 с): игрок хозяев, игрок соперника без имени, не игрок и незакрашенный хвост.
    run = import_run(admin_client, analytics_match)
    home = players(run, 'home')[0]
    labels = [{'player_id': home}, {'side': 'away'}, {'excluded_reason': 'Не игрок матча'}, {}]
    response, body, path = paint(
        admin_client, analytics_match, run, [{'track_id': 1, 'cuts': [15, 30, 45], 'parts': labels}]
    )
    assert response.status_code == 200, response.text
    result = response.json()
    parts = parts_of(result, 1)
    assert [t['intervals'] for t in parts] == [[[0, 15]], [[15, 30]], [[30, 45]], [[45, 60]]]
    assert [t['team'] for t in parts] == ['A', 'B', 'A', 'A']
    by_track = {a['track_id']: a for a in result['assignments']}
    assert by_track[parts[0]['track_id']]['player_id'] == home
    assert parts[1]['track_id'] not in by_track
    assert by_track[parts[2]['track_id']]['excluded_reason'] == 'Не игрок матча'
    assert parts[3]['track_id'] not in by_track
    assert by_track[2]['player_id'] == home  # решения по другим трекам из черновика остаются
    assert result['revision'] == run['revision'] + 1
    assert admin_client.post(path, json=body).json() == result
    stored = admin_client.get(path.removesuffix('/track-paint')).json()
    assert [t['team'] for t in parts_of(stored, 1)] == ['A', 'B', 'A', 'A']


def test_paint_gives_a_whole_track_to_the_other_team_and_the_next_version_keeps_it(admin_client, analytics_match):
    # Целиком другой команде без разреза: трек 1 (A) — игрок гостей. Сайт раньше требовал разрез.
    job = new_job(admin_client, analytics_match)
    run = upload(admin_client, analytics_match, result_zip(job)).json()
    away = players(run, 'away')[0]
    values = [a for a in assignments(run) if a['track_id'] != 1]
    response, _, _ = paint(
        admin_client, analytics_match, run, [{'track_id': 1, 'parts': [{'player_id': away}]}], values
    )
    assert response.status_code == 200, response.text
    result = response.json()
    track = next(t for t in result['tracks'] if t['track_id'] == 1)
    assert track['team'] == 'B' and track.get('split_from') is None
    assert {a['track_id']: a['player_id'] for a in result['assignments']}[1] == away

    def updated(m, report, index, checks):
        checks['warnings'].append('Новая выгрузка того же матча')

    carried = upload(admin_client, analytics_match, result_zip(job, mutate=updated)).json()
    assert next(t for t in carried['tracks'] if t['track_id'] == 1)['team'] == 'B'
    assert {a['track_id']: a['player_id'] for a in carried['assignments']}[1] == away


def test_paint_breaks_the_link_between_tracks_with_different_people(admin_client, analytics_match):
    def package(m, report, index, checks):
        index['tracks'].append({**index['tracks'][0], 'track_id': 4, 'intervals': [[70, 100]], 'has_metrics': False})
        index['groups'] = [
            {'track_ids': [1, 4, 2], 'links': [{'from': 1, 'to': 4, 'cost': 2}, {'from': 4, 'to': 2, 'cost': 4}]}
        ]

    job = new_job(admin_client, analytics_match)
    run = upload(admin_client, analytics_match, result_zip(job, mutate=package)).json()
    home, other = players(run, 'home')
    same = [{'track_id': 1, 'parts': [{'player_id': home}]}, {'track_id': 4, 'parts': [{'player_id': home}]}]
    response, _, _ = paint(admin_client, analytics_match, run, same)
    assert response.status_code == 200, response.text
    assert response.json()['groups'] == [[1, 4, 2]]  # один человек на всей цепочке — склейка цела
    run = response.json()
    response, _, _ = paint(
        admin_client, analytics_match, run, [{'track_id': 4, 'parts': [{'player_id': other}]}], run['assignments']
    )
    assert response.status_code == 200, response.text
    assert response.json()['groups'] == []  # 1 — 4 — 2: у 4 другой человек, обе связи разорваны


def test_paint_refuses_a_player_seen_at_the_same_time_outside_the_painting(admin_client, analytics_match):
    def overlap(m, r, t, c):
        t['tracks'][1]['intervals'] = [[30, 150]]

    run = import_run(admin_client, analytics_match, overlap)
    home = players(run, 'home')[0]
    values = [a for a in assignments(run) if a['track_id'] != 1]  # трек 2 (30–150 с) — тот же игрок
    response, _, _ = paint(
        admin_client, analytics_match, run, [{'track_id': 1, 'parts': [{'player_id': home}]}], values
    )
    assert response.status_code == 422
    assert response.json()['error']['code'] == 'overlapping_identity'
    assert 'треку 2' in response.json()['error']['message']
    assert '0:30' in response.json()['error']['message']
    # Пересечение было и до раскраски (трек 1 уже у этого игрока): разрез трека 1 сохранить можно.
    before = [*values, {'track_id': 1, 'player_id': home}]
    response, _, _ = paint(
        admin_client,
        analytics_match,
        run,
        [{'track_id': 1, 'cuts': [20], 'parts': [{'player_id': home}, {'player_id': home}]}],
        before,
    )
    assert response.status_code == 200, response.text
    run = response.json()
    values = [a for a in run['assignments'] if a['track_id'] == 2]
    # Оба трека в раскраске (пара конфликта): пересечение видно рядом — сохранить можно, решится позже.
    first = next(t['track_id'] for t in run['tracks'] if t.get('split_from') == 1 and t['intervals'][0][0] == 20)
    both = [{'track_id': first, 'parts': [{'player_id': home}]}, {'track_id': 2, 'parts': [{'player_id': home}]}]
    response, _, _ = paint(admin_client, analytics_match, run, both, values)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    'tracks',
    [
        [{'track_id': 1, 'cuts': [15], 'parts': [{}]}],  # частей меньше, чем разрезов + 1
        [{'track_id': 1, 'cuts': [30, 15], 'parts': [{}, {}, {}]}],  # не по возрастанию
        [{'track_id': 1, 'parts': [{'side': 'away', 'excluded_reason': 'x'}]}],  # две метки у части
        [{'track_id': 1, 'parts': [{'excluded_reason': '  '}]}],  # пустая причина
        [{'track_id': 1, 'parts': [{}]}, {'track_id': 1, 'parts': [{}]}],  # трек дважды
        [{'track_id': 99, 'parts': [{}]}],  # нет такого трека
        [{'track_id': 1, 'cuts': [15, 70], 'parts': [{}, {}, {}]}],  # разрез вне трека
    ],
)
def test_paint_rejects_broken_requests_without_changes(admin_client, analytics_match, tracks):
    run = import_run(admin_client, analytics_match)
    response, _, path = paint(admin_client, analytics_match, run, tracks)
    assert response.status_code == 422, response.text
    current = admin_client.get(path.removesuffix('/track-paint')).json()
    assert current['revision'] == run['revision']
    assert not any(t.get('split_from') for t in current['tracks'])


def test_paint_frames_are_even_in_observed_time_with_the_ends_kept():
    # Трек 10 с при 25 кадрах в секунду — шаг 0,5 с: 21 кадр, первый и последний на месте.
    times = [i / 25 for i in range(251)]
    picks, step = paint_indexes(times)
    assert step == 0.5
    assert picks[0] == 0 and picks[-1] == 250 and len(picks) == 21
    # Трек 3 мин: не больше 96 кадров, шаг больше 0,5 с.
    times = [i / 25 for i in range(25 * 180)]
    picks, step = paint_indexes(times)
    assert len(picks) <= 96 and step == pytest.approx(180 / 95, abs=0.01)
    # Пауза в 20 с не съедает кадры: первый кадр после паузы берётся.
    times = [i / 25 for i in range(50)] + [22 + i / 25 for i in range(50)]
    picks, _ = paint_indexes(times)
    assert 50 in picks
    # Много пауз: прореживание до предела, концы остаются.
    times = [k * 2.0 + i / 25 for k in range(200) for i in range(3)]
    picks, _ = paint_indexes(times)
    assert len(picks) <= 96 and picks[0] == 0 and picks[-1] == len(times) - 1


def test_paint_frames_come_from_the_recording(admin_client, analytics_match, tmp_path, monkeypatch):
    from hashlib import sha256

    import cv2
    import numpy as np
    import polars as pl
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from aifootball.service.analysis.models import AnalysisRun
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
    run = upload(
        admin_client,
        analytics_match,
        result_zip(job, mutate=lambda m, r, t, c: m['source_video'].update(sha256=fingerprint)),
    ).json()
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}/track-paint-frames/1'
    assert admin_client.get(path).json() is None  # рамок ещё нет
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
    response = admin_client.get(path)
    assert response.headers['cache-control'] == 'private, no-store'
    frames = response.json()
    assert frames['step_s'] == 0.5
    assert [frame['at_s'] for frame in frames['frames']] == [0, 0.52, 1.04, 1.16]
    assert all(frame['image'].startswith('data:image/jpeg;base64,') for frame in frames['frames'])
    assert admin_client.get(path, params={'limit': 12}).json()['step_s'] == 0.5
    assert admin_client.get(path, params={'limit': 5}).status_code == 422
    assert admin_client.get(path.removesuffix('/1') + '/999').status_code == 404
