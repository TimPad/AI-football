"""Передачи по мячу в пакете результата: events.json и контракт версии 3."""

import json

import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from conftest import write_video
from report_fixtures import synthetic_match
from test_processor_job import job_package

FPS = 15
PLAYERS = [(1, 'A', 10.0, 10.0), (2, 'A', 24.0, 10.0), (3, 'B', 30.0, 4.0), (4, 'B', 30.0, 16.0)]


def _state(seconds):
    rows = [
        {
            'frame_id': k,
            'ts': float(t),
            'track_id': tid,
            'role': 'player',
            'team': team,
            'x_m': x,
            'y_m': y,
            'vx': 0.0,
            'vy': 0.0,
            'speed': 0.0,
            'interpolated': False,
        }
        for tid, team, x, y in PLAYERS
        for k, t in enumerate(np.arange(0, seconds, 1 / FPS))
    ]
    return pl.DataFrame(rows, schema=schemas.STATE)


def _detections(seconds, ball_at):
    """По человеку в каждом кадре (кадр обработан) и мяч там, где ball_at(t) не None; 10 px = 1 м, мяч на полу — низ бокса."""
    rows = []
    for k, t in enumerate(np.arange(0, seconds, 1 / FPS)):
        rows.append(
            {
                'frame_id': k,
                'ts': float(t),
                'cls': 'person',
                'x1': 95.0,
                'y1': 70.0,
                'x2': 105.0,
                'y2': 100.0,
                'conf': 0.9,
            }
        )
        p = ball_at(t)
        if p is not None:
            px, py = p[0] * 10, p[1] * 10
            rows.append(
                {
                    'frame_id': k,
                    'ts': float(t),
                    'cls': 'ball',
                    'x1': px - 3,
                    'y1': py - 6,
                    'x2': px + 3,
                    'y2': py,
                    'conf': 0.9,
                }
            )
    return (
        pl.DataFrame(rows)
        .with_columns(
            torso_l=pl.lit(None, pl.Float32), torso_a=pl.lit(None, pl.Float32), torso_b=pl.lit(None, pl.Float32)
        )
        .cast(schemas.DETECTIONS)
    )


def _pass(t):
    """0–2 с у игрока 1, 2–4 с катится к игроку 2 (7 м/с — медленнее удара), 4–6 с у игрока 2."""
    if t < 2:
        return (10.3, 10.0)
    if t < 4:
        return (10.3 + 6.7 * (t - 2), 10.0)
    return (23.7, 10.0)


def _artifacts(tmp_path, ball_at, seconds=6, fps=15, meta=True):
    work = tmp_path / 'artifacts'
    work.mkdir(exist_ok=True)
    schemas.write(_detections(seconds, ball_at), work / 'detections.parquet', 'detections')
    if meta:
        (work / 'meta.json').write_text(
            json.dumps({'ball_model': 'ball/best.pt', 'ball_model_sha256': 'c' * 64, 'target_fps': fps})
        )
    return work


def test_pass_between_teammates_goes_to_events(venue, tmp_path):
    from aifootball.processor.job import ball_events

    events, warning = ball_events(_artifacts(tmp_path, _pass), venue, _state(6), [(0.0, 6.0)], {1, 2, 3, 4})
    assert warning is None
    assert events['kinds'] == ['pass'] and events['ball'] == {
        'model': 'ball/best.pt',
        'sha256': 'c' * 64,
        'frames_with_ball': 1.0,
    }
    [passed] = events['events']
    assert (passed['track_id'], passed['recipient_track_id'], passed['team'], passed['success']) == (1, 2, 'A', True)
    assert (
        passed['start_s'] < passed['end_s'] and passed['start_xy'] == [10.0, 10.0] and passed['end_xy'] == [24.0, 10.0]
    )


def _pass_and_shot(t):
    """Передача 1 → 2, затем с 5 с удар игрока 2 к воротам x = 40 по центру (16 м/с)."""
    if t < 5:
        return _pass(t)
    return (min(39.5, 23.7 + 16.0 * (t - 5)), 10.0)


def test_shots_are_candidates_not_events(venue, tmp_path):
    from aifootball.processor.job import ball_events

    work = _artifacts(tmp_path, _pass_and_shot, seconds=7)
    events, _ = ball_events(work, venue, _state(7), [(0.0, 7.0)], {1, 2, 3, 4})
    # Удар — подсказка для разметки в кабинете: в события и статистику не идёт.
    assert [e['kind'] for e in events['events']] == ['pass'] and events['kinds'] == ['pass']
    [shot] = events['candidates']
    assert (shot['kind'], shot['team'], shot['on_target']) == ('shot', 'A', True)
    assert 4.5 <= shot['start_s'] <= 5.5 and 0 < shot['confidence'] <= 1


@pytest.mark.parametrize('controls_ball', [True, False])
def test_interception_requires_contact_and_team_control(venue, tmp_path, controls_ball):
    from aifootball.processor.job import ball_events

    def ball_at(t):
        x = 10.3 + 8 * max(t - 2, 0)
        return (min(x, 16.0 if controls_ball else 23.7), 10.0)

    state = _state(6).with_columns(
        x_m=pl.when(pl.col('track_id') == 3).then(16.0).otherwise(pl.col('x_m')).cast(pl.Float32),
        y_m=pl.when(pl.col('track_id') == 3).then(10.0).otherwise(pl.col('y_m')).cast(pl.Float32),
    )
    tracks = state.select(
        'frame_id',
        'track_id',
        x1=pl.col('x_m') * 10 - 4,
        x2=pl.col('x_m') * 10 + 4,
        y1=pl.col('y_m') * 10 - 18,
        y2=pl.col('y_m') * 10,
    )
    events, warning = ball_events(
        _artifacts(tmp_path, ball_at), venue, state, [(0.0, 6.0)], {1, 2, 3, 4}, tracks=tracks
    )
    assert warning is None
    if controls_ball:
        [interception] = events['interceptions']
        assert (interception['track_id'], interception['opponent_track_id'], interception['team']) == (3, 1, 'B')
        assert 2.6 <= interception['start_s'] <= 2.9
    else:
        assert events['interceptions'] == []


@pytest.mark.parametrize(
    'case,expected',
    [
        ('rare_ball', 'мяч найден лишь в 17%'),
        ('slow_fps', 'не реже 15 кадров/с'),
    ],
)
def test_events_are_withheld_with_a_reason(venue, tmp_path, case, expected):
    from aifootball.processor.job import ball_events

    ball_at = (lambda t: _pass(t) if t < 1 else None) if case == 'rare_ball' else _pass
    work = _artifacts(tmp_path, ball_at, fps=10 if case == 'slow_fps' else 15)
    events, warning = ball_events(work, venue, _state(6), [(0.0, 6.0)], {1, 2, 3, 4})
    assert events is None and expected in warning


def test_no_ball_model_means_no_events(venue, tmp_path):
    from aifootball.processor.job import ball_events

    assert ball_events(_artifacts(tmp_path, _pass, meta=False), venue, _state(6), [(0.0, 6.0)], {1, 2}) == (None, None)


def test_ball_model_name_stays_inside_the_models_folder(tmp_path):
    from aifootball.analytics.exchange import ExchangeError
    from aifootball.processor.job import ball_model_path

    (tmp_path / 'hall').mkdir()
    (tmp_path / 'hall' / 'best.pt').write_bytes(b'w')
    assert ball_model_path(tmp_path, 'hall/best.pt') == tmp_path / 'hall' / 'best.pt'
    for name in ['../best.pt', '/abs/best.pt', 'a/b/c/best.pt', 'hall/best.onnx', 'hall/missing.pt']:
        with pytest.raises(ExchangeError):
            ball_model_path(tmp_path, name)


@pytest.mark.parametrize('experiment', [False, True])
def test_package_with_ball_is_contract_3(venue, tmp_path, experiment):
    from aifootball.analytics.exchange import validate_result
    from aifootball.processor.job import package_result

    path, _ = job_package(venue, tmp_path)
    video = write_video(tmp_path / 'clip.mp4', n_frames=140, fps=2, size=(400, 200))
    state, tracks = synthetic_match(seconds=65, sprint=False)
    work = tmp_path / 'artifacts'
    schemas.write(state, work / 'state.parquet', 'state')
    schemas.write(tracks, work / 'tracks.parquet', 'tracks')
    # Мяч всё время у ног игрока 11: передач нет, но пакет с мячом — версия 3
    holder = state.filter(pl.col('track_id') == 11).sort('ts')
    owner = dict(zip(holder['ts'].to_list(), zip(holder['x_m'].to_list(), holder['y_m'].to_list())))
    rows = [
        {
            'frame_id': int(round(t * 2)),
            'ts': t,
            'cls': c,
            'x1': x * 10 - 3,
            'y1': y * 10 - 6,
            'x2': x * 10 + 3,
            'y2': y * 10,
            'conf': 0.9,
        }
        for t, (x, y) in owner.items()
        for c in ('person', 'ball')
    ]
    detections = (
        pl.DataFrame(rows)
        .with_columns(
            torso_l=pl.lit(None, pl.Float32), torso_a=pl.lit(None, pl.Float32), torso_b=pl.lit(None, pl.Float32)
        )
        .cast(schemas.DETECTIONS)
    )
    schemas.write(detections, work / 'detections.parquet', 'detections')
    (work / 'meta.json').write_text(
        json.dumps({'ball_model': 'ball/best.pt', 'ball_model_sha256': 'c' * 64, 'target_fps': 15})
    )
    result = validate_result(
        package_result(path, video, work, tmp_path / 'result.zip', experimental_possession=experiment)
    )
    assert ('possession_review' in result.report) == experiment
    assert ('ledger' in result.events) == experiment
    assert ('recovery' in result.events) == experiment
    if experiment:
        assert result.events['recovery']['goals'] == []
        assert result.events['recovery']['model_sha256'] is None
    if experiment:
        [review] = result.report['possession_review']['periods']
        assert result.report['possession_review']['method'] == 'pressure-v5'
        assert review['pass_changes'] == []
        assert review['changes'] == [] and review['positions'] > 0
    assert result.manifest['contract_version'] == '3' and result.manifest['processor']['ball_model'] == 'ball/best.pt'
    assert result.events['kinds'] == ['pass'] and result.events['events'] == []
    assert result.understanding is None
    # Кандидаты-игроки всегда в индексе треков (пустой список, если склеивать нечего)
    assert isinstance(result.tracks['groups'], list)


def test_ball_model_uses_measured_confidence_and_margin(venue):
    from dataclasses import replace

    from aifootball.processor.job import ball_settings

    tuned = ball_settings(replace(venue, conf_ball=0.1, ball_margin_px=0), 2592)
    assert tuned.conf_ball == 0.25 and tuned.ball_margin_px == 80
    # Заданные в установке значения не перекрываются
    assert ball_settings(replace(venue, conf_ball=0.4, ball_margin_px=30), 2592).ball_margin_px == 30


@pytest.mark.parametrize(
    'src,expected', [(25, 25), (30, 30), (14.9, 14.9), (50, 25), (60, 30), (59.94, 29.97), (120, 30)]
)
def test_processing_follows_the_video_frame_rate(src, expected):
    from aifootball.processor.cv import processing_fps

    assert processing_fps(src, 30) == pytest.approx(expected)


def test_real_video_frame_rate_decides_not_the_job_limit(venue, tmp_path):
    # Задание разрешает 30 кадров/с, но в видео их 10: передачи не выпускаются
    from aifootball.processor.job import ball_events

    work = _artifacts(tmp_path, _pass, fps=30)
    meta = json.loads((work / 'meta.json').read_text())
    meta['src_fps'] = 10.0
    (work / 'meta.json').write_text(json.dumps(meta))
    events, warning = ball_events(work, venue, _state(6), [(0.0, 6.0)], {1, 2, 3, 4})
    assert events is None and 'обработано 10.0' in warning
    meta['src_fps'] = 14.9
    (work / 'meta.json').write_text(json.dumps(meta))
    assert ball_events(work, venue, _state(6), [(0.0, 6.0)], {1, 2, 3, 4})[0] is not None


# Поворотная камера: кадр сдвинут на SHIFT px вправо относительно эталона (10 px = 1 м), привязка у каждого кадра.
SHIFT = 50


def _ptz_venue(tmp_path):
    import yaml

    from aifootball.venue import load_venue
    from conftest import SCALE_H, VENUE_YAML, make_venue_dir

    root = make_venue_dir(tmp_path / 'ptz', H=SCALE_H, processing={'frame_width': 400, 'frame_height': 200})
    cfg = {**VENUE_YAML, 'processing': {**VENUE_YAML['processing'], 'frame_width': 400, 'frame_height': 200}}
    (root / 'venue.yaml').write_text(yaml.safe_dump({**cfg, 'camera': {'motion': 'ptz', 'overlay': []}}))
    return load_venue(root)


def _ptz_artifacts(tmp_path, seconds=6, conf=0.9):
    """Рамки — в пикселях кадра (эталон + SHIFT по x), привязка кадр -> эталон; своей модели мяча нет."""
    work = tmp_path / 'artifacts'
    work.mkdir()
    shifted = _detections(seconds, _pass).with_columns(
        x1=pl.col('x1') + SHIFT,
        x2=pl.col('x2') + SHIFT,
        conf=pl.when(pl.col('cls') == 'ball').then(pl.lit(conf, pl.Float32)).otherwise(pl.col('conf')),
    )
    schemas.write(shifted, work / 'detections.parquet', 'detections')
    frames = shifted.select('frame_id', 'ts').unique('frame_id').sort('frame_id')
    to_reference = [1.0, 0.0, -SHIFT, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    registration = frames.with_columns(
        status=pl.lit('ok'),
        key=pl.lit(0),
        inliers=pl.lit(500),
        **{f'h{i}': pl.lit(v) for i, v in enumerate(to_reference)},
    )
    schemas.write(registration.cast(schemas.REGISTRATION), work / 'registration.parquet', 'registration')
    (work / 'meta.json').write_text(json.dumps({'ball_model': None, 'model': 'yolo11m.pt', 'target_fps': FPS}))
    models = tmp_path / 'models'
    models.mkdir()
    (models / 'yolo11m.pt').write_bytes(b'general detector')
    return work, models


def test_broadcast_camera_without_ball_model_uses_the_general_detector(tmp_path):
    from aifootball.processor.job import ball_events, file_hash

    work, models = _ptz_artifacts(tmp_path)
    events, warning = ball_events(work, _ptz_venue(tmp_path), _state(6), [(0.0, 6.0)], {1, 2, 3, 4}, models)
    assert warning is None
    assert events['ball'] == {
        'model': 'yolo11m.pt',
        'sha256': file_hash(models / 'yolo11m.pt'),
        'frames_with_ball': 1.0,
    }
    # Мяч переведён из кадра в эталон: без привязки он лежал бы на 5 м правее и передачи 1 -> 2 не было бы.
    [passed] = events['events']
    assert (passed['track_id'], passed['recipient_track_id'], passed['success']) == (1, 2, True)
    assert passed['start_xy'] == [10.0, 10.0] and passed['end_xy'] == [24.0, 10.0]


def test_general_detector_keeps_the_job_threshold(tmp_path):
    from aifootball.processor.job import ball_events

    # Порог задания 0.10 рассчитан на общую модель; 0.25 своей модели мяча к ней не применяется.
    work, models = _ptz_artifacts(tmp_path, conf=0.15)
    events, _ = ball_events(work, _ptz_venue(tmp_path), _state(6), [(0.0, 6.0)], {1, 2, 3, 4}, models)
    assert events is not None and len(events['events']) == 1


def test_fixed_camera_without_ball_model_still_has_no_events(venue, tmp_path):
    from aifootball.processor.job import ball_events

    work = _artifacts(tmp_path, _pass, meta=False)
    (work / 'meta.json').write_text(json.dumps({'ball_model': None, 'model': 'yolo11m.pt', 'target_fps': FPS}))
    assert ball_events(work, venue, _state(6), [(0.0, 6.0)], {1, 2, 3, 4}, tmp_path) == (None, None)


def test_ledger_only_continues_across_an_observed_pass_and_uninterrupted_reception():
    from aifootball.analytics.action_ledger import period_ledger
    from aifootball.analytics.events import extract_events
    from aifootball.perception.ball import ball_owners

    state = _state(6)
    ball = pl.DataFrame(
        {
            'frame_id': list(range(FPS * 6)),
            'ts': [i / FPS for i in range(FPS * 6)],
            'x_m': [_pass(i / FPS)[0] for i in range(FPS * 6)],
            'y_m': [10.0] * (FPS * 6),
            'interpolated': [False] * (FPS * 6),
        }
    ).with_columns(pl.col('frame_id').cast(state.schema['frame_id']))
    owners = ball_owners(ball, state)
    events = extract_events(ball, state, 40, 20, {'A': 40, 'B': 0}, owners=owners, stops=[])
    passed = next(e for e in events if e['kind'] == 'pass')
    shot = dict(team='A', track_id=2, start_s=owners['ts'].max(), kind='shot', confidence=0.6, on_target=True)

    def ledger(excluded):
        return period_ledger(1, owners, state, [passed, shot], [], {1, 2}, {'A': 40, 'B': 0}, 40, 20, excluded, [])

    first, second = ledger([])
    assert first['sequence'] and first['sequence'] == second['sequence']
    assert first['direction'] == 'right' and first['start_xy'] == [10, 10]
    stopped, after = ledger([(passed['start_s'], passed['end_s'])])
    assert stopped['excluded'] and not stopped['sequence']
    assert after['sequence'] is None
