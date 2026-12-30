"""Resume expensive detections, then replay the existing tracking pipeline once."""

import math
import os
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from aifootball import schemas
from aifootball.analytics.exchange import canonical
from aifootball.perception import DEFAULT_IDENTITY_VERSION
from aifootball.processor.job import file_hash, read_job, source_for_job
from aifootball.processor.workspace import Workspace
from aifootball.venue import load_venue

CHUNK_MS = 60000


def processing_fps(src_fps: float, limit: float) -> float:
    """Частота обработки — частота видео: 25 → 25, 30 → 30, 14.9 → 14.9.
    Видео чаще предела задания идёт каждым k-м кадром с равным шагом: 50 → 25, 60 → 30."""
    return src_fps / max(1, math.ceil(src_fps / limit - 1e-9))


def _write_detections(data, path):
    # Preserve the existing Arrow schema tag in addition to atomic replacement.
    schemas.write(data, path, 'detections')
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_registration(job, video: Path, venue, source: dict, workspace: Workspace, root: Path) -> dict:
    """Поворотная камера: привязка кадров к эталону профиля; готовая и целая привязка не пересчитывается."""
    import cv2
    import numpy as np

    from aifootball.geometry.registration import register_video

    path = root / 'registration.parquet'
    saved = workspace.get_json('cv:registration')
    if saved is not None and path.exists() and file_hash(path) == saved['sha256']:
        return saved['summary']
    if 'reference.jpg' not in job.files:
        raise ValueError('Поворотной камере нужен эталонный кадр профиля')
    reference = cv2.imdecode(np.frombuffer(job.files['reference.jpg'], np.uint8), cv2.IMREAD_COLOR)
    if reference is None or reference.shape[1] != source['width'] or reference.shape[0] != source['height']:
        raise ValueError('Эталонный кадр камеры не читается или другого размера')
    result = register_video(Path(video), venue, reference)
    if result.summary['keyframes_linked_to_reference'] == 0:
        # Ни один вид записи не совпал с эталоном: другой зал, другая точка съёмки или эталон не той трансляции.
        raise ValueError('Запись не сверяется с эталонным кадром профиля: нужна новая версия профиля камеры')
    schemas.write(result.frames, path, 'registration')
    workspace.put_json('cv:registration', {'sha256': file_hash(path), 'summary': result.summary})
    return result.summary


def run_cv(
    job_path: Path,
    video: Path,
    workspace: Workspace,
    *,
    models: Path,
    ball_model: str | None = None,
    tracker: str = 'identity',
    identity_version: str = DEFAULT_IDENTITY_VERSION,
    reid_features: Path | None = None,
    kit_features: Path | None = None,
) -> Path:
    from aifootball import cli
    from aifootball.perception.detect import detect_batches, pick_device
    from aifootball.perception.frames import video_fps
    from aifootball.perception.track import TrackerSettings, select_tracker
    from aifootball.processor.job import EVENTS_MIN_FPS, ball_model_path, ball_settings

    job = read_job(job_path)
    source = source_for_job(job, video)
    with workspace.exclusive():
        previous_tracker = workspace.get_json('cv:tracker')
        if previous_tracker is None and workspace.get_json('cv:complete') is not None:
            previous_tracker = TrackerSettings('bytetrack').provenance()
        if tracker == 'auto' and previous_tracker is not None:
            tracker = previous_tracker['name']
        versioned = tracker == 'identity'
        tracking = select_tracker('bytetrack' if versioned else tracker, video, models)
        if not versioned and (
            reid_features is not None or kit_features is not None or identity_version != DEFAULT_IDENTITY_VERSION
        ):
            raise ValueError('Признаки и версия сшивания требуют --tracker identity')
        if previous_tracker is not None and previous_tracker != tracking.provenance():
            raise ValueError('Трекер рабочего каталога изменился. Для новой обработки выберите другой --work-dir')
        workspace.put_json('cv:tracker', tracking.provenance())
        root = workspace.root / 'artifacts'
        venue_root = workspace.root / 'venue'
        chunks = workspace.root / 'detections'
        for directory in (root, venue_root, chunks):
            directory.mkdir(exist_ok=True)
        for name, raw in job.files.items():
            Workspace._atomic(venue_root / name, raw)
        venue = load_venue(venue_root)
        args = SimpleNamespace(
            video=Path(video),
            match=root,
            models=Path(models),
            tracker_settings=tracking,
            tracker=tracker,
            identity_version=identity_version,
            reid_features=reid_features,
            kit_features=kit_features,
        )
        if versioned:
            cli.tracking_inputs(args, venue)
        weights = Path(models) / venue.model
        # Детекция, трекер и проверки идут на фактической частоте, а не на пределе из задания.
        venue = replace(venue, target_fps=processing_fps(video_fps(video), venue.target_fps))
        alignment = None
        registration = None
        if venue.is_ptz:
            registration = _ensure_registration(job, video, venue, source, workspace, root)
        elif 'reference.jpg' in job.files:
            alignment = workspace.get_json('cv:alignment')
            if alignment is None:
                import cv2
                import numpy as np

                from aifootball.geometry.camera_drift import check_camera

                reference = cv2.imdecode(np.frombuffer(job.files['reference.jpg'], np.uint8), cv2.IMREAD_COLOR)
                if reference is None or reference.shape[1] != source['width'] or reference.shape[0] != source['height']:
                    raise ValueError('Эталонный кадр камеры не читается или другого размера')
                alignment = check_camera(Path(video), reference, venue, source['duration_s'])
                workspace.put_json('cv:alignment', alignment)
            if alignment['status'] == 'too_large':
                # Геометрия профиля к этой записи не подходит: часы детекции не нужны.
                from aifootball.geometry.camera_drift import alignment_messages

                raise ValueError(alignment_messages(alignment)[1][0])
            from aifootball.geometry.camera_drift import apply_alignment

            venue = apply_alignment(venue, alignment)
        ball_weights = ball_model_path(models, ball_model) if ball_model else None
        if ball_weights and venue.target_fps < EVENTS_MIN_FPS:
            raise ValueError(f'Для передач нужна запись не реже 15 кадров/с, у этой {venue.target_fps:.1f}')
        fingerprint = {
            'source': source,
            'context_hash': job.contract['context_hash'],
            'weights_sha256': file_hash(weights),
            'venue_files': {name: sha256(raw).hexdigest() for name, raw in job.files.items()},
            # v2: время кадра — метка кадра в потоке, а не номер / fps; куски v1 с ними не смешиваются.
            'pipeline': 'cv-chunks-v2',
            'chunk_ms': CHUNK_MS,
        }
        if ball_weights:
            fingerprint['ball_model'] = {'name': ball_model, 'sha256': file_hash(ball_weights)}
            if venue.is_ptz:
                from aifootball.perception.ball_detect import PTZ_SEARCH

                fingerprint['ball_model']['search'] = PTZ_SEARCH
        if venue.is_ptz:
            from aifootball.geometry.registration import VERSION

            fingerprint['camera_motion'] = {'motion': 'ptz', 'registration': VERSION}
        previous = workspace.get_json('cv:fingerprint')
        if previous is not None and previous != fingerprint:
            raise ValueError('CV fingerprint mismatch')
        workspace.put_json('cv:fingerprint', fingerprint)
        duration_ms = round(source['duration_s'] * 1000)
        count = math.ceil(duration_ms / CHUNK_MS)
        saved = []
        for index in range(count):
            item = workspace.get_json(f'cv:chunk:{index}')
            if item is None:
                break
            path = chunks / f'{index:06d}.parquet'
            if (
                not path.exists()
                or file_hash(path) != item['sha256']
                or item.get('end_ms') != min((index + 1) * CHUNK_MS, duration_ms)
            ):
                raise ValueError('corrupt detection chunk')
            saved.append(item)
        start = len(saved)
        current = start
        parts = []
        sampled = []

        def persist(index):
            data = pl.concat(parts) if parts else schemas.empty('detections')
            if not sampled:
                raise ValueError('No sampled frames in detection chunk')
            path = chunks / f'{index:06d}.parquet'
            _write_detections(data, path)
            item = {
                'start_ms': index * CHUNK_MS,
                'end_ms': min((index + 1) * CHUNK_MS, duration_ms),
                'sample_count': len(sampled),
                'first_frame_id': sampled[0][0],
                'last_frame_id': sampled[-1][0],
                'last_ts': sampled[-1][1],
                'sha256': file_hash(path),
            }
            workspace.put_json(f'cv:chunk:{index}', item)
            return item

        if start < count:
            ball_detector = None
            if ball_weights:
                from aifootball.perception.ball_detect import BallDetector, PtzBallDetector

                ball = ball_settings(venue, source['width'])
                frame_shape = (source['height'], source['width'])
                if venue.is_ptz:
                    # Зона поиска — на плоскости поля, на каждый кадр по привязке, сохранённой до детекции.
                    ball_detector = PtzBallDetector.for_venue(
                        ball_weights,
                        ball,
                        schemas.read(root / 'registration.parquet', 'registration'),
                        frame_shape,
                        ball.conf_ball,
                        pick_device(),
                    )
                else:
                    ball_detector = BallDetector(
                        ball_weights,
                        ball.require_polygon(),
                        frame_shape,
                        ball.ball_tile,
                        ball.ball_margin_px,
                        ball.conf_ball,
                        pick_device(),
                    )
            # Продолжение — от последнего обработанного кадра: перемотка к нему со сверкой метки времени даёт те же
            # номера и время кадров, что проход от начала, и при плавающем шаге кадров. Поворотная камера продолжает
            # чтением подряд: номера кадров детекции должны совпасть с привязкой к эталону.
            last = (saved[-1]['last_frame_id'], saved[-1]['last_ts']) if saved else None
            for batch in detect_batches(
                Path(video),
                venue,
                weights,
                start_ms=start * CHUNK_MS,
                ball_detector=ball_detector,
                seek=not venue.is_ptz,
                after=last,
            ):
                for frame_id, ts in zip(batch.frame_ids, batch.timestamps):
                    index = min(count - 1, int(ts * 1000 // CHUNK_MS))
                    if index != current:
                        if index != current + 1:
                            raise ValueError('gap in sampled detection timeline')
                        saved.append(persist(current))
                        parts.clear()
                        sampled.clear()
                        current = index
                    sampled.append((frame_id, ts))
                    part = batch.detections.filter(pl.col('frame_id') == frame_id)
                    if not part.is_empty():
                        parts.append(part)
            if not sampled or current != count - 1:
                raise ValueError('Incomplete video decoding')
            # Длительность — метка последнего кадра + шаг по fps; при прореживании последний отобранный кадр раньше
            # последнего на шаг отбора. Запас в кадр — на плавающий шаг кадров.
            tolerance = 1 / venue.target_fps + 1 / video_fps(video) + 0.001
            if source['duration_s'] - sampled[-1][1] > tolerance:
                raise ValueError('Incomplete video decoding')
            saved.append(persist(current))
        all_detections = pl.concat([schemas.read(chunks / f'{i:06d}.parquet', 'detections') for i in range(count)])
        _write_detections(all_detections, root / 'detections.parquet')
        meta = {
            'video': str(video),
            'venue_id': venue.venue_id,
            'camera_profile_id': venue.camera_profile_id,
            'frame_width': source['width'],
            'frame_height': source['height'],
            'video_s': source['duration_s'],
            'src_fps': video_fps(video),
            'target_fps': venue.target_fps,
            'model': venue.model,
            'imgsz': venue.imgsz,
            'ball_model': ball_model,
            'ball_model_sha256': fingerprint['ball_model']['sha256'] if ball_weights else None,
            'schema_version': schemas.SCHEMA_VERSION,
            'source_sha256': source['sha256'],
            'context_hash': job.contract['context_hash'],
            'camera_alignment': alignment,
            'camera_registration': registration,
            'created_at': datetime.now(UTC).isoformat(timespec='seconds'),
        }
        Workspace._atomic(root / 'meta.json', canonical(meta))
        # Replay one tracker across the whole source, never one tracker per chunk.
        cli.cmd_track(args, venue)
        if schemas.read(root / 'tracks.parquet', 'tracks').is_empty():
            schemas.write(schemas.empty('state'), root / 'state.parquet', 'state')
            Workspace._atomic(root / 'metrics.json', canonical({}))
            Workspace._atomic(
                root / 'checks.json', canonical({'passed': False, 'critical_errors': ['Нет обработанных позиций']})
            )
        else:
            for command in (cli.cmd_project, cli.cmd_metrics, cli.cmd_check):
                command(args, venue)
        workspace.put_json(
            'cv:complete',
            {
                'chunks': count,
                'duration_ms': duration_ms,
                'source_sha256': source['sha256'],
                'identity_version': identity_version if versioned else None,
            },
        )
        return root
