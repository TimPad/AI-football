import base64
import math
from dataclasses import dataclass
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from aifootball.analytics.exchange import (
    EVENT_KINDS,
    UNITS,
    ExchangeError,
    Limits,
    canonical,
    ensure,
    hash_value,
    load_json,
    read_archive,
    uuid,
    validate_result,
)
from aifootball.analytics.metrics import representative_label
from aifootball.analytics.track_groups import MAX_GAP_S, track_groups
from aifootball.perception import DEFAULT_IDENTITY_VERSION, IDENTITY_VERSIONS, INTERVAL_ROLE_VERSIONS
from aifootball.perception.link_look import LINK_MIN_LOOK, LINK_MIN_LOOK_PTZ
from aifootball.understanding.schema import restrict_to_tracks

# Передачи замерены на 15 кадрах/с; на 10 кадрах/с точность падает 0.78 → 0.70 (scripts/eval_events.py, Ярославль).
# Порог чуть ниже 15: «15 кадров/с» у камер бывает 14.9.
EVENTS_MIN_FPS = 14.5
# Мяч найден реже — модель мяча не подходит этому залу или записи, события не выпускаются.
EVENTS_MIN_BALL_SHARE = 0.3
# Своя модель мяча откалибрована на пороге 0.25 (эталон Ярославля: 87% мячей, 93% детекций верные);
# порог задания 0.1 рассчитан на общую модель COCO.
BALL_MODEL_CONF = 0.25
# Запас за контуром поля, доля ширины кадра: ауты и игра у борта остаются, запасные мячи у скамейки — нет
# (Ярославль: 80 px при ширине 2592, запасные мячи в 190–215 px).
BALL_MARGIN_FRAC = 80 / 2592


def ball_settings(venue, frame_width):
    """Установка для своей модели мяча: замеренные порог и запас, если задание их не задаёт."""
    from dataclasses import replace

    return replace(
        venue,
        conf_ball=max(venue.conf_ball, BALL_MODEL_CONF),
        ball_margin_px=venue.ball_margin_px or round(BALL_MARGIN_FRAC * frame_width),
    )


@dataclass(frozen=True)
class JobContext:
    contract: dict
    files: dict[str, bytes]


def _check_camera_motion(cfg, files, camera):
    """Тип камеры и её файлы в venue.yaml и пакете — как в снимке задания.

    Неподвижная камера: контур поля размечен (pitch_polygon.json), секции camera нет — как в прежних заданиях.
    Поворотная: контура нет (его строит aifootball.venue по гомографии), эталонный кадр обязателен, графика
    трансляции и плашка повтора — те же, что в снимке.
    """
    section = cfg.get('camera')
    if camera.get('motion', 'fixed') == 'fixed':
        ensure('pitch_polygon.json' in files, 'Неполный пакет задания')
        ensure(
            section is None
            and 'replay_badge.png' not in files
            and load_json(files['pitch_polygon.json'], 'pitch_polygon.json')['points_px'] == camera['polygon_px'],
            'CV-геометрия не совпадает со снимком задания',
        )
        return
    ensure(camera['motion'] == 'ptz', 'Неизвестный тип камеры задания')
    badge = camera.get('replay_badge')
    ensure(
        isinstance(section, dict)
        and set(section) <= {'motion', 'overlay', 'replay_badge_xy'}
        and section.get('motion') == 'ptz'
        and section.get('overlay') == camera['overlay']
        and section.get('replay_badge_xy') == (badge['xy'] if badge else None)
        and 'pitch_polygon.json' not in files
        and camera['polygon_px'] is None,
        'Поворотная камера в настройках не совпадает со снимком задания',
    )
    ensure(camera.get('reference_sha256') is not None, 'Поворотной камере нужен эталонный кадр профиля')
    ensure(
        ('replay_badge.png' in files) == (badge is not None)
        and (badge is None or sha256(files['replay_badge.png']).hexdigest() == badge['sha256']),
        'Плашка повтора не совпадает с заданием',
    )


def read_job(path):
    files = read_archive(path, job=True)
    ensure({'job.json', 'venue.yaml', 'homography.json'} <= set(files), 'Неполный пакет задания')
    job = load_json(files['job.json'], 'job.json')
    try:
        ensure(job['contract_version'] == '1', 'Неподдерживаемая версия задания')
        for field in ['job_id', 'match_id']:
            uuid(job[field], field)
        context = job['context']
        camera = context['camera']
        hash_value(job['context_hash'], 'context_hash')
        ensure(sha256(canonical(context)).hexdigest() == job['context_hash'], 'Изменён контекст задания')
        ensure(context['match_id'] == job['match_id'] and context['units'] == UNITS, 'Несогласованное задание')
        cfg = yaml.safe_load(files['venue.yaml'])
        proc = cfg['processing']
        ensure(
            cfg['pitch'] == context['pitch']
            and cfg['venue_id'] == context['hall_id']
            and proc['camera_profile_id'] == camera['id']
            and proc['frame_width'] == camera['frame_width']
            and proc['frame_height'] == camera['frame_height']
            and load_json(files['homography.json'], 'homography.json')['H'] == camera['homography'],
            'CV-геометрия не совпадает со снимком задания',
        )
        _check_camera_motion(cfg, files, camera)
        calibration = load_json(files['calib.json'], 'calib.json') if 'calib.json' in files else None
        ensure(calibration == camera['calibration'], 'CV-геометрия объектива не совпадает')
        # Эталонный кадр профиля: по нему обработчик сверяет, не сдвинута ли камера.
        reference = camera.get('reference_sha256')
        ensure(
            ('reference.jpg' in files) == (reference is not None)
            and (reference is None or sha256(files['reference.jpg']).hexdigest() == reference),
            'Эталонный кадр камеры не совпадает с заданием',
        )
        # Models are selected from the operator's trusted model directory, never arbitrary paths in a job.
        ensure(
            isinstance(proc['model'], str)
            and Path(proc['model']).name == proc['model']
            and proc['model'].endswith('.pt'),
            'Неверное имя модели',
        )
        ensure(not proc.get('ball_model'), 'В этой версии задания используется только детектор игроков')
        return JobContext(job, files)
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        raise ExchangeError('Неверная структура задания') from exc


def video_info(path):
    """Размер и длительность записи. Длительность — конец последнего декодируемого кадра: его метка + шаг по fps.

    Число кадров контейнера для длительности не годится: в загрузках трансляций оно включает кадры с
    отрицательной меткой, которые декодер отбрасывает (запись ВШЭ: 78208 в контейнере, декодируется 78030,
    длительность по ним длиннее записи на 6 с).
    """
    path = Path(path)
    stat = path.stat() if path.exists() else None
    return dict(_video_info(str(path), stat and stat.st_size, stat and stat.st_mtime_ns))


@lru_cache(maxsize=16)
def _video_info(path, size, mtime_ns):
    # Конец записи ищется перемоткой и чтением последних секунд: окна понимания спрашивают его много раз.
    import cv2

    from aifootball.perception.frames import last_frame_time

    cap = cv2.VideoCapture(path)
    try:
        ensure(cap.isOpened(), 'Не открывается исходное видео')
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ensure(fps > 0 and frames > 0 and math.isfinite(fps), 'Не определена длительность видео')
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    last = last_frame_time(Path(path), frames / fps)
    ensure(last is not None, 'Видео не декодируется')
    return {'width': width, 'height': height, 'duration_s': round(last + 1 / fps, 6)}


def file_hash(path):
    hashed = sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            hashed.update(chunk)
    return hashed.hexdigest()


def source_for_job(job, video):
    source = video_info(video)
    camera = job.contract['context']['camera']
    ensure(
        source['width'] == camera['frame_width'] and source['height'] == camera['frame_height'],
        'разрешение видео не соответствует камере задания',
    )
    source['sha256'] = file_hash(video)
    return source


def track_intervals(times, duration, max_gap=1.0):
    times = sorted(set(float(t) for t in times))
    if not times:
        return []
    out = []
    start = previous = times[0]
    for t in times[1:]:
        if t - previous > max_gap:
            # Half-open ranges ending just after the last sample detect simultaneous detections.
            out.append([start, min(duration, previous + 1e-6)])
            start = t
        previous = t
    out.append([start, min(duration, previous + 1e-6)])
    return [pair for pair in out if pair[0] < pair[1]]


def ball_model_path(models, name):
    """Модель мяча — файл .pt внутри доверенной папки моделей оператора (допускается одна подпапка)."""
    parts = Path(name).parts
    ensure(
        isinstance(name, str)
        and name.endswith('.pt')
        and not Path(name).is_absolute()
        and 1 <= len(parts) <= 2
        and all(part not in ('.', '..') for part in parts),
        'Неверное имя модели мяча',
    )
    path = Path(models) / name
    ensure(path.is_file(), f'Нет модели мяча: {name}')
    return path


def ball_events(
    artifacts, venue, state, spans, track_ids, models=None, *, tracks=None, possession_video=None, ownership_log=None
):
    """События по мячу для events.json: (содержимое, предупреждение). Без модели мяча — (None, None).

    Поворотная камера трансляции без своей модели мяча берёт мяч общего детектора игроков: оператор держит
    игру крупно, и мяч находится чаще, чем на неподвижной камере зала (там его recall ~12%). Порог уверенности
    тогда — задания (он рассчитан на общую модель), а годность записи решает та же доля кадров с мячом.
    """
    import polars as pl

    from aifootball import schemas
    from aifootball.analytics.action_evidence import specialist_evidence
    from aifootball.analytics.action_ledger import period_ledger
    from aifootball.analytics.action_review import review_actions
    from aifootball.analytics.events import extract_events, stoppages
    from aifootball.analytics.interceptions import interception_candidates
    from aifootball.analytics.pass_review import review_passes
    from aifootball.analytics.periods import in_period
    from aifootball.analytics.pressure import possession_audit, reconcile
    from aifootball.cli import read_registration
    from aifootball.geometry.registration import detections_to_reference
    from aifootball.perception.ball import ball_owners, process_ball_trajectory
    from aifootball.perception.pressure import pressure_owners
    from aifootball.perception.teams import defending_sides

    meta_path, det_path = Path(artifacts) / 'meta.json', Path(artifacts) / 'detections.parquet'
    meta = load_json(meta_path.read_bytes(), 'meta.json') if meta_path.exists() else {}
    own = bool(meta.get('ball_model'))
    if not det_path.exists() or not (own or (venue.is_ptz and meta.get('model'))):
        return None, None
    name = meta['ball_model'] if own else meta['model']
    sha = (meta.get('ball_model_sha256') if own else None) or (
        file_hash(ball_model_path(models, name)) if models else None
    )
    if not sha:
        return None, 'Передачи не рассчитаны: неизвестна версия модели мяча'
    fps = min(meta.get('target_fps') or 0, meta.get('src_fps') or float('inf'))
    if fps < EVENTS_MIN_FPS:
        return None, f'Передачи не рассчитаны: нужна запись не реже 15 кадров/с, обработано {fps:.1f}'
    detections = schemas.read(det_path, 'detections')
    if tracks is not None:
        detections = detections.with_columns(image_x=(pl.col('x1') + pl.col('x2')) / 2, image_y=pl.col('y2'))
    raw = detections if possession_video is not None else None
    registration = read_registration(Path(artifacts), venue)
    if registration is not None:
        # Рамки поворотной камеры — в пикселях кадра; мяч, как и игроки, переводится в кадр эталона.
        size = (venue.frame_width or meta.get('frame_width'), venue.frame_height or meta.get('frame_height'))
        detections = detections_to_reference(detections, registration, venue.overlay, size)
    if own:
        venue = ball_settings(venue, venue.frame_width or int(meta.get('frame_width') or 0))
    detections = detections.filter((pl.col('cls') != 'ball') | (pl.col('conf') >= venue.conf_ball))
    ball = in_period(process_ball_trajectory(detections, venue, retain_pixels=tracks is not None), spans)
    frames = in_period(detections.select('frame_id', 'ts').unique('frame_id'), spans).height
    share = ball.filter(~pl.col('interpolated')).height / frames if frames else 0.0
    if share < EVENTS_MIN_BALL_SHARE:
        return None, f'Передачи не рассчитаны: мяч найден лишь в {share:.0%} кадров — модель мяча не подходит записи'
    events, candidates, interceptions, ledger = [], [], [], []
    reconstruct = neighbors = measure_contest = measure_restart = measure_flight = None
    if possession_video is not None and tracks is not None and own and registration is not None and models:
        from aifootball.perception.adjacent_frames import adjacent_track
        from aifootball.perception.ball_detect import yolo_predict
        from aifootball.perception.contest_ball import remeasure
        from aifootball.perception.kick_in import CROP, kick_in_track

        @lru_cache(maxsize=2)
        def detector(tile=CROP):
            # Only use the original weights in the operator's models directory.
            try:
                weights = ball_model_path(models, name)
            except ExchangeError:
                return None
            if not weights.resolve().is_relative_to(Path(models).resolve()) or file_hash(weights) != sha:
                return None
            return yolo_predict(weights, tile, venue.conf_ball, 'cpu')

        camera = dict(raw=raw, registration=registration, venue=venue, get_detector=detector)
        reconstruct = partial(kick_in_track, possession_video, **camera)
        neighbors = partial(adjacent_track, possession_video, **camera)
        if (venue.frame_width, venue.frame_height) == (1920, 1080) and venue.H is not None and venue.calib is None:
            from aifootball.perception.lofted_ball import measure_flight as find_flight
            from aifootball.perception.restart_ball import measure_restart as find_restart

            measure_contest = partial(remeasure, possession_video, registration, venue, detector)
            measure_flight = partial(find_flight, possession_video, registration, venue, raw)
            measure_restart = partial(find_restart, possession_video, registration, venue, detector)
    replays = (meta.get('camera_registration') or {}).get('replays', [])
    evidence = specialist_evidence(artifacts, possession_video, spans) if possession_video is not None else None
    for period, span in enumerate(spans, 1):
        part = in_period(state, [span])
        sides = defending_sides(part)
        attack = {sides[0]: venue.length_m, sides[1]: 0.0} if sides else None
        span_ball = in_period(ball, [span])
        changes = []
        stops = None
        owners = initial = ball_owners(span_ball, part)
        if possession_video is not None or ownership_log is not None:
            stops = stoppages(part, venue.length_m, venue.width_m, span_ball)
        if possession_video is not None and tracks is not None:
            owners, changes = pressure_owners(
                possession_video, span_ball, part, owners, tracks, raw, registration, venue, [*stops, *replays]
            )
        span_events = extract_events(span_ball, part, venue.length_m, venue.width_m, attack, owners=owners, stops=stops)
        extra = []
        if changes:
            original = extract_events(
                span_ball, part, venue.length_m, venue.width_m, attack, owners=initial, stops=stops
            )
            # reconcile intentionally returns only inputs needed by the original detectors.
            # Preserve the other evidence without feeding it back into the pass detector.
            extra = [e for e in original if e['kind'] in ('save', 'shot_block')]
            extra.extend(e for e in span_events if e['kind'] == 'carry')
            span_events = reconcile(original, span_events, changes)
        pass_changes = []
        if possession_video is not None and tracks is not None:
            span_events, owners, pass_changes = review_passes(
                possession_video,
                span_ball,
                part,
                owners,
                tracks,
                registration,
                venue,
                span_events,
                [*stops, *replays],
                reconstruct=reconstruct,
                neighbors=neighbors,
            )
        if ownership_log is not None:
            audit = possession_audit(span, span_ball, owners, changes, span_events, [*stops, *replays])
            if possession_video is not None:
                audit['pass_changes'] = pass_changes
            ownership_log.append(audit)
        touches = []
        if tracks is not None:
            touches = [
                e
                for e in interception_candidates(span_ball, part, tracks, span_events, replays)
                if e['track_id'] in track_ids and e['opponent_track_id'] in track_ids
            ]
            interceptions.extend(touches)
        if possession_video is not None:
            if changes:
                releases = {(e['opponent_track_id'], e['opponent_s']) for e in span_events if e['kind'] == 'recovery'}
                extra.extend(
                    e
                    for e in original
                    if (e['track_id'], e['start_s']) in releases
                    and (e['kind'] == 'turnover' or e['kind'] == 'duel' and not e['success'])
                )
            rows = period_ledger(
                period,
                owners,
                part,
                span_events + extra,
                touches,
                track_ids,
                attack,
                venue.length_m,
                venue.width_m,
                stops,
                replays,
            )
            if tracks is not None:
                rows = review_actions(
                    rows,
                    period,
                    span_ball,
                    part,
                    tracks,
                    owners,
                    attack,
                    venue.length_m,
                    venue.width_m,
                    stops,
                    replays,
                    track_ids,
                    raw,
                    evidence[period - 1] if evidence is not None else None,
                    touches,
                    registration=registration,
                    venue=venue,
                    measure_contest=measure_contest,
                    measure_restart=measure_restart,
                    measure_flight=measure_flight,
                    pressure_changes=changes,
                )
            ledger.extend(rows)
        for e in span_events:
            if e['kind'] == 'shot' and e['team'] in ('A', 'B'):
                # Публикуются как приблизительные кандидаты, без автоматического определения голов.
                candidate = {
                    'kind': 'shot',
                    'team': e['team'],
                    'start_s': round(float(e['start_s']), 3),
                    'on_target': e['on_target'],
                    'confidence': round(float(e['confidence']), 2),
                }
                if e['track_id'] in track_ids:
                    candidate['track_id'] = int(e['track_id'])
                if None not in e['start_xy']:
                    candidate['start_xy'] = [round(float(v), 2) for v in e['start_xy']]
                candidates.append(candidate)
                continue
            recipient = e.get('recipient_track_id')
            if (
                e['kind'] not in EVENT_KINDS
                or e['track_id'] not in track_ids
                or (recipient is not None and recipient not in track_ids)
                or None in (*e['start_xy'], *e['end_xy'])
            ):
                continue
            events.append(
                {
                    'kind': e['kind'],
                    'track_id': int(e['track_id']),
                    'team': e['team'],
                    'start_s': round(float(e['start_s']), 3),
                    'end_s': round(float(e['end_s']), 3),
                    'start_xy': [round(float(v), 2) for v in e['start_xy']],
                    'end_xy': [round(float(v), 2) for v in e['end_xy']],
                    'recipient_track_id': None if recipient is None else int(recipient),
                    'success': bool(e['success']),
                    'confidence': round(float(e['confidence']), 2),
                }
            )
    events.sort(key=lambda e: e['start_s'])
    candidates.sort(key=lambda e: e['start_s'])
    return {
        'schema_version': '1',
        'ball': {'model': name, 'sha256': sha, 'frames_with_ball': round(share, 3)},
        'kinds': list(EVENT_KINDS),
        **({'ledger': ledger} if possession_video is not None else {}),
        'events': events,
        'candidates': candidates,
        **({'interceptions': sorted(interceptions, key=lambda e: e['start_s'])} if tracks is not None else {}),
    }, None


def appearance(video_path, tracks, venue, artifacts, track_ids, frame_size, models=None):
    """Признаки фрагментов для разметки в кабинете: (looks, frames, предупреждение).

    looks — {трек: (цвет base64, SigLIP 2 base64 или None)}: цвет упорядочивает подсказки похожих фрагментов, среднее
    SigLIP 2 нужно модели матча кабинета. frames — {трек: векторы SigLIP 2 по кадрам (k, 768) float32}, пусто без
    весов: по ним обработчик собирает группы похожих фрагментов (analytics/track_clusters), а человек их называет.
    """
    import numpy as np
    import polars as pl

    from aifootball.analytics.people import mean_feature
    from aifootball.cli import read_registration
    from aifootball.geometry.registration import frame_homographies
    from aifootball.perception import appearance as features
    from aifootball.perception import person_crops

    registration = read_registration(Path(artifacts), venue)
    usable = set(frame_homographies(registration)) if registration is not None else None
    picks = person_crops.pick_frames(
        tracks.filter(pl.col('track_id').is_in(sorted(track_ids))), frame_size, usable, venue.overlay
    )
    embed = features.siglip_embedder(models)
    looks, frames = {}, {}
    for tid, images in person_crops.extract_crops(Path(video_path), picks).items():
        colour = mean_feature([features.color_feature(i) for i in images])
        if colour is None:
            continue
        vectors = np.stack(embed(images)).astype(np.float32) if embed else None
        vector = mean_feature(list(vectors)) if vectors is not None else None
        looks[tid] = (features.encode(colour), features.encode_embedding(vector) if vector is not None else None)
        if vectors is not None:
            frames[tid] = vectors
    warning = None
    if models is not None and embed is None and looks:
        warning = 'Признак SigLIP фрагментов не рассчитан: нет весов в models/hf — модель матча в кабинете недоступна'
    return looks, frames, warning


def save_appearance_frames(path: Path, frames: dict) -> None:
    """Векторы SigLIP 2 по кадрам для второго этапа групп: track_id (int32) по строке и emb (float16, N×768)."""
    import numpy as np

    ids = sorted(frames)
    np.savez_compressed(
        path,
        track_id=np.concatenate([np.full(len(frames[tid]), tid, np.int32) for tid in ids]),
        emb=np.concatenate([frames[tid] for tid in ids]).astype(np.float16),
    )


def chain_settings(venue) -> dict:
    """Склейка фрагментов в цепочки: паузы до MAX_GAP_S; на трансляции проверка по внешности строже.

    Трансляция рвёт трек на паузе наблюдения дольше 1 с (perception.track), поэтому связок у неё больше. Склейка
    только через паузы до 1 с теряла больше половины верных связок; паузы до 20 с с порогом LINK_MIN_LOOK_PTZ на
    JWH и РЕХАБ дали меньше связок между разными людьми и больше верных (perception.link_look).
    """
    return {'max_gap_s': MAX_GAP_S, 'min_look': LINK_MIN_LOOK_PTZ if venue.is_ptz else LINK_MIN_LOOK}


def package_result(
    job_path,
    video_path,
    artifacts,
    output_path,
    *,
    halves=None,
    partial_recording=False,
    understanding=None,
    evidence_files=None,
    models=None,
    scoreboard=None,
    goal_ball_model=None,
    experimental_possession=False,
    opponent_request=None,
    pass_author_request=None,
):
    from tempfile import TemporaryDirectory

    import polars as pl

    from aifootball import schemas
    from aifootball.analytics.checks import phase1_checks
    from aifootball.analytics.periods import find_halves, in_period, parse_halves
    from aifootball.analytics.report_data import assign_goalkeeper_teams, build_report, heatmap_seconds, thumb_request
    from aifootball.analytics.track_clusters import cluster_fragments
    from aifootball.geometry.camera_drift import alignment_messages, apply_alignment
    from aifootball.geometry.registration import registration_messages
    from aifootball.report.frames import grab_images
    from aifootball.report.track_review import track_storyboards
    from aifootball.venue import load_venue

    ensure(
        not goal_ball_model or (scoreboard and experimental_possession and models),
        'Для --goal-ball-model нужны --scoreboard, --experimental-possession и --models',
    )
    job = read_job(job_path)
    source = source_for_job(job, video_path)
    artifacts, output_path = Path(artifacts), Path(output_path)
    state = schemas.read(artifacts / 'state.parquet', 'state')
    tracks = schemas.read(artifacts / 'tracks.parquet', 'tracks')
    ensure(not state.is_empty() and not tracks.is_empty(), 'Нет обработанных позиций')
    with TemporaryDirectory(prefix='aifootball-cv-') as temporary:
        root = Path(temporary)
        for name, raw in job.files.items():
            (root / name).write_bytes(raw)
        venue = load_venue(root)
    meta_path = artifacts / 'meta.json'
    meta = load_json(meta_path.read_bytes(), 'meta.json') if meta_path.exists() else {}
    sources_path = artifacts / 'track-sources.json'
    sources = load_json(sources_path.read_bytes(), sources_path.name) if sources_path.exists() else {}
    identity_version = sources.get('identity_version', meta.get('identity_version'))
    interval_roles = identity_version in INTERVAL_ROLE_VERSIONS
    alignment = meta.get('camera_alignment')
    registration = meta.get('camera_registration')
    venue = apply_alignment(venue, alignment)
    times = tracks['ts'].unique().sort().to_list()
    steps = [b - a for a, b in zip(times, times[1:]) if 0 < b - a <= 1]
    step = sorted(steps)[len(steps) // 2] if steps else 1 / venue.target_fps
    end = min(source['duration_s'], times[-1] + step)
    spans = parse_halves(halves, source['duration_s']) if halves else find_halves(tracks, state)
    spans = [(a, min(b, end)) for a, b in spans] if spans else [(times[0], end)]
    ensure(all(b > a for a, b in spans), 'Нет данных внутри выбранных периодов')
    context = job.contract['context']
    report = build_report(
        state,
        tracks,
        venue,
        spans,
        {'A': context['teams']['home']['name'], 'B': context['teams']['away']['name']},
        source['duration_s'],
        interval_roles=interval_roles,
    )
    report['pitch']['orientation'] = 'camera'
    report['match']['video_duration_estimated'] = False
    if scoreboard is not None:
        # Голы с табло трансляции: по шаблону её оформления; итог сверяется со счётом протокола на сайте.
        from aifootball.perception.scoreboard import load_overlay, scoreboard_from_video

        report['scoreboard'] = scoreboard_from_video(
            Path(video_path),
            load_overlay(Path(scoreboard)),
            (source['width'], source['height']),
            (registration or {}).get('replays', []),
            spans,
        )
    primary = report['periods'][0]
    # Uniform physical orientation makes maps summable across fragments and halves.
    for period in report['periods']:
        part = in_period(state, period['spans'])
        for player in period['players']:
            player['heatmap_s'] = heatmap_seconds(
                part.filter(pl.col('track_id') == player['track_id']), venue.length_m, venue.width_m
            )
        for team, values in period['teams'].items():
            values['heatmap_s'] = heatmap_seconds(
                part.filter((pl.col('team') == team) & (pl.col('role') == 'player')), venue.length_m, venue.width_m
            )
    normalize_report(report)
    normalized = in_period(state, spans)
    if not interval_roles:
        normalized = assign_goalkeeper_teams(normalized, spans, venue.length_m)
    known = {p['track_id']: p for p in primary['players']}
    indexed = []
    requests = {}
    review_joins = meta.get('tracker_review_joins')
    if not isinstance(review_joins, dict):
        review_joins = {}
    for (tid,), group in normalized.group_by('track_id', maintain_order=True):
        player = known.get(tid)
        if player:
            role, team = player['role'], player['team']
        elif interval_roles:
            role, team = representative_label(group)
        else:
            role, team = group['role'].mode().first(), group['team'].mode().first()
        if role not in ('player', 'goalkeeper', 'referee'):
            role = 'unknown'
        if team not in ('A', 'B'):
            team = None
        intervals = track_intervals(group['ts'].to_list(), source['duration_s'])
        if not intervals:
            continue
        request = thumb_request(tracks, tid)
        if request:
            requests[str(tid)] = request
        indexed.append(
            {
                'track_id': tid,
                'team': team,
                'role': role,
                'intervals': intervals,
                'thumb': None,
                'has_metrics': tid in known,
            }
        )
        join = review_joins.get(str(tid))
        if (
            type(join) in (float, int)
            and join > intervals[0][0]
            and any(start <= join < end for start, end in intervals)
        ):
            indexed[-1]['review_join_s'] = join
    images = grab_images(Path(video_path), requests)
    playable = {t['track_id'] for t in indexed if t['team'] and t['role'] in ('player', 'goalkeeper')}
    # Показатели коротких фрагментов — только у фрагментов игроков и вратарей индекса, команда — как в индексе.
    team_of = {t['track_id']: t['team'] for t in indexed}
    for period in report['periods']:
        period['fragments'] = [
            {**f, 'team': team_of[f['track_id']]} for f in period.get('fragments', []) if f['track_id'] in playable
        ]
    looks, frames, look_warning = appearance(
        video_path, tracks, venue, artifacts, playable, (source['width'], source['height']), models
    )
    for track in indexed:
        if track['track_id'] in looks:
            colour, embedding = looks[track['track_id']]
            track['appearance'] = colour
            if embedding:
                track['embedding'] = embedding
    # Группы похожих фрагментов игроков и вратарей: человек называет группу, а не каждый фрагмент.
    clusters = cluster_fragments([t for t in indexed if t['track_id'] in playable], frames)
    for track in indexed:
        if track['track_id'] in clusters:
            track['cluster'], track['cluster_fit'] = clusters[track['track_id']]
    if frames:
        save_appearance_frames(artifacts / 'appearance-frames.npz', frames)
    files = {}
    for track in indexed:
        image = images.get(str(track['track_id']))
        if image:
            name = f'thumbs/{track["track_id"]}.jpg'
            files[name] = base64.b64decode(image.split(',', 1)[1])
            track['thumb'] = name
    checked = phase1_checks(state, venue.length_m, venue.width_m)
    partial = partial_recording or report['match']['processed_s'] < source['duration_s'] - max(1, step * 2)
    ownership_log = [] if experimental_possession else None
    events, events_warning = ball_events(
        artifacts,
        venue,
        normalized,
        spans,
        {t['track_id'] for t in indexed},
        models,
        tracks=tracks,
        possession_video=Path(video_path) if experimental_possession else None,
        ownership_log=ownership_log,
    )
    if events is not None and 'ledger' in events:
        from aifootball.cli import read_registration
        from aifootball.processor.recovery import build_recovery

        board = report.get('scoreboard')
        camera = read_registration(artifacts, venue)
        weights = ball_model_path(models, goal_ball_model) if goal_ball_model else None
        if weights:
            ensure(camera is not None, 'Для поиска мяча у голов нужна привязка поворотной камеры')
            ensure(weights.resolve().is_relative_to(Path(models).resolve()), 'Модель вне папки оператора')
        events['ledger'], events['recovery'] = build_recovery(
            ledger=events['ledger'],
            state=normalized,
            tracks=tracks,
            spans=spans,
            index={t['track_id']: t for t in indexed},
            venue=venue,
            board=board,
            replays=(registration or {}).get('replays', []),
            registration=camera,
            video=Path(video_path),
            weights=weights,
            raw=schemas.read(artifacts / 'detections.parquet', 'detections') if camera is not None else None,
        )
    if ownership_log:
        report['possession_review'] = {
            'method': 'pressure-v5',
            'periods': ownership_log,
            'caveat': 'Владение оценено по времени игры с известной командой мяча. Выигранные единоборства требуют видеопроверки.',
        }
    camera_warnings, camera_errors = alignment_messages(alignment)
    ptz_warnings, ptz_errors = registration_messages(registration)
    camera_warnings, camera_errors = camera_warnings + ptz_warnings, camera_errors + ptz_errors
    warnings = (
        (['Частичная запись или неполное покрытие обработки'] if partial else [])
        + ([events_warning] if events_warning else [])
        + ([look_warning] if look_warning else [])
        + camera_warnings
    )
    errors = ([] if checked['passed'] else ['Проверки координат/скоростей не пройдены']) + camera_errors
    checks = {
        **checked,
        'passed': checked['passed'] and not camera_errors,
        'critical_errors': errors,
        'partial': partial,
        'warnings': warnings,
    }
    if alignment:
        checks['camera_alignment'] = {
            k: alignment[k] for k in ('status', 'shift_px', 'error_if_uncorrected_m', 'moved_at_s') if k in alignment
        }
    if registration:
        checks['camera_registration'] = {
            k: registration[k] for k in ('share', 'replays', 'keyframes') if k in registration
        }
    # Кандидаты-игроки: склейка по тем же команде и роли, что в индексе (их видит проверка в кабинете).
    labels = pl.DataFrame(
        {
            'track_id': [t['track_id'] for t in indexed],
            'team_index': [t['team'] for t in indexed],
            'role_index': [t['role'] for t in indexed],
        },
        schema={'track_id': normalized.schema['track_id'], 'team_index': pl.String, 'role_index': pl.String},
    )
    journal = []
    if identity_version in IDENTITY_VERSIONS:
        from aifootball.analytics.identity_links import track_groups as identity_groups

        if interval_roles:
            # Keep true boundaries for the mixed-label veto in track_groups.
            # The single-label package index is an operator hint, not evidence.
            labelled = normalized.join(labels.select('track_id'), on='track_id', how='semi', maintain_order='left')
        else:
            labelled = normalized.join(labels, on='track_id').with_columns(
                team=pl.col('team_index'), role=pl.col('role_index')
            )

        groups = identity_groups(
            labelled,
            venue.width_m,
            min_gap=venue.max_gap_s,
            speed=venue.max_physical_speed,
            bench=venue.bench,
            fragments=sources.get('fragments'),
            journal=journal,
        )
    else:
        labelled = normalized.join(labels, on='track_id').with_columns(
            team=pl.col('team_index'), role=pl.col('role_index')
        )
        bounds = {t['track_id']: (t['intervals'][0][0], t['intervals'][-1][1]) for t in indexed}
        # Связки по движению проверяются по внешности на концах фрагментов (perception.link_look); без весов SigLIP —
        # только по движению, как раньше (предупреждение о весах уже есть у признаков фрагментов).
        from aifootball.perception.appearance import siglip_embedder
        from aifootball.perception.link_look import link_checker

        embed = siglip_embedder(models)
        look = link_checker(Path(video_path), tracks, embed) if embed is not None else None
        groups = track_groups(labelled, venue.width_m, bounds=bounds, look=look, **chain_settings(venue))
    for name, value in [
        ('report.json', report),
        ('checks.json', checks),
    ]:
        files[name] = canonical(value)
    if events is not None:
        files['events.json'] = canonical(events)
    if understanding is not None:
        ensure(isinstance(evidence_files, dict) and len(evidence_files) <= 500, 'Неверный реестр доказательств')
        ensure(
            all(isinstance(raw, bytes) and len(raw) <= 512 * 1024 for raw in evidence_files.values()),
            'Размер доказательства',
        )
        ensure(not (set(files) & set(evidence_files)), 'Конфликт имён доказательств')
        # Окна видят и короткие треки, которые пакет отбрасывает; ссылки сужаются до индекса пакета.
        understanding = restrict_to_tracks(understanding, {track['track_id'] for track in indexed})
        evidence_files = {
            path: raw for path, raw in evidence_files.items() if path in {e['path'] for e in understanding['evidence']}
        }
        files.update(evidence_files)
        files['understanding.json'] = canonical(understanding)
        ensure(len(files['understanding.json']) <= 8 * 1024 * 1024, 'Размер understanding.json')
    else:
        ensure(not evidence_files, 'Доказательства требуют understanding')
    budget = max(0, min(120, Limits().files - len(files) - 2))
    # Show interruptions first, then the longest continuous tracks. A ZIP can also omit the optional sheets.
    review_tracks = sorted(
        (t for t in indexed if t['track_id'] in playable),
        key=lambda t: (
            'review_join_s' not in t,
            len(t['intervals']) == 1,
            -sum(end - start for start, end in t['intervals']),
            t['track_id'],
        ),
    )[:budget]
    index_by_id = {track['track_id']: track for track in indexed}
    for tid, (jpg, timestamps) in track_storyboards(Path(video_path), tracks, review_tracks).items():
        files[f'thumbs/{tid}-review.jpg'] = jpg
        index_by_id[tid]['review_frames'] = timestamps
    files['track-index.json'] = canonical({'tracks': indexed, 'groups': groups})
    version = '3' if events is not None else '2' if understanding is not None else '1'
    processor = {'name': 'aifootball', 'version': '0.1.0', 'model': venue.model}
    if isinstance(meta.get('tracker'), dict):
        processor['tracking'] = meta['tracker']
        if identity_version in IDENTITY_VERSIONS:
            processor['tracking'] = dict(meta['tracker'], identity_version=identity_version)
    if events is not None:
        processor['ball_model'] = events['ball']['model']
    manifest = {
        'contract_version': version,
        'run_id': str(uuid4()),
        'job_id': job.contract['job_id'],
        'match_id': job.contract['match_id'],
        'context_hash': job.contract['context_hash'],
        'camera_profile_id': context['camera']['id'],
        'primary_period_key': primary['key'],
        'source_video': source,
        'processor': processor,
        'units': UNITS,
        'files': {name: {'size': len(raw), 'sha256': sha256(raw).hexdigest()} for name, raw in files.items()},
    }
    files['manifest.json'] = canonical(manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(output_path.name + '.' + uuid4().hex + '.tmp')
    try:
        with ZipFile(staging, 'w', compression=ZIP_DEFLATED) as archive:
            for name, raw in sorted(files.items()):
                archive.writestr(name, raw)
        validate_result(staging)
        created = []
        try:
            if opponent_request is not None:
                opponent_request.save(package=staging, video=video_path, artifacts=artifacts)
                created.append(opponent_request.output)
            if pass_author_request is not None:
                pass_author_request.save(
                    job=job_path,
                    package=staging,
                    video=video_path,
                    artifacts=artifacts,
                    opponents=opponent_request.output if opponent_request is not None else None,
                )
                created.append(pass_author_request.output)
            staging.replace(output_path)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    finally:
        staging.unlink(missing_ok=True)
    if identity_version in IDENTITY_VERSIONS:
        schemas.write_json(
            {'version': 1, 'run_id': manifest['run_id'], 'identity_version': identity_version, 'decisions': journal},
            output_path.with_name(output_path.name + '.track-groups.json'),
        )
    print(f'Пакет результата: {output_path}; фрагментов: {len(indexed)}; качество: {checked["passed"]}')
    return output_path


def artifacts_origin(job, prior):
    """Отпечаток контекста, под которым получены артефакты, когда с тех пор изменился только состав.

    Зрение состав не использует: треки, позиции и мяч считаются по видео, камере и площадке. Поэтому артефакты
    прежнего задания того же матча можно перепаковать под новое, если задания совпадают во всём, кроме игроков
    (матч ВШЭ Ю — JWH 22.11.2026: из состава убрали двух игроков после обработки). Происхождение артефактов
    по-прежнему подтверждает их meta.json — отпечаток прежнего задания, а не нового.
    """
    old, new = prior.contract['context'], job.contract['context']
    ensure(
        {k: v for k, v in old.items() if k != 'rosters'} == {k: v for k, v in new.items() if k != 'rosters'}
        and {n: raw for n, raw in prior.files.items() if n != 'job.json'}
        == {n: raw for n, raw in job.files.items() if n != 'job.json'},
        'Прежнее задание отличается не только составом',
    )
    return prior.contract['context_hash']


def process_job(
    job_path,
    video_path,
    output_path,
    *,
    models=Path('models'),
    artifacts=None,
    artifacts_job=None,
    halves=None,
    partial_recording=False,
    understand=False,
    work_dir=None,
    resume=False,
    vlm_mode='native',
    vlm_max_requests=200,
    vlm_max_input_tokens=300_000,
    vlm_max_output_tokens=100_000,
    analysis_scope='unknown',
    ball_model=None,
    tracker='identity',
    identity_version=DEFAULT_IDENTITY_VERSION,
    reid_features=None,
    kit_features=None,
    scoreboard=None,
    goal_ball_model=None,
    experimental_possession=False,
    opponent_config=None,
    opponent_output=None,
    pass_author_config=None,
    pass_author_output=None,
):
    from aifootball.processor.cv import run_cv
    from aifootball.processor.workspace import Workspace

    ensure(
        not resume or (work_dir is not None and (Path(work_dir) / 'workspace.json').exists()),
        'resume requires an existing --work-dir workspace',
    )
    ensure(artifacts_job is None or artifacts is not None, '--artifacts-job задаётся вместе с --artifacts')
    ensure(
        vlm_mode in ('native', 'frames')
        and analysis_scope in ('full_match', 'continuous_excerpt', 'highlights', 'unknown'),
        'Неверные параметры понимания',
    )
    ensure(
        all(
            type(value) is int and value >= 0
            for value in (vlm_max_requests, vlm_max_input_tokens, vlm_max_output_tokens)
        ),
        'Неверный бюджет обработки',
    )
    ensure(opponent_output is None or opponent_config is not None, '--opponent-output требует --opponent-config')
    client = None
    if understand:
        import shutil

        from aifootball.processor.qwen import QwenClient, QwenConfig

        client = QwenClient(QwenConfig.from_env())
        ensure(bool(shutil.which('ffmpeg') and shutil.which('ffprobe')), 'Требуется FFmpeg/ffprobe')
    job = read_job(job_path)
    source = source_for_job(job, video_path)
    ensure(
        ball_model is None or artifacts is None,
        '--ball-model задаётся при обработке видео; у артефактов модель записана в meta.json',
    )
    origin = None
    if artifacts is not None:
        ensure(
            reid_features is None and kit_features is None and identity_version == DEFAULT_IDENTITY_VERSION,
            'При --artifacts используются готовые треки. Версию и признаки задают только при новом расчёте',
        )
        meta = load_json((Path(artifacts) / 'meta.json').read_bytes(), 'meta.json')
        origin = (
            job.contract['context_hash'] if artifacts_job is None else artifacts_origin(job, read_job(artifacts_job))
        )
        ensure(
            meta.get('camera_profile_id') == job.contract['context']['camera']['id']
            and meta.get('source_sha256') == source['sha256']
            and meta.get('context_hash') == origin,
            'Артефакты не подтверждают происхождение камеры/видео/контекста задания',
        )
    opponent_request = None
    if opponent_config is not None:
        from aifootball.processor.opponents import OpponentRequest

        opponent_request = OpponentRequest.load(
            opponent_config,
            opponent_output if opponent_output is not None else Path(output_path).with_suffix('.opponents.json'),
            package=output_path,
            artifact_context_hash=origin,
        )
        experimental_possession = True
    ensure(
        pass_author_output is None or pass_author_config is not None,
        '--pass-author-output требует --pass-author-config',
    )
    pass_author_request = None
    if pass_author_config is not None:
        from aifootball.processor.pass_authors import PassAuthorRequest

        pass_author_request = PassAuthorRequest.load(
            pass_author_config,
            pass_author_output
            if pass_author_output is not None
            else Path(output_path).with_suffix('.pass-authors.json'),
            package=output_path,
            artifact_context_hash=origin,
        )
        ensure(
            opponent_request is None or pass_author_request.output != opponent_request.output,
            'Выберите разные файлы отчётов',
        )
        experimental_possession = True
    if artifacts is not None and not understand:
        return package_result(
            job_path,
            video_path,
            artifacts,
            output_path,
            halves=halves,
            partial_recording=partial_recording,
            models=models,
            scoreboard=scoreboard,
            goal_ball_model=goal_ball_model,
            experimental_possession=experimental_possession,
            opponent_request=opponent_request,
            pass_author_request=pass_author_request,
        )
    work = Path(work_dir) if work_dir is not None else Path(output_path).parent / ('processor-' + uuid4().hex)
    ensure(
        not (work_dir is not None and (work / 'workspace.json').exists() and not resume),
        'Existing work-dir requires --resume',
    )
    workspace = Workspace(work, {'source': source['sha256'], 'context_hash': job.contract['context_hash']})
    with workspace.exclusive():
        root = (
            Path(artifacts)
            if artifacts is not None
            else run_cv(
                Path(job_path),
                Path(video_path),
                workspace,
                models=Path(models),
                ball_model=ball_model,
                tracker=tracker,
                identity_version=identity_version,
                reid_features=reid_features,
                kit_features=kit_features,
            )
        )
        understanding = None
        evidence = None
        if understand:
            from aifootball.processor.budget import Budget
            from aifootball.processor.understand import run_understanding

            budget = Budget(
                workspace,
                max_requests=vlm_max_requests,
                max_input_tokens=vlm_max_input_tokens,
                max_output_tokens=vlm_max_output_tokens,
            )
            understanding, evidence = run_understanding(
                job,
                Path(video_path),
                root,
                workspace,
                client=client,
                budget=budget,
                mode=vlm_mode,
                analysis_scope=analysis_scope,
            )
        return package_result(
            job_path,
            video_path,
            root,
            output_path,
            halves=halves,
            partial_recording=partial_recording,
            understanding=understanding,
            evidence_files=evidence,
            models=models,
            scoreboard=scoreboard,
            goal_ball_model=goal_ball_model,
            experimental_possession=experimental_possession,
            opponent_request=opponent_request,
            pass_author_request=pass_author_request,
        )


def normalize_report(report):
    """Translate legacy report missingness into the strict exchange contract."""
    metrics = ['observed_s', 'distance_m', 'm_per_min', 'hsr_m', 'sprints', 'vmax_ms', 'heatmap_s']
    for period in report['periods']:
        for player in period['players']:
            notes = player.setdefault('metric_notes', {})
            for key in metrics:
                if player.get(key) is None:
                    notes[key] = (
                        'Нет устойчивых измерений скорости' if key == 'vmax_ms' else 'Недостаточно наблюдений фрагмента'
                    )
        for team in period['teams'].values():
            notes = team.setdefault('metric_notes', {})
            if not team.get('observed_s'):
                team['low_data'] = True
                for key in metrics + ['width_m', 'depth_m', 'compactness_m2']:
                    team[key] = None
                    notes[key] = 'Нет наблюдений команды'
            else:
                for key in metrics + ['width_m', 'depth_m', 'compactness_m2']:
                    if key in team and team[key] is None:
                        notes[key] = 'Недостаточно наблюдений команды'
