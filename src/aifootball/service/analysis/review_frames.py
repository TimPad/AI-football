"""Build pages of frames using the original track boxes and video timestamps."""

from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from statistics import median

from aifootball.service.analysis.storage import review_video
from aifootball.service.errors import DomainError

PAGE_SIZE = 48  # 24 с трека на страницу; кадр ~18 мс, страница < 1 с (замер «Мархур» 30.11)
BOX = ('x1', 'y1', 'x2', 'y2')
BOX_NEAR_S = 0.4  # рамка игрока для кадра момента: ближайшая в этих пределах


def review_folder(root: Path, storage_key: str) -> Path:
    return root / 'track-review' / storage_key


def source_for_review(settings, run) -> Path | None:
    fingerprint = run.manifest['source_video']['sha256']
    uploaded = review_video(review_folder(settings.attachment_root, run.storage_key), fingerprint)
    return uploaded or review_video(settings.analysis_review_video_root, fingerprint)


def _track_rows(settings, run, track):
    import polars as pl

    coordinates = review_folder(settings.attachment_root, run.storage_key) / 'tracks.parquet'
    if not coordinates.is_file() or not track['intervals']:
        return None

    spans = track['intervals']
    source_id = track.get('split_from', track['track_id'])
    bounds = run.manifest['source_video']
    rows = (
        pl.scan_parquet(coordinates)
        .filter(
            (pl.col('track_id') == source_id)
            & pl.any_horizontal([pl.col('ts').is_between(start, end, closed='left') for start, end in spans])
            & pl.all_horizontal([pl.col(col).is_finite() for col in BOX])
        )
        .select(
            'ts',
            *[pl.col(col).clip(0, bounds['width'] - 1) for col in ('x1', 'x2')],
            *[pl.col(col).clip(0, bounds['height'] - 1) for col in ('y1', 'y2')],
        )
        .filter((pl.col('x2') - pl.col('x1') >= 2) & (pl.col('y2') - pl.col('y1') >= 2))
        .sort('ts')
        .unique(subset='ts', maintain_order=True)
        .collect()
    )
    return None if rows.is_empty() else rows


def read_track_boxes(settings, run, track):
    rows = _track_rows(settings, run, track)
    if rows is None:
        return None
    source = run.manifest['source_video']
    times = rows['ts'].to_list()
    steps = [b - a for a, b in zip(times, times[1:]) if 0 < b - a <= 0.35]
    hold = min(0.35, median(steps) * 0.95) if steps else 0.04
    return {
        'hold_s': hold,
        'boxes': [
            (
                at,
                round(x1 / source['width'], 6),
                round(y1 / source['height'], 6),
                round(x2 / source['width'], 6),
                round(y2 / source['height'], 6),
            )
            for at, x1, y1, x2, y2 in rows.select('ts', *BOX).iter_rows()
        ],
    }


def read_review_frames(settings, run, track, page, dense, near_s):
    from aifootball.report.frames import grab_images

    track_rows = _track_rows(settings, run, track)
    video = source_for_review(settings, run) if track_rows is not None else None
    if video is None:
        return None
    all_times = track_rows['ts'].to_list()
    if dense:
        indexes = list(range(len(all_times)))
    else:
        indexes = [0]
        for i, at in enumerate(all_times[1:], 1):
            if at - all_times[indexes[-1]] >= 0.5 or i == len(all_times) - 1:
                indexes.append(i)

    times = [all_times[i] for i in indexes]
    pages = (len(times) + PAGE_SIZE - 1) // PAGE_SIZE
    if near_s is not None:
        page = min(bisect_left(times, near_s), len(times) - 1) // PAGE_SIZE + 1
    page = min(page, pages)
    first = (page - 1) * PAGE_SIZE
    # Include the actual previous frame even when the first choice is at a page boundary.
    selected = set(indexes[first : first + PAGE_SIZE])
    if dense and first:
        selected.add(first - 1)
    requests = {}
    for i in sorted(selected):
        row = track_rows.row(i, named=True)
        requests[str(i)] = {'kind': 'review', 'ts': row['ts'], 'box': [row[col] for col in BOX]}
    try:
        images = grab_images(video, requests)
    except (OSError, ValueError):
        raise DomainError('review_frames', 'Не удалось открыть запись для раскадровки', status=503) from None

    def frame(i):
        image = images.get(str(i))
        return {'at_s': all_times[i], 'image': image} if image else None

    frames = [frame(i) for i in indexes[first : first + PAGE_SIZE]]
    return {
        'frames': [item for item in frames if item is not None],
        'previous': frame(first - 1) if dense and first else None,
        'page': page,
        'pages': pages,
    }


THUMB_GAP_S = 0.5
# Раскраска кадров: столько кадров на трек, не чаще шага — граница части точна до половины шага (трек до 48 с —
# ±0,25 с). Редкий кадр требует перемотки записи: замер 1.12 на ВШЭ Ю — трек 6–8 с (медиана) за 0,3–0,5 с,
# самые длинные (1,5–2,5 мин, 96 кадров) за 3,4–6,3 с.
PAINT_FRAMES = 96
PAINT_STEP_S = 0.5


def paint_indexes(times: list[float], limit: int = PAINT_FRAMES, step_min: float = PAINT_STEP_S):
    """Номера кадров раскраски: равномерно по времени наблюдения (паузы трека не считаются), первый кадр после
    паузы и последний кадр трека — всегда. Возвращает (номера, шаг)."""
    n = len(times)
    if n <= 1:
        return list(range(n)), step_min
    observed = sum(b - a for a, b in zip(times, times[1:]) if b - a <= THUMB_GAP_S)
    step = max(step_min, observed / (limit - 1))
    picks, since = [0], 0.0
    for i in range(1, n):
        gap = times[i] - times[i - 1]
        since += gap if gap <= THUMB_GAP_S else step
        if since >= step - 1e-9:
            picks.append(i)
            since = 0.0
    if picks[-1] != n - 1:
        picks.append(n - 1)
    if len(picks) > limit:
        # Много пауз: каждая добавляет кадр сверх шага — прореживаем равномерно, концы остаются.
        picks = sorted({picks[round(k * (len(picks) - 1) / (limit - 1))] for k in range(limit)})
    return picks, step


def read_paint_frames(settings, run, track, limit=PAINT_FRAMES):
    from aifootball.report.frames import grab_images

    rows = _track_rows(settings, run, track)
    video = source_for_review(settings, run) if rows is not None else None
    if video is None:
        return None
    times = rows['ts'].to_list()
    picks, step = paint_indexes(times, limit)
    requests = {}
    for i in picks:
        row = rows.row(i, named=True)
        requests[str(i)] = {'kind': 'review', 'ts': row['ts'], 'box': [row[col] for col in BOX]}
    try:
        images = grab_images(video, requests)
    except (OSError, ValueError):
        raise DomainError('review_frames', 'Не удалось открыть запись для раскраски кадров', status=503) from None
    return {
        'frames': [{'at_s': times[i], 'image': images[str(i)]} for i in picks if str(i) in images],
        'step_s': step,
    }


def read_review_thumb(settings, run, track) -> bytes | None:
    """Миниатюра трека без кадра из пакета (часть разреза): середина самого длинного непрерывного куска, как у
    миниатюр обработчика, по записи и рамкам исходного трека."""
    import base64

    from aifootball.report.frames import grab_images

    rows = _track_rows(settings, run, track)
    video = source_for_review(settings, run) if rows is not None else None
    if video is None:
        return None
    times = rows['ts'].to_list()
    start, longest = 0, (0, 1)
    for i in range(1, len(times) + 1):
        if i == len(times) or times[i] - times[i - 1] > THUMB_GAP_S:
            if i - start > longest[1] - longest[0]:
                longest = (start, i)
            start = i
    row = rows.row((longest[0] + longest[1] - 1) // 2, named=True)
    try:
        image = grab_images(video, {'thumb': {'kind': 'thumb', 'ts': row['ts'], 'box': [row[c] for c in BOX]}})
    except (OSError, ValueError):
        raise DomainError('review_frames', 'Не удалось открыть запись для миниатюры', status=503) from None
    return base64.b64decode(image['thumb'].split(',', 1)[1]) if 'thumb' in image else None


GLIMPSE = (0.0, 0.5, 1.0)  # начало, середина, конец


def read_track_glimpse(settings, run, track):
    """Начало, середина и конец трека с рамкой в окружении: один ли человек на всём треке (неверная склейка)."""
    from aifootball.report.frames import grab_images

    rows = _track_rows(settings, run, track)
    video = source_for_review(settings, run) if rows is not None else None
    if video is None:
        return None
    last = rows.height - 1
    indexes = sorted({round(last * fraction) for fraction in GLIMPSE})
    requests = {str(i): {'kind': 'review', 'ts': rows['ts'][i], 'box': [rows[col][i] for col in BOX]} for i in indexes}
    try:
        images = grab_images(video, requests)
    except (OSError, ValueError):
        raise DomainError('review_frames', 'Не удалось открыть запись для кадров трека', status=503) from None
    return {'frames': [{'at_s': rows['ts'][i], 'image': images[str(i)]} for i in indexes if str(i) in images]}


@lru_cache(maxsize=8)
def _frame_times(path: str, mtime: float):
    import polars as pl

    return pl.scan_parquet(path).select(pl.col('ts').unique().sort()).collect()['ts'].to_numpy()


def _snap(times, t: float) -> float:
    """Метка ближайшего обработанного кадра: время событий округлено до 1 мс, а кадр читается по точной метке."""
    import numpy as np

    i = int(np.searchsorted(times, t))
    near = [float(times[j]) for j in (i - 1, i) if 0 <= j < len(times)]
    return min(near, key=lambda x: abs(x - t))


def _box_near(coordinates: Path, track_id, at: float):
    import polars as pl

    if track_id is None:
        return None
    rows = (
        pl.scan_parquet(coordinates)
        .filter((pl.col('track_id') == track_id) & pl.col('ts').is_between(at - BOX_NEAR_S, at + BOX_NEAR_S))
        .select('ts', *BOX)
        .collect()
    )
    if rows.is_empty():
        return None
    row = rows.with_columns(d=(pl.col('ts') - at).abs()).sort('d').row(0, named=True)
    return [row[col] for col in BOX]


def _moment_images(settings, run, shots):
    """shots: [(подпись, время, номер трека для рамки | None)] → кадры с подписями; None — нет записи или рамок."""
    from aifootball.report.frames import grab_images

    coordinates = review_folder(settings.attachment_root, run.storage_key) / 'tracks.parquet'
    video = source_for_review(settings, run) if coordinates.is_file() else None
    if video is None:
        return None
    times = _frame_times(str(coordinates), coordinates.stat().st_mtime)
    if not len(times):
        return None
    requests, labels = {}, {}
    for i, (label, at, track_id) in enumerate(shots):
        ts = _snap(times, at)
        box = _box_near(coordinates, track_id, ts)
        requests[str(i)] = {'kind': 'still' if box else 'frame', 'ts': ts, 'box': box}
        labels[str(i)] = label
    try:
        images = grab_images(video, requests)
    except (OSError, ValueError):
        raise DomainError('review_frames', 'Не удалось открыть запись для кадров момента', status=503) from None
    return {
        'frames': [
            {'at_s': requests[key]['ts'], 'image': images[key], 'label': labels[key]}
            for key in sorted(requests, key=int)
            if key in images
        ]
    }


def read_action_frames(settings, run, action_id: str):
    """Кадры передачи, найденной по видео: удар по мячу с рамкой отдавшего и приём с рамкой принявшего (у неточной —
    весь кадр в момент, когда мяч остановился). Неизвестное действие — 404."""
    from aifootball.service.ratings.auto import auto_action_id

    events = (run.events or {}).get('events', [])
    event = next((e for i, e in enumerate(events) if auto_action_id(run.id, i) == action_id), None)
    if event is None:
        raise DomainError('not_found', 'Действие не найдено в этой версии видеоанализа', status=404)
    recipient = event.get('recipient_track_id') if event.get('success') else None
    shots = [('Удар по мячу', event['start_s'], event.get('track_id'))]
    shots.append(
        ('Приём', event['end_s'], recipient) if recipient is not None else ('Куда ушёл мяч', event['end_s'], None)
    )
    return _moment_images(settings, run, shots)


def read_moment_frames(settings, run, at: float):
    """Три кадра вокруг момента (удар-кандидат, закладка): весь кадр, без рамок."""
    duration = run.manifest['source_video']['duration_s']
    if at > duration:
        raise DomainError('not_found', 'Момент за пределами записи', status=404)
    return _moment_images(
        settings, run, [('за 0,5 с', max(0.0, at - 0.5), None), ('момент', at, None), ('через 0,6 с', at + 0.6, None)]
    )
