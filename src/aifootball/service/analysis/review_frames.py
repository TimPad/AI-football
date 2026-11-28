"""Build pages of frames using the original track boxes and video timestamps."""

from bisect import bisect_left
from pathlib import Path
from statistics import median

from aifootball.service.analysis.storage import review_video
from aifootball.service.errors import DomainError

PAGE_SIZE = 12
BOX = ('x1', 'y1', 'x2', 'y2')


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
