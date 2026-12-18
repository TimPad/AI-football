"""L1: трекинг людей по готовым детекциям -> tracks.parquet (без команд)."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import polars as pl
import supervision as sv
from trackers import ByteTrackTracker

from aifootball import schemas
from aifootball.geometry.polygons import points_in_polygon
from aifootball.perception.sports_appearance import (
    BOX,
    EMBEDDING_DIM,
    MODEL_NAME,
    MODEL_SHA256,
    appearance_features,
    normalized,
)
from aifootball.perception.stitch import split_on_color_change, split_on_observation_gap, stitch_tracks
from aifootball.perception.teams import team_colors
from aifootball.venue import Venue

# Сколько держать потерянный трек. В trackers буфер задаётся в кадрах при 30 fps
# и сам пересчитывается под реальный fps: 90 = 3 секунды.
LOST_BUFFER_30FPS = 90
# Порог создания нового трека. Библиотечные 0.7 слишком строги: дальние игроки
# детектируются с уверенностью 0.3-0.6 и никогда бы не получили трек.
ACTIVATION_CONF = 0.4
HIGH_CONF = 0.5
TRACKER_MODES = ('auto', 'arc-gta', 'bytetrack')


@dataclass(frozen=True)
class TrackerSettings:
    name: str
    checkpoint: Path | None = None
    fallback_reason: str | None = None

    def provenance(self) -> dict:
        if self.name == 'arc-gta':
            return {
                'name': self.name,
                'version': '1',
                'arc_sort': '0fe370dbcc0db06e49d4a02757257ad9e0ebfb31',
                'gta_link': 'e4d5cc4065ceb1ec3fa9dc7478455f13a8d7f9ca',
                'weights_sha256': MODEL_SHA256,
            }
        return {'name': self.name, 'version': '1'}


def select_tracker(mode: str, video: Path | None, models: Path) -> TrackerSettings:
    if mode not in TRACKER_MODES:
        raise ValueError(f'Неизвестный трекер: {mode}')
    if mode == 'bytetrack':
        return TrackerSettings('bytetrack')
    checkpoint = models / MODEL_NAME
    if video is None or not video.is_file():
        missing = 'исходное видео недоступно (--video)'
    elif not checkpoint.is_file():
        missing = f'не найден файл весов {checkpoint}'
    else:
        with checkpoint.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != MODEL_SHA256:
                raise ValueError(f'{checkpoint}: SHA-256 не совпадает с весами sports OSNet для ARC-SORT + GTA-Link')
        return TrackerSettings('arc-gta', checkpoint)
    if mode == 'arc-gta':
        raise ValueError(f'ARC-SORT + GTA-Link: {missing}')
    return TrackerSettings('bytetrack', fallback_reason=missing)


def track_people(detections: pl.DataFrame, venue: Venue, registration: pl.DataFrame | None = None) -> pl.DataFrame:
    """Присваивает людям track_id, считает точку касания пола и флаг «на поле».

    Роль и команда здесь ещё не известны: role='unknown', team=null.
    Их заполняет perception.teams.assign_teams.

    Поворотная камера (registration — привязка кадров к эталону): трекер, точка ног и контур поля работают
    в пикселях эталонного кадра, где движение камеры уже вычтено, как у неподвижной камеры. Рамки x1..y2
    в результате остаются в пикселях своего кадра — по ним вырезаются игроки и стоп-кадры.
    Кадры без надёжной привязки и повторы трекер видит пустыми: треки стареют, но не продолжаются.
    """
    people, original, frames = _tracking_input(detections, venue, registration)
    return _observations(people, original, _byte_assign(people, frames, venue), venue).drop('row')


def track_match(
    detections: pl.DataFrame,
    venue: Venue,
    registration: pl.DataFrame | None,
    settings: TrackerSettings,
    video: Path | None,
    work_dir: Path,
) -> tuple[int, pl.DataFrame, dict[int, float]]:
    people, original, frames = _tracking_input(detections, venue, registration)
    if people.is_empty():
        schemas.write_json({'version': 1, 'fragments': []}, work_dir / 'track-sources.json')
        return 0, schemas.empty('tracks'), {}
    if settings.checkpoint is None:
        raw = _observations(people, original, _byte_assign(people, frames, venue), venue)
        return raw['track_id'].n_unique(), _finish_tracks(_stitch(raw, venue), work_dir), {}

    from aifootball.perception.frames import video_fps
    from aifootball.perception.gta import refine_tracklets, review_join_times

    if video is None:
        raise ValueError('ARC-SORT + GTA-Link: требуется исходное видео')
    source = original.join(people.select('row'), on='row', maintain_order='left')
    fps = min(venue.target_fps, video_fps(video))
    with appearance_features(video, settings.checkpoint, source, original.height, work_dir) as vectors:
        assigned = _arc_assign(people, frames, vectors, fps, fill_clock=registration is None)
        raw = _observations(people, original, assigned, venue)
        stitched = _stitch(raw, venue)
        limit = venue.max_gap_s if venue.is_ptz else None
        refined = refine_tracklets(stitched, vectors, max_gap_s=limit)
        if limit is not None:
            refined = split_on_observation_gap(refined, limit)
        joins = review_join_times(stitched, refined, vectors)
    return raw['track_id'].n_unique(), _finish_tracks(refined, work_dir), joins


def _finish_tracks(tracks: pl.DataFrame, work_dir: Path) -> pl.DataFrame:
    # The final ID can change again during GTA refinement. Preserve the lineage per observation.
    fragments = (
        tracks.group_by('track_id', 'fragment_id', 'raw_track_id')
        .agg(first_frame=pl.min('frame_id'), last_frame=pl.max('frame_id'), observations=pl.len())
        .sort('track_id', 'first_frame', 'fragment_id')
    )
    schemas.write_json({'version': 1, 'fragments': fragments.to_dicts()}, work_dir / 'track-sources.json')
    return tracks.drop('row', 'raw_track_id', 'fragment_id')


def _stitch(tracks: pl.DataFrame, venue: Venue) -> pl.DataFrame:
    colors = team_colors(tracks, venue.min_team_observations)
    tracks = split_on_color_change(tracks.with_columns(raw_track_id=pl.col('track_id')), colors)
    if venue.is_ptz:
        tracks = split_on_observation_gap(tracks, venue.max_gap_s)
    tracks = tracks.with_columns(fragment_id=pl.col('track_id'))
    return stitch_tracks(tracks, max_gap_s=venue.max_gap_s, colors=colors)


def _tracking_input(detections, venue, registration):
    people = detections.filter(pl.col('cls') == 'person').sort('frame_id', maintain_order=True).with_row_index('row')
    original = people
    frames = detections.select('frame_id', 'ts').unique('frame_id').sort('frame_id')
    if registration is not None:
        from aifootball.geometry.registration import detections_to_reference

        people = detections_to_reference(people, registration, venue.overlay, (venue.frame_width, venue.frame_height))
        frames = registration.select('frame_id', 'ts').sort('frame_id')
    return people, original, frames


def _assignments(rows, track_ids) -> pl.DataFrame:
    return pl.DataFrame({'row': rows, 'track_id': track_ids}, schema={'row': pl.UInt32, 'track_id': pl.Int32})


def _arc_assign(people, frames, vectors, fps, *, fill_clock=False) -> pl.DataFrame:
    from arcsort.configs import load_preset
    from arcsort.tracker import ARCTracker

    config = load_preset('sportsmot_deepeiou_inputs')
    config.update(
        use_cmc=False,
        use_reid=True,
        use_gated_reid=False,
        arbitration={**load_preset('sportsmot')['arbitration'], 'enabled': True},
        output_box='detection',
    )
    tracker = ARCTracker(config)
    # The pinned tracker accepts externally computed features through its frame cache.
    # Keep a single entry because the tracker only consults the current frame.
    cache = tracker.embedding_computer
    cache._emb_dim = EMBEDDING_DIM
    cache._cache = {}
    empty = np.empty((0, 6))
    groups = iter(people.group_by('frame_id', maintain_order=True))
    group = next(groups, None)
    last_ts = None
    rows, ids = [], []
    for frame_id, ts in frames.iter_rows():
        if fill_clock and last_ts is not None:
            missing = min(config['track_buffer'] + 1, round((ts - last_ts) * fps) - 1)
            for _ in range(missing):
                tracker.update(empty)
        last_ts = ts
        if group is None or group[0] != (frame_id,):
            tracker.update(empty)
            continue
        frame = group[1]
        group = next(groups, None)
        boxes = frame.select(BOX).to_numpy().astype(np.float64)
        source_rows = frame['row'].to_numpy()
        scores = frame['conf'].to_numpy()
        box_index = {}
        for index, (box, score) in enumerate(zip(boxes, scores)):
            if not (np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1] and np.isfinite(score)):
                continue
            key = tuple(box)
            if key not in box_index or score > scores[box_index[key]]:
                box_index[key] = index
        selected = sorted(box_index.values())
        features = normalized(vectors[source_rows[selected]])
        cache._cache.clear()
        cache._cache[tracker.frame_count + 1] = (boxes[selected], features)
        packed = np.column_stack((boxes[selected], scores[selected], np.zeros(len(selected))))
        for *box, track_id in tracker.update(packed):
            rows.append(int(source_rows[box_index[tuple(box)]]))
            ids.append(int(track_id))
    return _assignments(rows, ids)


def _byte_assign(people, frames, venue) -> pl.DataFrame:
    if people.is_empty():
        return _assignments([], [])
    tracker = ByteTrackTracker(
        lost_track_buffer=venue.lost_buffer_30fps,
        frame_rate=venue.target_fps,
        track_activation_threshold=ACTIVATION_CONF,
        high_conf_det_threshold=HIGH_CONF,
        minimum_consecutive_frames=2,
    )
    by_frame = {key[0]: group for key, group in people.partition_by('frame_id', as_dict=True).items()}
    rows: list[int] = []
    track_ids: list[int] = []
    for frame_id, ts in frames.iter_rows():
        group = by_frame.get(frame_id)
        if group is None:
            tracked = tracker.update(sv.Detections.empty(), timestamp=ts)
        else:
            tracked = tracker.update(
                sv.Detections(
                    xyxy=group.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(np.float32),
                    confidence=group['conf'].to_numpy().astype(np.float32),
                    class_id=np.zeros(len(group), dtype=int),
                    data={'row': group['row'].to_numpy()},
                ),
                timestamp=ts,
            )
        if len(tracked) == 0:
            continue
        confirmed = tracked.tracker_id >= 0  # -1 — трек ещё не подтверждён
        rows.extend(tracked.data['row'][confirmed].tolist())
        track_ids.extend(tracked.tracker_id[confirmed].tolist())

    return _assignments(rows, track_ids)


def _observations(people, original, assigned, venue) -> pl.DataFrame:
    if assigned.is_empty():
        return schemas.empty('tracks').with_columns(row=pl.Series([], dtype=pl.UInt32))
    tracked_people = people.join(assigned, on='row', how='inner').sort('frame_id', 'track_id')

    foot_x, foot_y = _compute_robust_foot_points(tracked_people)
    foot = np.column_stack([foot_x, foot_y])
    if people is not original:
        boxes = original.select('row', *BOX)
        tracked_people = tracked_people.drop(BOX).join(boxes, on='row', how='left', maintain_order='left')

    return tracked_people.with_columns(
        foot_x=pl.Series(foot_x, dtype=pl.Float32),
        foot_y=pl.Series(foot_y, dtype=pl.Float32),
        in_pitch=pl.Series(points_in_polygon(foot, venue.require_polygon())),
        role=pl.lit('unknown'),
        team=pl.lit(None, dtype=pl.Utf8),
    ).sort('frame_id', 'track_id')


FOOT_WINDOW = 15  # кадров (~1 с при 15 fps) для медианы высоты бокса


def _compute_robust_foot_points(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет робастную точку касания пола (foot_x, foot_y).

    Защищает от дёргания нижней грани бокса (y2), когда ноги уходят за край
    или перекрываются: если бокс заметно ниже обычного для этого трека, ноги
    восстанавливаются по верхней грани (y1) и обычной высоте. Обычная высота —
    медиана по соседним кадрам трека, а не по всему треку: вдали от камеры бокс
    вдвое ниже, и медиана за весь трек опускала ноги дальнего игрока на 40–80 px,
    то есть на несколько метров к камере (Ярославль, 12% строк).
    """
    x1 = df['x1'].to_numpy().astype(np.float64)
    y1 = df['y1'].to_numpy().astype(np.float64)
    x2 = df['x2'].to_numpy().astype(np.float64)
    y2 = df['y2'].to_numpy().astype(np.float64)
    track_ids = df['track_id'].to_numpy()
    frames = df['frame_id'].to_numpy() if 'frame_id' in df.columns else np.arange(len(df))

    foot_x = (x1 + x2) / 2.0
    foot_y = y2.copy()

    half = FOOT_WINDOW // 2
    for tid in np.unique(track_ids):
        idx = np.flatnonzero(track_ids == tid)
        if len(idx) < 3:
            continue
        idx = idx[np.argsort(frames[idx], kind='stable')]
        h = y2[idx] - y1[idx]
        padded = np.pad(h, half, constant_values=np.nan)
        h_local = np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, FOOT_WINDOW), axis=1)
        # Бокс обрезан из-за смаза/перекрытия (h < 0.75 обычной) — ноги по верху головы и обычной высоте
        clipped = (h_local > 0) & (h < 0.75 * h_local)
        foot_y[idx[clipped]] = y1[idx[clipped]] + h_local[clipped]

    return foot_x.astype(np.float32), foot_y.astype(np.float32)
