"""L1: трекинг людей по готовым детекциям -> tracks.parquet (без команд)."""

import numpy as np
import polars as pl
import supervision as sv
from trackers import ByteTrackTracker

from aifootball import schemas
from aifootball.geometry.polygons import points_in_polygon
from aifootball.perception.camera_motion import BOX, MATRIX, registered_input
from aifootball.perception.visibility import deduplicate
from aifootball.venue import Venue

# Сколько держать потерянный трек. В trackers буфер задаётся в кадрах при 30 fps
# и сам пересчитывается под реальный fps: 90 = 3 секунды.
LOST_BUFFER_30FPS = 90
# Порог создания нового трека. Библиотечные 0.7 слишком строги: дальние игроки
# детектируются с уверенностью 0.3-0.6 и никогда бы не получили трек.
ACTIVATION_CONF = 0.5  # trackers 2.6 creates tracks only in the high-confidence pass
HIGH_CONF = 0.5


def track_people(
    detections: pl.DataFrame,
    venue: Venue,
    registration: pl.DataFrame | None = None,
    *,
    camera_motion: str = 'local',
) -> pl.DataFrame:
    """Присваивает людям track_id, считает точку касания пола и флаг «на поле».

    Роль и команда здесь ещё не известны: role='unknown', team=null.
    Их заполняет perception.teams.assign_teams. С регистрацией рамки результата
    остаются на видео, а точка ног и контур поля заданы в пикселях эталона.
    local и reference — альтернативы, каждая применяется ровно один раз.
    """
    polygon = venue.require_polygon()
    people = deduplicate(detections.filter(pl.col('cls') == 'person').sort('frame_id', maintain_order=True))
    if camera_motion not in ('local', 'reference'):
        raise ValueError(f'Неизвестный метод компенсации камеры: {camera_motion}')
    reference = None
    if registration is None:
        frames = detections.select('frame_id', 'ts').unique('frame_id').sort('frame_id')
        boxes = people.select(BOX).to_numpy().astype(np.float32)
    else:
        people, frames, reference, local = registered_input(
            people, registration, overlay=venue.overlay, frame_size=(venue.frame_width, venue.frame_height)
        )
        boxes = local if camera_motion == 'local' else reference
    if people.is_empty():
        return schemas.empty('tracks')

    people = people.with_row_index('row')
    assigned = _byte_assign(people, frames, boxes, venue)
    if assigned.is_empty():
        return schemas.empty('tracks')
    tracked_people = people.join(assigned, on='row', how='inner').sort('frame_id', 'track_id')
    foot_x, foot_y = _compute_robust_foot_points(tracked_people)
    foot = np.column_stack([foot_x, foot_y])
    if reference is not None:
        # A transformed box envelope does not preserve the point touching the floor.
        h = registration.sort('frame_id')
        ids = np.searchsorted(h['frame_id'].to_numpy(), tracked_people['frame_id'].to_numpy())
        mat = h.select(MATRIX).to_numpy().reshape(-1, 3, 3)[ids]
        xyw = np.einsum('ijk,ik->ij', mat, np.column_stack([foot, np.ones(len(foot))]))
        if (abs(xyw[:, 2]) < 1e-10).any():
            raise ValueError('Точка опоры на горизонте проекции')
        foot = xyw[:, :2] / xyw[:, 2:]
        foot_x, foot_y = foot.T

    return tracked_people.drop('row').with_columns(
        foot_x=pl.Series(foot_x, dtype=pl.Float32),
        foot_y=pl.Series(foot_y, dtype=pl.Float32),
        in_pitch=pl.Series(points_in_polygon(foot, polygon)),
        role=pl.lit('unknown'),
        team=pl.lit(None, dtype=pl.Utf8),
    )


def _byte_assign(people: pl.DataFrame, frames: pl.DataFrame, boxes: np.ndarray, venue: Venue) -> pl.DataFrame:
    """Сопоставление на исходной шкале времени, включая кадры без наблюдений."""
    tracker = ByteTrackTracker(
        lost_track_buffer=venue.lost_buffer_30fps,
        frame_rate=venue.target_fps,
        track_activation_threshold=ACTIVATION_CONF,
        high_conf_det_threshold=HIGH_CONF,
        minimum_consecutive_frames=2,
    )
    frame_ids = people['frame_id'].to_numpy()
    limits = np.r_[np.searchsorted(frame_ids, frames['frame_id'].to_numpy()), len(people)]
    scores = people['conf'].to_numpy().astype(np.float32)
    source_rows = people['row'].to_numpy()
    rows: list[int] = []
    track_ids: list[int] = []
    for i, ts in enumerate(frames['ts']):
        start, stop = limits[i : i + 2]
        detections = (
            sv.Detections.empty()
            if start == stop
            else sv.Detections(
                xyxy=boxes[start:stop],
                confidence=scores[start:stop],
                class_id=np.zeros(stop - start, dtype=int),
                data={'row': source_rows[start:stop]},
            )
        )
        tracked = tracker.update(detections, timestamp=ts)
        if len(tracked) == 0:
            continue
        confirmed = tracked.tracker_id >= 0  # -1 — трек ещё не подтверждён
        rows.extend(tracked.data['row'][confirmed].tolist())
        track_ids.extend(tracked.tracker_id[confirmed].tolist())

    return pl.DataFrame({'row': rows, 'track_id': track_ids}, schema={'row': pl.UInt32, 'track_id': pl.Int32})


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
    order = np.lexsort((frames, track_ids))
    ts = df['ts'].to_numpy()[order] if 'ts' in df.columns else np.zeros(len(df))
    cuts = np.flatnonzero((np.diff(track_ids[order]) != 0) | (np.diff(ts) > 0.25)) + 1
    for idx in np.split(order, cuts):
        if len(idx) < 3:
            continue
        h = y2[idx] - y1[idx]
        padded = np.pad(h, half, constant_values=np.nan)
        h_local = np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, FOOT_WINDOW), axis=1)
        clipped = (h_local > 0) & (h < 0.75 * h_local)
        foot_y[idx[clipped]] = y1[idx[clipped]] + h_local[clipped]

    return foot_x.astype(np.float32), foot_y.astype(np.float32)


def switch_witnesses(detections, raw, venue, registration, camera_motion):
    """Align independent ByteTrack runs to the original observations.

    Reverse the clock, preserving detector order *within* each frame. Missing
    assignments stay -1. The extra passes never contribute new observations.
    """
    if raw.is_empty():
        return {}
    people = deduplicate(detections.filter(pl.col('cls') == 'person').sort('frame_id', maintain_order=True))
    if registration is None:
        # Static camera: local, reference and original pixels coincide. Count the
        # reverse traversal once, never the primary tracker as its own witness.
        clock = detections.select('frame_id', 'ts').unique('frame_id').sort('frame_id')
        passes = [('rev_local', people.select(BOX).to_numpy().astype(np.float32))]
    else:
        people, clock, ref, local = registered_input(
            people, registration, overlay=venue.overlay, frame_size=(venue.frame_width, venue.frame_height)
        )
        passes = [
            ('ref', ref) if camera_motion == 'local' else ('local', local),
            ('off', people.select(BOX).to_numpy().astype(np.float32)),
            ('rev_local', local),
            ('rev_ref', ref),
        ]
    people = people.with_row_index('row')
    keys = ['frame_id', *BOX]
    index = raw.select(keys).join(
        people.select(*keys, 'row'), on=keys, how='left', validate='1:1', maintain_order='left'
    )['row']
    if index.null_count():
        raise ValueError('Unmatched primary observation')
    top = clock['frame_id'].max()
    order = np.argsort(top - people['frame_id'].to_numpy(), kind='stable')
    backward = people[order].with_columns(frame_id=top - pl.col('frame_id'))
    reverse_clock = clock.reverse().with_columns(frame_id=top - pl.col('frame_id'), ts=clock['ts'].max() - pl.col('ts'))
    result = {}
    for mode, boxes in passes:
        if mode.startswith('rev_'):
            assigned = _byte_assign(backward, reverse_clock, boxes[order], venue)
        else:
            assigned = _byte_assign(people, clock, boxes, venue)
        ids = np.full(len(people), -1, dtype=np.int32)
        ids[assigned['row'].to_numpy()] = assigned['track_id'].to_numpy()
        result[mode] = ids[index.to_numpy()]
    return result
