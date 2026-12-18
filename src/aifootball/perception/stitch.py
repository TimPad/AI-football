"""L1: сшивка оборванных треков на основе цвета и кинематической близости."""

from collections import defaultdict

import numpy as np
import polars as pl

from aifootball.perception.teams import TeamColors

# Смена игрока внутри трека: цвет торса много кадров подряд на стороне другой команды.
# Сторона — проекция цвета (признаки TeamColors) на отрезок между цветами команд: 0 — A, 1 — B. Сырое расстояние
# между цветами не годится: оранжевая форма от света гуляет сильнее, чем шум между кадрами.
SPLIT_SIDE_MARGIN = 0.2  # проекция в 0.3..0.7 — цвет неясный, кадр не голосует
SPLIT_MIN_FRAMES = 8  # ~0.5 с при 15 fps: короче — блик, наклон, рука соседа
SPLIT_REF_FRAMES = 15  # команда куска — большинство последних уверенных кадров


def split_on_observation_gap(tracks: pl.DataFrame, max_gap_s: float) -> pl.DataFrame:
    """End a local track when it resumes after a gap without identity evidence."""
    if tracks.is_empty():
        return tracks
    ordered = tracks.with_row_index('_row').select('_row', 'track_id', 'ts').sort('track_id', 'ts', '_row')
    ids = tracks['track_id'].to_numpy().copy()
    next_id = int(ids.max()) + 1
    for group in ordered.partition_by('track_id', maintain_order=True):
        rows, times = group['_row'].to_numpy(), group['ts'].to_numpy()
        tails = np.split(rows, np.flatnonzero(np.diff(times) > max_gap_s) + 1)[1:]
        for rows in tails:
            ids[rows] = next_id
            next_id += 1
    return tracks.with_columns(track_id=pl.Series(ids, dtype=tracks.schema['track_id'])).sort('frame_id', 'track_id')


def split_on_color_change(
    tracks: pl.DataFrame,
    colors: TeamColors | None,
    min_frames: int = SPLIT_MIN_FRAMES,
    margin: float = SPLIT_SIDE_MARGIN,
    ref_frames: int = SPLIT_REF_FRAMES,
) -> pl.DataFrame:
    """Разрезает трек там, где он перескочил на игрока другой команды.

    Когда игроки сходятся, ByteTrack по пересечению рамок может продолжить трек на
    сопернике, и тот уносит с собой команду трека. Признак — min_frames уверенных
    кадров подряд с цветом другой команды (colors — teams.team_colors).
    Кадры, где торс закрыт чужой рамкой, не голосуют: там цвет смешан, а трек
    обычно верный. Новый кусок получает новый track_id; соединить куски одного
    игрока обратно — дело stitch_tracks.
    """
    # Команды, поделённые с яркостью, по кадрам не режутся: яркость торса в отдельном кадре шумит (крупные планы,
    # пол в зоне торса), и на «Мархуре» 21 разрез из 30 проверенных оказался ложным. Перескоки ловит сшивка с яркостью.
    if colors is not None and colors.l_weight:
        return tracks
    axis = None if colors is None else colors.centers[1] - colors.centers[0]
    if tracks.is_empty() or axis is None or not axis @ axis > 0:  # цвета команд совпали — сторону не определить
        return tracks

    df = tracks.with_row_index('_row')
    color_a = df['torso_a'].to_numpy()
    features = colors.features(df['torso_l'].to_numpy(), color_a, df['torso_b'].to_numpy())
    along = (features - colors.centers[0]) @ axis / float(axis @ axis)
    usable = df['in_pitch'].to_numpy() & ~np.isnan(color_a) & ~_torso_covered(df)
    side = np.where(usable & (along < 0.5 - margin), 0, np.where(usable & (along > 0.5 + margin), 1, -1))

    new_ids = df['track_id'].to_numpy().copy()
    next_id = int(new_ids.max()) + 1
    order = df.select('_row', 'track_id', 'frame_id').sort('track_id', 'frame_id')
    for (_,), group in order.partition_by('track_id', as_dict=True, maintain_order=True).items():
        rows = group['_row'].to_numpy()
        segment_id = int(new_ids[rows[0]])
        recent: list[int] = []  # стороны последних уверенных кадров куска
        run: list[int] = []  # позиции (в rows) подряд идущих кадров чужой стороны
        for pos, row in enumerate(rows):
            new_ids[row] = segment_id
            if side[row] < 0:
                continue
            own = int(np.mean(recent[-ref_frames:]) > 0.5) if recent else side[row]
            if side[row] == own:
                run = []
                recent.append(int(side[row]))
                continue
            run.append(pos)
            if len(run) == min_frames:
                segment_id, next_id = next_id, next_id + 1
                new_ids[rows[run[0] : pos + 1]] = segment_id
                recent = [int(side[row])] * min_frames
                run = []

    return tracks.with_columns(track_id=pl.Series(new_ids, dtype=tracks.schema['track_id']))


def _torso_covered(df: pl.DataFrame) -> np.ndarray:
    """Пересекается ли зона торса (как в color.torso_lab) с рамкой другого человека в том же кадре."""
    covered = np.zeros(df.height, dtype=bool)
    for group in df.select('_row', 'x1', 'y1', 'x2', 'y2', 'frame_id').partition_by('frame_id'):
        if group.height < 2:
            continue
        x1, y1, x2, y2 = (group[c].to_numpy() for c in ('x1', 'y1', 'x2', 'y2'))
        w, h = x2 - x1, y2 - y1
        tx1, tx2, ty1, ty2 = x1 + 0.3 * w, x1 + 0.7 * w, y1 + 0.2 * h, y1 + 0.5 * h
        overlap = (np.minimum(tx2[:, None], x2[None, :]) > np.maximum(tx1[:, None], x1[None, :])) & (
            np.minimum(ty2[:, None], y2[None, :]) > np.maximum(ty1[:, None], y1[None, :])
        )
        np.fill_diagonal(overlap, False)
        covered[group['_row'].to_numpy()] = overlap.any(axis=1)
    return covered


# 2 единицы стоимости соответствуют 20 пикселям или одной секунде разрыва.
STITCH_MARGIN = 2.0
TIP_FRAMES = 5


def _mutual_links(candidates: list[tuple[float, int, int]]) -> dict[int, int]:
    """Accept only a unique best match in both directions. Never reassign a losing candidate."""
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for cost, a, b in candidates:
        outgoing[a].append(cost)
        incoming[b].append(cost)

    def unique_best(values):
        ordered = sorted(values)
        if len(ordered) > 1 and ordered[1] - ordered[0] < STITCH_MARGIN:
            return None
        return ordered[0]

    left = {a: unique_best(costs) for a, costs in outgoing.items()}
    right = {b: unique_best(costs) for b, costs in incoming.items()}
    return {b: a for cost, a, b in candidates if left[a] == cost == right[b]}


def stitch_tracks(
    tracks: pl.DataFrame,
    max_gap_s: float = 5.0,
    max_color_dist: float = 15.0,
    max_spatial_dist_px: float = 150.0,
    colors: TeamColors | None = None,
) -> pl.DataFrame:
    """Объединяет разделенные треки одного и того же игрока.

    Использует зазор во времени, совпадение цвета формы (Lab) и близкие
    координаты конца первого и начала второго трека. Цвет сравнивается в признаках
    colors (с яркостью, если по ней различаются команды), без colors — по цветности (a, b).
    """
    if tracks.is_empty():
        return tracks

    # Цвет оцениваем на поле. Для одновременности важны все наблюдения, включая скрытый торс.
    valid = tracks.filter(pl.col('in_pitch') & pl.col('torso_a').is_finite() & pl.col('torso_b').is_finite())
    if valid.is_empty():
        return tracks

    space = colors or TeamColors(np.zeros((2, 3)))
    stats = valid.group_by('track_id').agg(
        l=pl.col('torso_l').median(),
        start_ts=pl.col('ts').min(),
        end_ts=pl.col('ts').max(),
        a=pl.col('torso_a').median(),
        b=pl.col('torso_b').median(),
    )
    if len(stats) < 2:
        return tracks

    # Сравниваем внешность у стыка отдельно от медианы по всему фрагменту.
    bounds = (
        tracks.sort('ts')
        .group_by('track_id')
        .agg(
            first_ts=pl.col('ts').first(),
            last_ts=pl.col('ts').last(),
            start_x=pl.col('foot_x').first(),
            start_y=pl.col('foot_y').first(),
            end_x=pl.col('foot_x').last(),
            end_y=pl.col('foot_y').last(),
            start_l=pl.col('torso_l').head(TIP_FRAMES).median(),
            start_a=pl.col('torso_a').head(TIP_FRAMES).median(),
            start_b=pl.col('torso_b').head(TIP_FRAMES).median(),
            end_l=pl.col('torso_l').tail(TIP_FRAMES).median(),
            end_a=pl.col('torso_a').tail(TIP_FRAMES).median(),
            end_b=pl.col('torso_b').tail(TIP_FRAMES).median(),
        )
    )
    meta = stats.join(bounds, on='track_id').sort('start_ts', 'track_id').to_dicts()

    def color_distance(left, right, prefix='', suffix=''):
        a = space.features(*(left[prefix + channel] for channel in 'lab'))
        b = space.features(*(right[suffix + channel] for channel in 'lab'))
        return float(np.linalg.norm(a - b))

    # Составляем список кандидатов на сшивку (T_A -> T_B)
    candidates = []
    veto = set()
    for i in range(len(meta)):
        ta = meta[i]
        for j in range(i + 1, len(meta)):
            tb = meta[j]
            dt = tb['start_ts'] - ta['end_ts']
            if not np.isfinite(dt) or dt <= 0:
                continue
            if dt > max_gap_s:
                break  # meta отсортирован по start_ts

            color_dist = color_distance(ta, tb)
            if not np.isfinite(color_dist) or color_dist > max_color_dist:
                continue

            spatial_dist = float(np.hypot(tb['start_x'] - ta['end_x'], tb['start_y'] - ta['end_y']))
            if not np.isfinite(spatial_dist) or spatial_dist > max_spatial_dist_px:
                continue

            cost = color_dist + 0.1 * spatial_dist + 2.0 * dt
            candidates.append((cost, ta['track_id'], tb['track_id']))
            if ta['last_ts'] >= tb['first_ts']:
                veto.add((ta['track_id'], tb['track_id']))
            elif spatial_dist > max_spatial_dist_px / 2:
                delta = color_distance(ta, tb, 'end_', 'start_')
                if not np.isfinite(delta) or delta > max_color_dist:
                    veto.add((ta['track_id'], tb['track_id']))

    if not candidates:
        return tracks

    # Строгое возрастание времени позволяет развернуть цепочки без рекурсии.
    parents = _mutual_links(candidates)
    mapping = {}
    for track in meta:
        tid = track['track_id']
        if tid in parents:
            prev = parents[tid]
            # Отказ после ранжирования не выводит на первое место запасной вариант.
            if (prev, tid) not in veto:
                mapping[tid] = mapping.get(prev, prev)
    if not mapping:
        return tracks

    mapping_df = pl.DataFrame(
        {'track_id': list(mapping.keys()), 'new_track_id': list(mapping.values())},
        schema={'track_id': pl.Int32, 'new_track_id': pl.Int32},
    )

    return (
        tracks.join(mapping_df, on='track_id', how='left')
        .with_columns(
            track_id=pl.when(pl.col('new_track_id').is_not_null())
            .then(pl.col('new_track_id'))
            .otherwise(pl.col('track_id'))
        )
        .drop('new_track_id')
        .sort('frame_id', 'track_id')
    )
