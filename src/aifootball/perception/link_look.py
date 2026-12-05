"""Проверка связок склейки по внешности на концах фрагментов.

Склейка по движению (analytics.track_groups) соединяет конец одного фрагмента с началом другого, если переход
физически возможен. На трансляции за паузу до MAX_GAP_S «возможен» почти любой переход, и связка нередко соединяет
разных людей, вплоть до игрока другой команды или судьи. Проверка сравнивает человека в последние WINDOW_S секунд
одного фрагмента и в первые WINDOW_S секунд следующего: PER_END кадров с каждой стороны, ближайших к стыку, признак
SigLIP 2 и цвет одежды (perception.appearance). Сходство связки — сумма косинусов средних признаков сторон; ниже
LINK_MIN_LOOK связка не ставится. Нет годных кадров у одной из сторон — проверки нет, связка остаётся.

Замер 29.11.2026, ВШЭ Ю — JWH (трансляция, поворотная камера), оценка «тот же / другой человек» по кадрам вслепую:
связок цепочек с разными людьми ~12–15%; у 20% связок с наименьшим сходством (< 1,717) — 55% разные люди, у
следующих 20% — 8%, у остальных — 3%. Порог отсекает около 20% связок: связок с разными людьми становится ~4%,
верных теряется ~9%. Средние признаки целого фрагмента разделяют хуже (AUC 0,64 против 0,89): переход виден на концах.

Трансляция (поворотная камера) — LINK_MIN_LOOK_PTZ. Трекинг там рвёт трек на паузе наблюдения дольше 1 с, поэтому
связок цепочек больше. Замер 5.12.2026 кодом обработчика на JWH и РЕХАБ по исправленным подписям пользователя
(сумма двух матчей): цепочки только через паузы до 1 с с порогом 1,72 — 23 связки между разными людьми и 225 верных;
паузы до 20 с с порогом 1,72 — 50 и 482, с порогом 1,84 — 19 и 320, плиток разметки на 136 меньше.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

WINDOW_S = 4.0
PER_END = 4
NEAREST = 12  # кадры для выбора — столько ближайших к стыку годных, из них PER_END равномерно
MIN_H_PX = 70
TORSO_COVER = 0.15  # чужая рамка закрывает больше этой доли зоны торса — кадр не годится
PAD = (0.08, 0.04)  # запас вырезки по ширине и высоте рамки
LINK_MIN_LOOK = 1.72
LINK_MIN_LOOK_PTZ = 1.84


def _torso_free(rows: pl.DataFrame, boxes: pl.DataFrame) -> pl.DataFrame:
    """Рамки rows, у которых зону торса (0,1–0,6 высоты) чужие рамки кадра закрывают не больше TORSO_COVER."""
    h = pl.col('y2') - pl.col('y1')
    zone = rows.with_columns(ty1=pl.col('y1') + 0.1 * h, ty2=pl.col('y1') + 0.6 * h)
    pairs = zone.join(boxes, on='frame_id', suffix='_o').filter(pl.col('track_id') != pl.col('track_id_o'))
    iw = (pl.min_horizontal('x2', 'x2_o') - pl.max_horizontal('x1', 'x1_o')).clip(lower_bound=0)
    ih = (pl.min_horizontal('ty2', 'y2_o') - pl.max_horizontal('ty1', 'y1_o')).clip(lower_bound=0)
    area = (pl.col('x2') - pl.col('x1')) * (pl.col('ty2') - pl.col('ty1'))
    covered = (
        pairs.filter(iw * ih > TORSO_COVER * area)
        .select('frame_id', 'track_id')
        .unique()
        .with_columns(hit=pl.lit(True))
    )
    return rows.join(covered, on=['frame_id', 'track_id'], how='left').filter(pl.col('hit').is_null()).drop('hit')


def end_picks(tracks: pl.DataFrame, ends: set[tuple[int, str]]) -> dict[tuple[int, str], list[dict]]:
    """{(трек, 'head'|'tail'): [{ts, box}]} — до PER_END годных рамок у начала или конца трека."""
    ids = sorted({tid for tid, _ in ends})
    own = tracks.filter(pl.col('track_id').is_in(ids))
    if own.is_empty():
        return {}
    span = own.group_by('track_id').agg(pl.col('ts').min().alias('t0'), pl.col('ts').max().alias('t1'))
    near = own.join(span, on='track_id').filter(
        (pl.col('y2') - pl.col('y1') >= MIN_H_PX)
        & ((pl.col('ts') <= pl.col('t0') + WINDOW_S) | (pl.col('ts') >= pl.col('t1') - WINDOW_S))
    )
    frames = near['frame_id'].unique().to_list()
    boxes = tracks.filter(pl.col('frame_id').is_in(frames)).select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2')
    free = _torso_free(near.select('frame_id', 'track_id', 'ts', 't0', 't1', 'x1', 'y1', 'x2', 'y2'), boxes)
    out = {}
    for (tid,), g in free.sort('ts').group_by('track_id', maintain_order=True):
        for end in ('head', 'tail'):
            if (int(tid), end) not in ends:
                continue
            if end == 'head':
                rows = g.filter(pl.col('ts') <= pl.col('t0') + WINDOW_S).head(NEAREST)
            else:
                rows = g.filter(pl.col('ts') >= pl.col('t1') - WINDOW_S).tail(NEAREST)
            if rows.is_empty():
                continue
            take = np.unique(np.linspace(0, rows.height - 1, min(PER_END, rows.height)).round().astype(int))
            out[(int(tid), end)] = [
                {'ts': r['ts'], 'box': [r['x1'], r['y1'], r['x2'], r['y2']]}
                for r in rows[take.tolist()].iter_rows(named=True)
            ]
    return out


def end_crops(video: Path, picks: dict[tuple[int, str], list[dict]]) -> dict[tuple[int, str], list[np.ndarray]]:
    """Вырезки рамок с запасом PAD по метке времени (FrameReader)."""
    from aifootball.perception.frames import FrameReader

    requests = sorted((p['ts'], key, p['box']) for key, ps in picks.items() for p in ps)
    out = defaultdict(list)
    with FrameReader(Path(video)) as reader:
        for ts, key, (x1, y1, x2, y2) in requests:
            frame = reader.read(ts)
            if frame is None:
                continue
            pw, ph = PAD[0] * (x2 - x1), PAD[1] * (y2 - y1)
            height, width = frame.shape[:2]
            crop = frame[
                int(max(0, y1 - ph)) : int(min(height, y2 + ph)), int(max(0, x1 - pw)) : int(min(width, x2 + pw))
            ]
            if crop.size:
                out[key].append(crop.copy())
    return dict(out)


def _mean_unit(vectors: list[np.ndarray]) -> np.ndarray:
    v = np.mean(vectors, axis=0)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def end_features(
    crops: dict[tuple[int, str], list[np.ndarray]], embed
) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """{конец: (средний SigLIP 2, средний цвет)}; embed — perception.appearance.TimmEmbedder."""
    from aifootball.perception.appearance import color_feature

    out = {}
    for key, images in crops.items():
        if images:
            out[key] = (_mean_unit(embed(images)), _mean_unit([color_feature(i) for i in images]))
    return out


def link_score(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """Сходство людей на концах связки: косинус SigLIP 2 плюс косинус цвета (до 2)."""
    return float(a[0] @ b[0] + a[1] @ b[1])


def link_checker(video: Path, tracks: pl.DataFrame, embed):
    """Функция для track_groups: [(из, в)] -> {(из, в): сходство или None, если кадров нет}."""

    def check(pairs: list[tuple[int, int]]) -> dict[tuple[int, int], float | None]:
        ends = {(a, 'tail') for a, _ in pairs} | {(b, 'head') for _, b in pairs}
        features = end_features(end_crops(video, end_picks(tracks, ends)), embed)
        return {
            (a, b): link_score(features[(a, 'tail')], features[(b, 'head')])
            if (a, 'tail') in features and (b, 'head') in features
            else None
            for a, b in pairs
        }

    return check
