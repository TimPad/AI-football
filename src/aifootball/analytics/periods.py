"""Таймы матча: автоматически по пустому полю или из флага --halves.

Перерыв — участок дольше BREAK_MIN_S, где на поле меньше ACTIVE_MIN_PEOPLE человек
(медиана по кадрам окна WINDOW_S). Короче — остановка внутри тайма (аут, замена, травма).
Если перерыва в записи нет (трансляция его вырезала), таймы делятся по смене ворот: команда держится ближе
к своим воротам, и знак разницы медиан x команд по окнам SIDE_WINDOW_S меняется один раз.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
import polars as pl

BREAK_MIN_S = 120.0  # две минуты пустого поля отличают перерыв от короткой остановки
ACTIVE_MIN_PEOPLE = 4  # при меньшем числе людей окно считаем неигровым
WINDOW_S = 10.0  # медиана в окне подавляет короткие ошибки детекции
# Смена ворот (ВШЭ Ю — «Мархур», 29.11.2026: перерыв вырезан; разница медиан x команд по двухминутным окнам
# +1…+9 м до 28-й минуты и −2…−8 м после, вратарь переходит к другим воротам там же).
SIDE_WINDOW_S = 60.0
SIDE_MIN_OBSERVATIONS = 30  # наблюдений команды в окне, чтобы её медиана что-то значила
SIDE_MIN_S = 600.0  # тайм короче 10 минут не ищется: в коротком отрывке ворота не меняют
SIDE_AGREEMENT = 0.8  # доля окон, где команды стоят по сторонам своего тайма
SIDE_MARGIN = 0.2  # насколько смена ворот должна объяснять окна лучше, чем один тайм


@dataclass(frozen=True)
class Period:
    key: str  # all | h1 | h2
    name: str
    spans: tuple[tuple[float, float], ...]

    @property
    def duration_s(self) -> float:
        return sum(end - start for start, end in self.spans)


def parse_halves(text: str, video_s: float) -> list[tuple[float, float]]:
    """«0:40-21:50,27:10-46:00» -> [(40, 1310), (1630, 2760)]; ошибка, если таймы пересекаются или вне записи."""
    spans = []
    for part in text.split(','):
        start, end = part.strip().split('-')
        spans.append((_seconds(start), _seconds(end)))
    if len(spans) not in (1, 2):
        raise ValueError('ожидается один или два тайма')
    spans.sort()
    for start, end in spans:
        if not 0 <= start < end <= video_s + 1e-6:
            raise ValueError(f'тайм {start:.0f}–{end:.0f} с вне записи 0–{video_s:.0f} с')
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start < end:
            raise ValueError('таймы пересекаются')
    return spans


def _seconds(clock: str) -> float:
    match = re.fullmatch(r'(\d+):(\d{1,2}(?:\.\d+)?)', clock.strip())
    if match is None:
        raise ValueError(f'неверное время: {clock!r}; ожидается м:сс')
    minutes, seconds = int(match[1]), float(match[2])
    if not math.isfinite(seconds) or seconds >= 60:
        raise ValueError(f'неверные секунды: {clock!r}')
    return minutes * 60 + seconds


def find_halves(tracks: pl.DataFrame, positions: pl.DataFrame | None = None) -> list[tuple[float, float]]:
    """Участки игры: один (перерыв не найден) или два — до и после самого длинного перерыва.

    positions (ts, team, role, x_m в метрах) позволяют разделить участок без перерыва по смене ворот.
    """
    spans = _active_spans(tracks)
    if len(spans) == 1 and positions is not None:
        start, end = spans[0]
        swap = find_side_swap(in_period(positions, spans))
        if swap is not None:
            swap = _quietest_moment(tracks, swap)
        if swap is not None and start < swap < end:
            return [(start, swap), (swap, end)]
    return spans


def _quietest_moment(tracks: pl.DataFrame, around: float) -> float:
    """Середина самого пустого участка поля в пределах трёх окон SIDE_WINDOW_S от грубой смены ворот.

    Перерыв, укороченный трансляцией, всё равно пустее игры (на «Мархуре» 1–2 человека против 6–8),
    а грубая граница по минутным окнам ошибается на полминуты-минуту.
    """
    w, people = _window_people(tracks)
    near = np.abs((w + 0.5) * WINDOW_S - around) <= 3 * SIDE_WINDOW_S
    if not near.any():
        return around
    w, people = w[near], people[near]
    quiet = people <= people.min()
    best = max(_runs(quiet), key=lambda r: (r[1] - r[0], -abs((w[r[0]] + w[r[1] - 1] + 1) / 2 * WINDOW_S - around)))
    return float((w[best[0]] + w[best[1] - 1] + 1) / 2 * WINDOW_S)


def find_side_swap(positions: pl.DataFrame) -> float | None:
    """Момент смены ворот: знак медианы x полевых B минус A по окнам меняется ровно один раз; None — не меняется."""
    field = positions.filter(
        pl.col('team').is_in(['A', 'B']) & (pl.col('role') == 'player') & pl.col('x_m').is_not_nan()
    )
    if field.is_empty():
        return None
    start = float(field['ts'].min())
    windows = (
        field.with_columns(w=((pl.col('ts') - start) // SIDE_WINDOW_S).cast(pl.Int64))
        .group_by('w', 'team')
        .agg(x=pl.col('x_m').median(), n=pl.len())
        .filter(pl.col('n') >= SIDE_MIN_OBSERVATIONS)
        .pivot(on='team', index='w', values='x')
    )
    if not {'A', 'B'} <= set(windows.columns):
        return None
    windows = windows.drop_nulls(['A', 'B']).sort('w')
    w = windows['w'].to_numpy()
    sign = np.sign(windows['B'].to_numpy() - windows['A'].to_numpy())
    w, sign = w[sign != 0], sign[sign != 0]
    if len(sign) < 2:
        return None
    single = max(np.mean(sign > 0), np.mean(sign < 0))
    best, split = 0.0, None
    for k in range(1, len(sign)):
        at = start + w[k] * SIDE_WINDOW_S  # начало первого окна второго тайма
        if at - start < SIDE_MIN_S or start + (w[-1] + 1) * SIDE_WINDOW_S - at < SIDE_MIN_S:
            continue
        agree = max(np.sum(sign[:k] > 0) + np.sum(sign[k:] < 0), np.sum(sign[:k] < 0) + np.sum(sign[k:] > 0)) / len(
            sign
        )
        if agree > best:
            best, split = agree, (start + (w[k - 1] + 1) * SIDE_WINDOW_S + at) / 2
    if split is None or best < SIDE_AGREEMENT or best < single + SIDE_MARGIN:
        return None
    return split


def _window_people(tracks: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Номера окон WINDOW_S по порядку и медиана людей на поле в кадрах окна."""
    frames = tracks.select('frame_id', 'ts').unique('frame_id')
    counts = tracks.filter(pl.col('in_pitch')).group_by('frame_id').agg(n=pl.len())
    per_frame = frames.join(counts, on='frame_id', how='left').with_columns(pl.col('n').fill_null(0))
    windows = (
        per_frame.with_columns(w=(pl.col('ts') // WINDOW_S).cast(pl.Int64))
        .group_by('w')
        .agg(pl.col('n').median())
        .sort('w')
    )
    return windows['w'].to_numpy(), windows['n'].to_numpy()


def _active_spans(tracks: pl.DataFrame) -> list[tuple[float, float]]:
    """Участки игры по пустому полю: один или два — до и после самого длинного перерыва."""
    if tracks.is_empty():
        return []
    frames = tracks.select('frame_id', 'ts').unique('frame_id')
    w, people = _window_people(tracks)
    times = frames['ts'].sort().to_numpy()
    dt = np.diff(times)
    step = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 0.0
    t_end = float(times[-1]) + step
    active = np.zeros(int(t_end // WINDOW_S) + 1, dtype=bool)
    active[w] = people >= ACTIVE_MIN_PEOPLE

    runs = _runs(active)
    if not runs:
        return []
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        if (start - merged[-1][1]) * WINDOW_S < BREAK_MIN_S:
            merged[-1][1] = end  # короткая остановка внутри тайма
        else:
            merged.append([start, end])
    spans = [(start * WINDOW_S, min(end * WINDOW_S, t_end)) for start, end in merged]
    if len(spans) <= 2:
        return spans
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    k = int(np.argmax(gaps))
    return [(spans[0][0], spans[k][1]), (spans[k + 1][0], spans[-1][1])]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Отрезки [начало, конец) подряд идущих True."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def make_periods(spans: list[tuple[float, float]]) -> list[Period]:
    """«Весь матч» и, если таймов два, «1-й тайм» и «2-й тайм»."""
    periods = [Period('all', 'Весь матч', tuple(spans))]
    if len(spans) == 2:
        periods += [Period('h1', '1-й тайм', (spans[0],)), Period('h2', '2-й тайм', (spans[1],))]
    return periods


def in_period(df: pl.DataFrame, spans) -> pl.DataFrame:
    """Строки с ts внутри любого из интервалов [начало, конец)."""
    cond = pl.lit(False)
    for start, end in spans:
        cond = cond | ((pl.col('ts') >= start) & (pl.col('ts') < end))
    return df.filter(cond)
