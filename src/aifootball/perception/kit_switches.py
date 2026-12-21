"""Opt-in post-tracking guard for one camera sampled at 25–30 Hz.

A split stops a trajectory. It does not infer a player's UUID, change a team
assignment, or connect a trajectory to a different source track.
"""

from pathlib import Path

import cv2
import numpy as np
import polars as pl

from aifootball.perception.frames import FrameReader
from aifootball.perception.reciprocal_switches import split_reciprocal_switches

BINS = 18
MIN_SUPPORT = 4
PATCH = (14, 24)


def kit_histograms(patches: np.ndarray) -> np.ndarray:
    """Fractions of saturated pixels in the shirt and shorts, in circular hue bins."""
    if patches.shape[1:] != (24, 14, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected 24×14 BGR patches')
    result = np.zeros((len(patches), BINS), np.float32)
    if not len(patches):
        return result
    pixels = patches[:, 3:16, 2:-2].reshape(len(patches), -1, 3)
    h, s, v = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
    ix = np.nonzero((s > 84) & (v > 45))
    np.add.at(result, (ix[0], ((h[ix] + 5) // 10) % BINS), 1)
    return result / pixels.shape[1]


def read_kit_histograms(video: Path, tracks: pl.DataFrame) -> np.ndarray:
    """Decode each requested PTS once. Refuse an approximate time or an empty crop."""
    times = tracks['ts'].to_numpy()
    boxes = tracks.select('x1', 'y1', 'x2', 'y2').to_numpy().round().astype(int)
    hist = np.empty((len(times), BINS), np.float32)
    order = np.argsort(times, kind='stable')
    patches = np.empty((2048, 24, 14, 3), np.uint8)
    last = None
    with FrameReader(video) as reader:
        for start in range(0, len(order), len(patches)):
            batch = order[start : start + len(patches)]
            for j, i in enumerate(batch):
                if times[i] != last:
                    last = times[i]
                    image = reader.read(float(last))
                    if image is None:
                        raise ValueError(f'No frame at {last}')
                x1, y1, x2, y2 = boxes[i]
                if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
                    raise ValueError(f'Invalid player box at {last}')
                patches[j] = cv2.resize(image[y1:y2, x1:x2], PATCH)
            hist[batch] = kit_histograms(patches[: len(batch)])
    return hist


def _contrast(rows, hist):
    # Learn from the original tracker output only. Goalkeepers often wear a third kit.
    means = []
    for team in ('A', 'B'):
        eligible = ((rows['team'] == team) & (rows['role'] == 'player') & rows['in_pitch']).fill_null(False).to_numpy()
        if eligible.sum() < 50:
            return None
        means.append(hist[eligible].mean(axis=0))

    def colors(own, other):
        return (own >= max(0.024, own.max() * 0.10)) & (own > 3 * other)

    a, b = means
    bins_a, bins_b = colors(a, b), colors(b, a)
    if not bins_a.any() or not bins_b.any():
        return None
    return hist[:, bins_a].sum(1), hist[:, bins_b].sum(1)


class _Evidence:
    def __init__(self, rows, contrast, frame_size):
        self.ids = rows['track_id'].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.ts = rows['ts'].to_numpy()
        self.conf = rows['conf'].to_numpy()
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        x, y, r, b = self.box.T
        height = b - y
        self.jump = np.hypot(np.diff((x + r) / 2, prepend=0), np.diff(b, prepend=0)) / np.maximum(
            1, np.maximum(height, np.roll(height, 1))
        )
        self.gap = np.diff(self.ts, prepend=0)
        a, b = contrast
        self.kit_a, self.kit_b = a, b
        self.d = a - b
        self.inside = rows['in_pitch'].fill_null(False).to_numpy()
        self.reliable = self.inside & (np.abs(self.d) > 0.09) & (np.maximum(a, b) > 2 * np.minimum(a, b))
        if frame_size is not None:
            width, height = frame_size
            self.reliable &= (x > 2) & (y > 2) & (r < width - 2) & (self.box[:, 3] < height - 2)
        self.eligible = rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
        self.lo = np.maximum.accumulate(np.where(np.r_[True, self.ids[1:] != self.ids[:-1]], np.arange(len(rows)), 0))
        self.hi = np.minimum.accumulate(
            np.where(np.r_[self.ids[1:] != self.ids[:-1], True], np.arange(len(rows)) + 1, len(rows))[::-1]
        )[::-1]

    def _anchors(self):
        # Four confident observations within a short window vote for one kit.
        k = np.flatnonzero(self.reliable & self.eligible)
        if len(k) < MIN_SUPPORT:
            return
        stop = MIN_SUPPORT - 1
        vote = np.convolve(np.sign(self.d[k]), np.ones(MIN_SUPPORT), 'valid')
        ix = np.flatnonzero(
            (self.ids[k[:-stop]] == self.ids[k[stop:]])
            & (self.ts[k[stop:]] - self.ts[k[:-stop]] < 0.27)
            & (abs(vote) == MIN_SUPPORT)
        )
        anchor = k[ix]
        changed = (self.ids[anchor[:-1]] == self.ids[anchor[1:]]) & (self.d[anchor[:-1]] * self.d[anchor[1:]] < 0)
        for i in np.flatnonzero(changed):
            left, right = ix[i : i + 2]
            p, q = k[left], k[right]
            end = k[left + stop]
            if self.ts[q] - self.ts[end] > 1.6:
                continue
            # A brief screen in front of the same player must not cause two splits.
            before = k[max(0, left - 40) : left + 1]
            after = k[right : right + 41]
            before = before[(self.ids[before] == self.ids[p]) & (self.ts[p] - self.ts[before] < 1.2)]
            after = after[(self.ids[after] == self.ids[q]) & (self.ts[after] - self.ts[q] < 1.2)]
            sign = np.sign(self.d[p])
            if (self.d[before] * sign > 0).mean() >= 0.8 and (self.d[after] * sign < 0).mean() >= 0.8:
                yield end, q, sign

    def changes(self):
        for end, q, sign in self._anchors():
            # Maximize agreement on both sides, preferring a discontinuity inside a mixed interval.
            w = np.arange(end + 1, q + 1)
            score = np.cumsum(np.clip(sign * self.d[end:q], -0.25, 0.25))
            score += np.minimum(0.24, self.jump[w] * 0.6) + np.clip((self.gap[w] - 0.04) * 1.5, 0, 0.24)
            j = w[np.argmax(score)]
            before = slice(max(j - 12, self.lo[j]), j)
            after = slice(j, min(j + 12, self.hi[j]))
            # A second shirt occupying a sustained fraction of the window can
            # change the dominant hue as a player walks across the foreground.
            old, new = (self.kit_a, self.kit_b) if sign > 0 else (self.kit_b, self.kit_a)
            if max(new[before].mean(), old[after].mean()) >= 0.12:
                continue
            left = self.d[before] * sign
            right = -self.d[after] * sign
            strength = min(left.mean(), right.mean())
            if strength >= 0.08 and (self.jump[w].max() >= 0.15 or self.gap[j] >= 0.08 or strength >= 0.16):
                yield j, 'kit_change'

    def duplicates(self):
        # A low-confidence last box after a gap belongs inside a stronger box
        # on a continuing track of the opposite kit. Never remove the observation.
        order = np.argsort(self.frame)
        frames = self.frame[order]
        idx = np.arange(len(self.ids))
        last = (
            (idx == self.hi - 1)
            & (idx - self.lo >= 12)
            & (self.gap >= 0.1)
            & (self.conf < 0.45)
            & self.inside
            & self.eligible
        )
        for i in np.flatnonzero(last):
            color = self.d[i - 12 : i].mean()
            if abs(color) < 0.12 or color * self.d[i] > 0.0:
                continue
            l, r = np.searchsorted(frames, [self.frame[i], self.frame[i] + 1])
            for j in order[l:r]:
                if not self.eligible[j] or not self.inside[j]:
                    continue
                if self.conf[j] < self.conf[i] + 0.28 or self.hi[j] - j <= 6 or j - self.lo[j] < 4:
                    continue
                a, b = self.box[i], self.box[j]
                overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
                if overlap < 0.85 * (a[2:] - a[:2]).prod():
                    continue
                if self.ts[j + 6] - self.ts[j - 4] > 0.75 or np.sign(color) * self.d[j - 4 : j + 3].mean() > -0.09:
                    continue
                yield i, 'duplicate_tail'
                break


def refine_segments(
    tracks: pl.DataFrame, hist: np.ndarray, *, frame_size: tuple[int, int] | None = None
) -> pl.DataFrame:
    """Keep row order and source IDs. Only segment_id is safe to follow across frames."""
    if hist.shape != (len(tracks), BINS) or not np.isfinite(hist).all():
        raise ValueError('Missing or invalid kit observations')
    if '_input' in tracks.columns:
        raise ValueError('Reserved working column in input')
    rows, _ = split_reciprocal_switches(tracks)
    if rows.is_empty():
        return rows
    ordered = rows.with_row_index('_input').sort('track_id', 'ts')
    order = ordered['_input'].to_numpy()
    contrast = _contrast(ordered, hist[order])
    evidence = _Evidence(ordered, contrast if contrast is not None else (np.zeros(len(rows)),) * 2, frame_size)
    reasons = [
        reason if eligible else None
        for reason, eligible in zip(ordered['split_reason'], evidence.eligible, strict=True)
    ]
    # Do not place a second cut on the far edge of the same crossing.
    for j, reason in [*evidence.changes(), *evidence.duplicates()]:
        if not evidence.eligible[j]:
            continue
        lo, hi = evidence.lo[j], evidence.hi[j]
        if any(
            reasons[i] and abs(evidence.ts[i] - evidence.ts[j]) < 0.85 for i in range(max(lo, j - 32), min(hi, j + 33))
        ):
            continue
        reasons[j] = reason
    starts = np.flatnonzero([reason is not None for reason in reasons])
    if not len(starts):
        return rows.with_columns(
            pl.col('track_id').cast(pl.Int64).alias('segment_id'), pl.lit(None, dtype=pl.String).alias('split_reason')
        )
    part = 'part' if 'part' in rows.columns else 'track_id'
    new_ids = evidence.ids.astype(np.int64)
    new_ids[starts] = max(new_ids.max(), rows[part].max()) + 1 + np.arange(len(starts))
    roots = evidence.lo.copy()
    roots[starts] = starts
    segments = new_ids[np.maximum.accumulate(roots)]
    return (
        ordered.with_columns(pl.Series('segment_id', segments), pl.Series('split_reason', reasons, dtype=pl.String))
        .sort('_input')
        .drop('_input')
    )
