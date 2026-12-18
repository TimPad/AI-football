"""Offline check for two people trading track IDs during an occlusion.

One recording per call, at 25–30 observations per second. A pair is evidence
for splitting intervals, never for connecting their player identities.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.identity_switches import SECOND, WINDOW, split_identity_switches


@dataclass(frozen=True)
class Boundary:
    part: int
    frame: int
    ts: float
    existing: bool


@dataclass(frozen=True)
class Exchange:
    first: Boundary
    second: Boundary
    peak_ts: float
    advantage: float


def _iou(a, b):
    intersection = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1) + (b[:, 2:] - b[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


class _Recording:
    def __init__(self, rows, fragment):
        self.part = rows[fragment].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.seconds = rows['ts'].to_numpy()
        self.t = np.rint(self.seconds * SECOND).astype(np.int64)
        self.inside = rows['in_pitch'].fill_null(False).to_numpy()
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        self.color = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy().astype(float) * [0.5, 1, 1]
        self.existing = rows['split_reason'].is_not_null().to_numpy()

    def peaks(self):
        # Enumerate unordered pairs in the same frame without a match-wide
        # Cartesian join. Sort ties by fragment to make the result repeatable.
        order = np.lexsort((self.part, self.frame))
        frames = self.frame[order]
        hits = []
        step = 1
        while step < len(frames):
            i = np.flatnonzero(frames[step:] == frames[:-step])
            if not len(i):
                break
            a, b = order[i], order[i + step]
            step += 1
            near = (self.box[a, 0] < self.box[b, 2]) & (self.box[b, 0] < self.box[a, 2])
            a, b = a[near], b[near]
            overlap = _iou(self.box[a], self.box[b])
            keep = overlap >= 0.10
            if keep.any():
                hits.append(
                    pl.DataFrame(
                        dict(a=self.part[a[keep]], b=self.part[b[keep]], time=self.t[a[keep]], iou=overlap[keep])
                    )
                )
        if not hits:
            return
        pairs = pl.concat(hits).sort('a', 'b', 'time')
        # A long spell without overlap starts a different meeting.
        groups = (pl.col('time').diff().over('a', 'b').fill_null(SECOND) > 650_000).cum_sum()
        peaks = (
            pairs.with_columns(meeting=groups)
            .group_by('meeting')
            .agg(
                pl.col('a', 'b').first(),
                time=pl.col('time').get(pl.col('iou').arg_max()),
                maximum=pl.col('iou').max(),
                count=pl.len(),
            )
            .filter((pl.col('count') >= 2) & (pl.col('maximum') >= 0.15))
            .sort('time', 'a', 'b')
        )
        yield from peaks.select('a', 'b', 'time').iter_rows()

    def window(self, part, peak):
        start, stop = np.searchsorted(self.part, [part, part + 1])
        lo, hi = start + np.searchsorted(self.t[start:stop], [peak - 1_300_000, peak + 1_300_000])
        return np.arange(lo, hi)

    def boundary(self, idx, peak, before, after, other_before):
        # Reuse an existing boundary verbatim. It cannot create a new cut
        # without corroboration from the other person in the same frames.
        prior = idx[self.existing[idx] & (abs(self.t[idx] - peak) < 900_000)]
        if len(prior) > 1:
            return None
        if len(prior):
            row = prior[0]
        else:
            cross = _distance(other_before, after)
            if cross > 20 or _distance(before, after) < cross + 10:
                return None
            # Maximum cumulative preference for the original appearance.
            # Clip single-frame influence. A and B may return at different times.
            margin = _distance(self.color[idx], after) - _distance(self.color[idx], before)
            preference = np.where(np.isfinite(margin), margin.clip(-20, 20), 0)
            pos = int(preference.cumsum().argmax()) + 1
            if min(pos, len(idx) - pos) < WINDOW:
                return None
            row = idx[pos]
            if abs(self.t[row] - peak) > 650_000 or not np.isfinite(margin[pos]):
                return None
            if (margin[max(0, pos - 10) : pos] > 8).sum() < 5 or (margin[pos : pos + 10] < -8).sum() < 5:
                return None
        return Boundary(int(self.part[row]), int(self.frame[row]), float(self.seconds[row]), bool(len(prior)))

    def evaluate(self, a, b, peak):
        ia, ib = self.window(a, peak), self.window(b, peak)
        if min(len(ia), len(ib)) < 2 * WINDOW:
            return None
        _, u, v = np.intersect1d(self.frame[ia], self.frame[ib], assume_unique=True, return_indices=True)
        x, y = ia[u], ib[v]
        # Never infer a swap from the mixed pixels at the overlap alone.
        clear = self.inside[x] & self.inside[y] & (_iou(self.box[x], self.box[y]) < 0.3)
        dt = self.t[x] - peak
        left = clear & (dt < -160_000)
        right = clear & (dt > 160_000)
        if min(left.sum(), right.sum()) < WINDOW:
            return None
        windows = (x[left], x[right], y[left], y[right])
        colors = np.array([np.median(self.color[i], axis=0) for i in windows])
        if not np.isfinite(colors).all():
            return None
        a0, a1, b0, b1 = colors
        da, db = _distance(a0, a1), _distance(b0, b1)
        if min(da, db, _distance(a0, b0), _distance(a1, b1)) < 25:
            return None
        advantage = (da + db - _distance(a0, b1) - _distance(b0, a1)) / 2
        if advantage < 15:
            return None
        for ids, own, other in zip(windows, colors, (b0, b1, a0, a1), strict=True):
            votes = _distance(self.color[ids], own) + 8 < _distance(self.color[ids], other)
            if votes.mean() < 0.70:
                return None
        first = self.boundary(ia, peak, a0, a1, b0)
        second = self.boundary(ib, peak, b0, b1, a0)
        if not first or not second or round(abs(first.ts - second.ts) * SECOND) > 600_000:
            return None
        # A head-only box behind the other player can mimic a second switch.
        heights = self.box[x, 3] - self.box[x, 1]
        other = self.box[y, 3] - self.box[y, 1]
        if not ((heights > 0) & (other > 0)).all():
            return None
        ratio = np.minimum(heights, other) / np.maximum(heights, other)
        for side in (self.seconds[x] < min(first.ts, second.ts), self.seconds[x] >= max(first.ts, second.ts)):
            if not side.any() or np.median(ratio[side]) < 0.5:
                return None
        return Exchange(first, second, peak / SECOND, float(advantage))


def _unambiguous(proposals):
    """Reject every competing explanation of the same crossing, including ties."""
    meetings = defaultdict(list)
    for i, pair in enumerate(proposals):
        for cut in (pair.first, pair.second):
            meetings[cut.part].append((i, cut.ts))
    rejected = set()
    for items in meetings.values():
        for i, t in items:
            for j, u in items:
                if i != j and abs(t - u) < 1.3:
                    rejected.update((i, j))
    return [p for i, p in enumerate(proposals) if i not in rejected]


def _apply(rows, fragment, pairs):
    # Split each existing segment independently. Preserve all old segment
    # numbers and reasons, including when a new cut precedes an old one.
    extra = [cut for p in pairs for cut in (p.first, p.second) if not cut.existing]
    if not extra:
        return rows
    lookup = pl.DataFrame(
        {fragment: [c.part for c in extra], 'frame_id': [c.frame for c in extra]},
        schema={name: rows.schema[name] for name in (fragment, 'frame_id')},
    )
    first_id = 1 + max(rows['segment_id'].max(), rows[fragment].max())
    new = lookup.with_columns(_start=pl.int_range(first_id, first_id + len(extra)))
    return (
        rows.with_row_index('_position')
        .join(new, on=[fragment, 'frame_id'], how='left', validate='1:1')
        .with_columns(
            split_reason=pl.when(pl.col('_start').is_not_null())
            .then(pl.lit('reciprocal'))
            .otherwise(pl.col('split_reason')),
            segment_id=pl.coalesce(
                pl.col('_start').forward_fill().over('segment_id', order_by='ts'), pl.col('segment_id')
            ),
        )
        .sort('_position')
        .drop('_position', '_start')
    )


def split_reciprocal_switches(tracks: pl.DataFrame) -> tuple[pl.DataFrame, list[Exchange]]:
    """Run the baseline then a single, non-recursive pass over one recording.

    Return the original rows with segment_id and split_reason, and the pairs
    supporting the decisions. Existing two-sided cuts are reported only once.
    """
    if '_start' in tracks.columns or '_position' in tracks.columns:
        raise ValueError('Reserved working column in input')
    rows = split_identity_switches(tracks)
    fragment = 'part' if 'part' in rows.columns else 'track_id'
    if rows.is_empty():
        return rows, []
    obs = _Recording(rows.sort(fragment, 'ts'), fragment)
    pairs = _unambiguous([p for args in obs.peaks() if (p := obs.evaluate(*args)) is not None])
    return _apply(rows, fragment, pairs), pairs
