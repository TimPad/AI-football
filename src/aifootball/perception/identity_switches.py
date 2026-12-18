"""Experimental, opt-in player switch detection in a single recording.

Run after stitching, retaining the pre-stitch fragment in `part`. Only examine
boundaries inside those fragments. Never assign a player UUID or overwrite a
track. The thresholds are exploratory, for recordings sampled at 25–30 Hz.
"""

import numpy as np
import polars as pl

WINDOW = 6
SECOND = 1_000_000  # integer microseconds for comparisons at exact window boundaries


def _distance(v):
    return np.linalg.norm(v, axis=-1)


def _margin(colors, own, other):
    """Positive when an observation is nearer its own side of the proposed cut."""
    return _distance(colors - other) - _distance(colors - own)


class _Observations:
    def __init__(self, rows: pl.DataFrame, fragment: str):
        self.part = rows[fragment].to_numpy()
        seconds = rows['ts'].to_numpy()
        if not np.isfinite(seconds).all():
            raise ValueError('Missing observation time')
        self.t = np.rint(seconds * SECOND).astype(np.int64)
        self.inside = rows['in_pitch'].fill_null(False).to_numpy()
        self.order = self.t.argsort()
        self.times = self.t[self.order]
        self.x, self.y, self.right, self.bottom = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float).T
        self.cx = (self.x + self.right) / 2
        self.w = self.right - self.x
        self.h = self.bottom - self.y
        self.color = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy().astype(float) * [0.5, 1, 1]

    def _consistent(self, ranges, own, other, boundary):
        # Check up to 19 more observations per side. Ignore invalid indices
        # rather than counting a repeated first or last image as new evidence.
        j = boundary[:, None] + ranges
        valid = (j >= 0) & (j < len(self.t))
        j = j.clip(0, len(self.t) - 1)
        valid &= (self.part[j] == self.part[boundary, None]) & (abs(self.t[j] - self.t[boundary, None]) < 1.6 * SECOND)
        margin = _margin(self.color[j], own, other)
        return (valid & (margin > 8)).sum(1), (valid & (margin < -8)).any(1)

    def candidates(self):
        # Locate a sharp change in geometry or a loss of observations.
        i = np.arange(WINDOW, len(self.t) - WINDOW + 1)
        i = i[
            (self.part[i - WINDOW] == self.part[i + WINDOW - 1])
            & (self.t[i + WINDOW - 1] - self.t[i] < 0.45 * SECOND)
            & (self.t[i - 1] - self.t[i - WINDOW] < 0.45 * SECOND)
        ]
        i = i[_distance(self.color[i] - self.color[i - 1]) >= 12]
        height = np.maximum(self.h[i], self.h[i - 1])
        valid = (self.h[i] > 0) & (self.h[i - 1] > 0) & (self.w[i] > 0) & (self.w[i - 1] > 0)
        i, height = i[valid], height[valid]
        dx = self.cx[i] - self.cx[i - 1]
        jump = np.hypot(dx, self.bottom[i] - self.bottom[i - 1]) / height
        top = np.hypot(dx, self.y[i] - self.y[i - 1]) / height
        dh = np.log(self.h[i] / self.h[i - 1])
        dw = np.log(self.w[i] / self.w[i - 1])
        hr, wr = np.exp(abs(dh)), np.exp(abs(dw))
        gap = (self.t[i] - self.t[i - 1]) / SECOND
        # An occlusion may crop the legs: the top stays put and width does
        # not change in proportion to height. Do not cut on this effect.
        cropped = (top < 0.25) & (hr > 1.25) & (dw * np.sign(dh) < 0.5 * abs(dh))
        valid = ~cropped & ((gap >= 0.45) | ((gap <= 0.1) & ((jump > 0.16) | (hr > 1.45) | (wr > 1.6))))
        i, jump, hr, wr, gap = (v[valid] for v in (i, jump, hr, wr, gap))
        if not len(i):
            return
        before = self.color[i[:, None] + np.arange(-WINDOW, 0)]
        after = self.color[i[:, None] + np.arange(WINDOW)]
        left = np.median(before, axis=1, keepdims=True)
        right = np.median(after, axis=1, keepdims=True)
        delta = _distance(left - right).ravel()
        noise = np.median(_distance(before - left), axis=1) + np.median(_distance(after - right), axis=1)
        pre = _margin(before, left, right)
        post = _margin(after, right, left)
        n0, back = self._consistent(np.arange(-25, -WINDOW), left, right, i)
        n1, forward = self._consistent(np.arange(WINDOW, 25), right, left, i)
        stable = (
            (delta >= 20)
            & (noise * 3 <= delta)
            & (pre > 8).all(1)
            & (post > 8).all(1)
            & (pre[:, -1] >= 15)
            & (post[:, 0] >= 15)
            & (n0 + n1 >= 10)
            & ~back
            & ~forward
        )
        for k in np.flatnonzero(stable):
            pos = i[k]
            if not (self._on_pitch(pos - 1, -1) and self._on_pitch(pos, 1)):
                continue
            change = left[k, 0] - right[k, 0]
            yield pos, gap[k], jump[k], hr[k], wr[k], min(n0[k], n1[k]), change

    def _on_pitch(self, i, step):
        j = i + step * np.arange(60)
        j = j[(j >= 0) & (j < len(self.t))]
        j = j[(self.part[j] == self.part[i]) & (abs(self.t[j] - self.t[i]) <= SECOND)]
        return self.inside[j].mean() > 0.5

    def witnesses(self, i, step):
        """Look for the opposite appearance in a separate, simultaneous box."""
        own = i + step * np.arange(WINDOW)
        opposite = i - step * np.arange(1, WINDOW + 1)
        current = np.median(self.color[own], axis=0)
        target = np.median(self.color[opposite], axis=0)
        lo, hi = np.searchsorted(self.times, [self.t[i] - 0.7 * SECOND, self.t[i] + 0.7 * SECOND])
        j = self.order[lo:hi]
        j = j[(self.part[j] != self.part[i]) & ((self.t[j] - self.t[i]) * step >= 0)]
        radius = np.hypot(self.cx[j] - self.cx[i], self.bottom[j] - self.bottom[i])
        j = j[radius <= 1.4 * np.maximum(self.h[j], self.h[i])]
        for part in np.unique(self.part[j]):
            near = j[self.part[j] == part]
            if len(near) < 3:
                continue
            ids, other = np.where(self.t[near, None] == self.t[own])
            if len(ids) < 2:
                continue
            match = _distance(self.color[near] - target) <= 20
            own_match = _distance(self.color[near] - current) <= 20
            if (own_match[ids] & ~match[ids]).any():
                continue
            support = match & ~own_match
            a, b = near[ids], own[other]
            dist = np.hypot(self.cx[a] - self.cx[b], self.bottom[a] - self.bottom[b]) / np.maximum(self.h[a], self.h[b])
            width = np.minimum(self.right[a], self.right[b]) - np.maximum(self.x[a], self.x[b])
            height = np.minimum(self.bottom[a], self.bottom[b]) - np.maximum(self.y[a], self.y[b])
            overlap = np.maximum(0, width) * np.maximum(0, height)
            union = self.w[a] * self.h[a] + self.w[b] * self.h[b] - overlap
            if np.any(union <= 0):
                continue
            yield len(ids), support[ids].sum(), support.sum(), np.median(dist), np.median(overlap / union)

    def reason(self, pos, gap, jump, hr, wr, persistence, change):
        delta, chroma = _distance(change), _distance(change[1:])
        if gap >= 0.45 and hr >= 1.5 and chroma >= 30 and delta >= 40:
            return 'reentry'
        for i, step in [(pos - 1, -1), (pos, 1)]:
            for n, agree, extra, distance, iou in self.witnesses(i, step):
                if gap >= 0.45:
                    if (
                        wr >= 1.6
                        and jump >= 0.4
                        and chroma >= 20
                        and persistence >= 8
                        and n >= 3
                        and iou >= 0.1
                        and extra >= 6
                    ):
                        return 'crowd'
                    continue
                if delta < 30:
                    continue
                if hr >= 1.5 and wr >= 1.4 and jump >= 0.3 and persistence >= 6 and iou > 0.05 and extra >= 6:
                    return 'scale'
                if chroma >= 25 or abs(change[0]) >= 30:
                    if distance <= 0.5 and agree >= 3 and extra >= 4 and iou > 0.02:
                        return 'overlap'
                    if jump > 0.4 and distance <= 0.65 and agree >= 5 and extra >= 6:
                        return 'crossing'
        return None


def split_identity_switches(tracks: pl.DataFrame) -> pl.DataFrame:
    """Add segment_id and split_reason without altering observations or track_id.

    Input is one recording, one row per (track_id, frame_id). For unstitched
    input, track_id itself may serve as part. The first observation after each
    switch carries the reason. Later linked fragments inherit the new segment.
    """
    if {'segment_id', 'split_reason'}.intersection(tracks.columns):
        raise ValueError('Refusing to overwrite an existing segmentation')
    fragment = 'part' if 'part' in tracks.columns else 'track_id'
    if tracks['track_id'].null_count() or tracks[fragment].null_count():
        raise ValueError('Missing track or fragment ID')
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Multiple observations for one track in a frame')
    rows = tracks.with_row_index('_position').sort(fragment, 'ts')
    if fragment != 'track_id' and rows.select(fragment, 'track_id').unique().height != rows[fragment].n_unique():
        raise ValueError('A source fragment belongs to multiple tracks')
    obs = _Observations(rows, fragment)
    cuts = {}
    for candidate in obs.candidates():
        reason = obs.reason(*candidate)
        if reason:
            cuts[int(rows['_position'][int(candidate[0])])] = reason
    segments = tracks['track_id'].cast(pl.Int64).to_numpy().copy()
    reasons = [None] * len(tracks)
    if cuts:
        # Assign in chronological order across the whole parent, including
        # stitched successors. Allocate above all original IDs.
        order = rows.select('track_id', 'ts', '_position').sort('track_id', 'ts')['_position'].to_numpy()
        parents = segments[order]
        starts = np.isin(order, list(cuts))
        roots = np.r_[True, parents[1:] != parents[:-1]]
        owners = np.maximum.accumulate(np.where(roots | starts, np.arange(len(order)), 0))
        parents[starts] = max(segments.max(), obs.part.max()) + 1 + np.arange(len(cuts))
        segments[order] = parents[owners]
        for position, reason in cuts.items():
            reasons[position] = reason
    return tracks.with_columns(pl.Series('segment_id', segments), pl.Series('split_reason', reasons, dtype=pl.String))
