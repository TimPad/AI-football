"""Movement of temporary players within their disjoint, accepted observation windows."""

import hashlib
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

from aifootball.service.analysis.aggregation import aggregate_player, public_metrics
from aifootball.state.smooth import MAX_GAP_S, MAX_PHYSICAL_SPEED, WINDOW_S


def _steps(samples, pitch, fps, grid):
    """Accumulate real camera time at full resolution, measure travel at the smoothing cadence."""
    t, x, y, interpolated = samples.T
    valid = (interpolated == 0) & (x >= 0) & (x <= pitch['length_m']) & (y >= 0) & (y <= pitch['width_m'])
    dt = np.diff(t)
    # Dropping bad points first would join the samples on either side of an occlusion.
    keep = valid[:-1] & valid[1:] & (dt > 0) & (dt <= min(MAX_GAP_S, 1.5 / fps))
    keep &= np.hypot(np.diff(x), np.diff(y)) <= MAX_PHYSICAL_SPEED * dt
    if not keep.any():
        return 0.0
    ix = np.minimum(x[1:][keep].astype(int), grid.shape[0] - 1)
    iy = np.minimum(y[1:][keep].astype(int), grid.shape[1] - 1)
    np.add.at(grid, (ix, iy), dt[keep])

    # The historic tracks have different frame rates and smoothing windows. Avoid
    # counting box jitter at 25–30 Hz. Include both ends even on short segments.
    stride = max(1, round(fps * WINDOW_S))
    distance = 0.0
    for part in np.split(np.arange(len(t)), np.flatnonzero(~keep) + 1):
        if len(part) >= 2:
            points = np.append(part[:-1:stride], part[-1])
            distance += float(np.hypot(np.diff(x[points]), np.diff(y[points])).sum())
    return distance


def _supported_bindings(bindings):
    """One kit observation covers at most ±300 ms. Require support for an isolated glimpse."""
    by_player_track = defaultdict(list)
    for w in bindings:
        by_player_track[w['player_id'], w['track_id']].append(w)
    for windows in by_player_track.values():
        windows.sort(key=lambda w: w['start_ms'])
        for i, w in enumerate(windows):
            if (
                w['end_ms'] - w['start_ms'] > 600
                or i > 0
                and w['start_ms'] - windows[i - 1]['end_ms'] <= 600
                or i + 1 < len(windows)
                and windows[i + 1]['start_ms'] - w['end_ms'] <= 600
            ):
                yield w


def _consistent_windows(parts):
    """Reject short conflicting glimpses, without ever measuring travel between windows.

    Compare only immediate neighbours. Allow 1.5 m for registration/footpoint noise
    and avoid resolving equally supported alternatives by their order.
    """
    parts.sort(key=lambda part: part[0, 0])
    rejected = set()
    for i, (left, right) in enumerate(pairwise(parts)):
        a, b = left[-1], right[0]
        gap = b[0] - a[0]
        if gap <= 0:
            raise ValueError('Overlapping observations of the same player')
        if gap > MAX_GAP_S or a[3] or b[3]:
            continue
        if math.hypot(a[1] - b[1], a[2] - b[2]) <= MAX_PHYSICAL_SPEED * gap + 1.5:
            continue
        first = a[0] - left[0, 0]
        second = right[-1, 0] - b[0]
        if min(first, second) <= 1.5 and 2 * min(first, second) <= max(first, second):
            rejected.add(i if first < second else i + 1)
    return (part for i, part in enumerate(parts) if i not in rejected)


def movement(state, bindings, tracks, spans, pitch, fps):
    """Use only the intersection of track, binding and playing period. No cross-window steps."""
    if not bindings:
        return {}
    if (
        pitch.get('cell_m', 1) != 1
        or pitch.get('orientation', 'camera') != 'camera'
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError('Invalid movement geometry or cadence')
    shape = math.ceil(pitch['length_m']), math.ceil(pitch['width_m'])
    windows = defaultdict(list)
    for w in _supported_bindings(bindings):
        windows[w['track_id']].append(w)
    intervals = {t['track_id']: t['intervals'] for t in tracks}
    rows = (
        state.filter(pl.col('track_id').is_in(sorted(windows)))
        .select('track_id', 'ts', 'x_m', 'y_m', 'interpolated')
        .sort('track_id', 'ts')
    )
    pieces = defaultdict(list)
    for (tid,), group in rows.group_by('track_id', maintain_order=True):
        samples = group.drop('track_id').to_numpy()
        ms = np.rint(samples[:, 0] * 1000)
        if not np.isfinite(ms).all() or np.any(np.diff(ms) <= 0):
            raise ValueError('Invalid or duplicate observation time')
        for w in windows[tid]:
            for a, b in intervals[tid]:
                for index, (start, end) in enumerate(spans, 1):
                    lo = max(w['start_ms'], round(max(a, start) * 1000))
                    hi = min(w['end_ms'], round(min(b, end) * 1000))
                    if hi <= lo:
                        continue
                    i, j = np.searchsorted(ms, (lo, hi))
                    if j - i < 2:
                        continue
                    pieces[w['player_id'], str(index)].append(samples[i:j])
    halves = defaultdict(dict)
    for (pid, key), parts in sorted(pieces.items()):
        grid = np.zeros(shape)
        distance = sum(_steps(part, pitch, fps, grid) for part in _consistent_windows(parts))
        grid = grid.round(3)
        seconds = round(float(grid.sum()), 3)
        if seconds > 0:
            distance = round(distance, 2)
            halves[pid][key] = public_metrics(
                dict(
                    distance_m=distance,
                    observed_s=seconds,
                    m_per_min=round(60 * distance / seconds, 2),
                    heatmap_s=grid.tolist(),
                )
            )
    players = {}
    for pid, periods in halves.items():
        total = public_metrics(aggregate_player(list(periods.values())))
        total['distance_m'] = round(total['distance_m'], 2)
        total['observed_s'] = round(total['observed_s'], 3)
        total['m_per_min'] = round(total['m_per_min'], 2)
        total['heatmap_s'] = np.round(total['heatmap_s'], 3).tolist()
        players[pid] = dict(metrics=total, period_metrics=periods)
    return players


def movement_report(state, artifacts, meta, package, bindings, spans):
    """Bind the private calculation to the exact observations used for identity resolution."""
    with (Path(artifacts) / 'state.parquet').open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(
        state_sha256=digest,
        spans=spans,
        context_hash=meta['context_hash'],
        players=movement(state, bindings, package.tracks['tracks'], spans, package.report['pitch'], meta['target_fps']),
    )
