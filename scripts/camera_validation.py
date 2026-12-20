"""Stress-test linear gap filling on already selected flights in 1920×1080 pixels.

The targets are raw measurements retained by trajectory selection. They can be
noisy, and selection has already seen them. Errors here describe interpolation
on this subset only. They do not measure detector accuracy, possession accuracy
or performance during true occlusions and offscreen play.
"""

import csv
from collections import defaultdict
from math import hypot, isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scripts.tactical_review import write_csv

MIN_GAP, MAX_GAP = 0.10, 0.28
MAX_STEP = 0.08  # Up to two sampling periods at 25 Hz.


class _Point(NamedTuple):
    ts: float
    u: float
    v: float


def _flights(path):
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            key = row['side'], row['id']
            if row['match'] != path.parent.name or not all(key) or row['estimated'] not in {'0', '1'}:
                raise ValueError(f'Invalid flight in {path}: {key}')
            points = groups[key]
            if row['estimated'] == '1':
                continue
            frame = key, int(row['frame_id'])
            point = _Point(float(row['ts']), float(row['u']), float(row['v']))
            if frame in seen or not all(map(isfinite, point)):
                raise ValueError(f'Invalid or repeated measurement in {path}: {frame}')
            seen.add(frame)
            points.append(point)
    for key, points in groups.items():
        points.sort()
        if any(a.ts == b.ts for a, b in zip(points, points[1:])):
            raise ValueError(f'Repeated timestamp in {path}: {key}')
    return groups


def _holdouts(points):
    """Take the longest eligible gap at each start, using times alone.

    The gap is the open interval between two retained measurements. At least
    two real points must fall inside. Reject sparse runs even inside the gap.
    Adjacent intervals may share a boundary but never a hidden sample.
    """
    i = 0
    while i + 3 < len(points):
        left = points[i]
        j = i
        while j + 1 < len(points):
            following = points[j + 1].ts
            if round(following - points[j].ts, 9) > MAX_STEP or round(following - left.ts, 9) > MAX_GAP:
                break
            j += 1
        right = points[j]
        dt = right.ts - left.ts
        if j - i < 3 or round(dt, 9) < MIN_GAP:
            i += 1
            continue
        errors = []
        for p in points[i + 1 : j]:
            alpha = (p.ts - left.ts) / dt
            u = left.u + alpha * (right.u - left.u)
            v = left.v + alpha * (right.v - left.v)
            errors.append(hypot(p.u - u, p.v - v))
        yield errors
        i = j


def _summary(match, total_flights, flights, windows, errors):
    median, p90 = np.quantile(errors, [0.5, 0.9]) if errors else (None, None)
    return dict(
        match=match,
        total_flights=total_flights,
        flights=flights,
        windows=windows,
        points=len(errors),
        median_px=None if median is None else round(float(median), 3),
        p90_px=None if p90 is None else round(float(p90), 3),
    )


def validate(dest: Path):
    """Write and return per-match and pooled point errors, with coverage counts."""
    rows, pooled = [], []
    for path in sorted(dest.glob('*/flights.csv')):
        groups = _flights(path)
        errors = []
        flights = windows = 0
        for points in groups.values():
            before = windows
            for block in _holdouts(points):
                errors.extend(block)
                windows += 1
            flights += int(windows > before)
        rows.append(_summary(path.parent.name, len(groups), flights, windows, errors))
        pooled.extend(errors)
    if not rows:
        raise FileNotFoundError(f'No flights.csv files under {dest}')
    counts = [sum(row[key] for row in rows) for key in ('total_flights', 'flights', 'windows')]
    rows.append(_summary('all', *counts, pooled))
    write_csv(dest / 'camera_validation.csv', rows)
    return rows
