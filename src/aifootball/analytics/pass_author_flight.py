"""Measure outbound motion in player-relative coordinates, including short ball occlusions."""

from collections import defaultdict
from math import hypot
from typing import NamedTuple

import numpy as np
import polars as pl


class Observation(NamedTuple):
    track: int
    distance: float
    x: float
    y: float
    hand: float
    width: float


def observe(tracks, artifacts, events):
    """Keep the strongest ball per frame, distances in body heights, time in ms from ledger start."""
    balls = (
        pl.read_parquet(artifacts / 'detections.parquet', columns=['ts', 'cls', 'x1', 'y1', 'x2', 'y2', 'conf'])
        .filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.15))
        .sort('conf', descending=True, maintain_order=True)
        .unique(subset=['ts'], keep='first')
        .select(
            'ts',
            ((pl.col('x1') + pl.col('x2')) / 2).alias('u'),
            ((pl.col('y1') + pl.col('y2')) / 2).alias('v'),
            (pl.col('x2') - pl.col('x1')).alias('w'),
        )
    )
    out = {}
    for row in events:
        start = row['start_ms']
        window = pl.col('ts').is_between((start - 1200) / 1000, (row['end_ms'] + 600) / 1000)
        joined = tracks.filter(window).join(balls.filter(window), on='ts').sort('ts')
        near = defaultdict(list)
        for ts, tid, left, top, right, bottom, u, v, w in joined.select(
            'ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'u', 'v', 'w'
        ).iter_rows():
            height = bottom - top
            if height < 30:
                continue
            x = (u - (left + right) / 2) / height
            y = (v - bottom) / height
            hand = hypot(x, max(0, abs(y + 0.38) - 0.37))
            near[round(ts * 1000) - start].append(Observation(tid, hypot(x, y), x, y, hand, w / height))
        out[row['id']] = near
    return out


def measure(row, track, data, goalie=False):
    """Seek a near contact followed by at least two outward observations within 560 ms."""
    out = []
    for dt, vals in sorted(data.items()):
        own = next((v for v in vals if v.track == track), None)
        if own is None or dt > min(row['end_ms'] - row['start_ms'] + 100, 1850):
            continue
        rival = min((v.distance for v in vals if v.track != track), default=9.0)
        out.append([dt, own.hand if goalie else own.distance, own.x, own.y, rival, own.width])
    options = []
    for i, (dt, dist, x, y, rival, w) in enumerate(out):
        if not -780 <= dt <= min(1320, row['end_ms'] - row['start_ms'] - 130) or dist > 0.49 or dist > rival + 0.055:
            continue
        if w > 0.65:
            continue
        seg = [
            q for q in out[i + 1 :] if 50 <= q[0] - dt <= 560 and hypot(q[2] - x, q[3] - y) < 0.35 + 0.013 * (q[0] - dt)
        ]
        if len(seg) < 2:
            continue
        diff = np.array([[z[2] - x, z[3] - y] for z in seg])
        rad = np.linalg.norm(diff, axis=1)
        end = int(np.argmax(rad))
        z = seg[end]
        shift = rad[end]
        if shift < 0.44 or z[1] < 0.65 or z[1] - dist < 0.30:
            continue
        seg = seg[: end + 1]
        unit = diff[end] / shift
        proj = diff[: end + 1] @ unit
        direct = float(np.mean(np.diff(np.r_[0, proj]) >= -0.045))
        support = sum(p > 0.22 and q[1] > 0.46 for p, q in zip(proj, seg))
        if direct < 0.72 or support < 2:
            continue
        past = [r for r in out[: i + 1] if dt - 470 <= r[0] and r[1] <= 0.48 and r[1] <= r[4] + 0.055]
        alone = sum(q[4] > q[1] + 0.15 for q in past)
        min_d = min(p[1] for p in past) if past else dist
        margin = rival - dist
        score = (
            2 * min(1.0, shift)
            + direct
            + min(4, len(past)) * 0.14
            + min(2, alone) * 0.2
            - abs(dt) / 430
            - dist * 0.65
            + min(0.5, margin)
        )
        options.append(
            (
                score,
                dict(
                    t=dt,
                    frames=len(past),
                    alone=alone,
                    nearest=round(min_d, 3),
                    margin=round(margin, 3),
                    flight=round(float(shift), 2),
                    after=int(support),
                    dt=z[0] - dt,
                ),
            )
        )
    return max(options, key=lambda x: x[0])[1] if options else None


def fit(row, track, data, goalie=False):
    """Fit the outbound line and extrapolate backwards at most 320 ms to the release point."""
    out = []
    for dt, vals in sorted(data.items()):
        own = next((v for v in vals if v.track == track), None)
        if not own or dt > min(row['end_ms'] - row['start_ms'] + 120, 1700) or own.width > 0.65:
            continue
        out.append([dt, own.x, own.y, min((v.distance for v in vals if v.track != track), default=99.0)])
    if len(out) < 4:
        return None
    z = np.array(out)
    candidates = []
    for dt, x, y, r in z:
        if not -700 <= dt <= min(1320, row['end_ms'] - row['start_ms'] - 150) or hypot(x, y) > 1.24:
            continue
        future = z[(z[:, 0] >= dt) & (z[:, 0] <= dt + 430)]
        for t1, x1, y1, r1 in future:
            if t1 - dt < 130:
                continue
            v = np.array([x1 - x, y1 - y]) / (t1 - dt)
            speed = np.linalg.norm(v)
            if not 0.0016 < speed < 0.012:
                continue
            intercept = np.array([x, y])
            if goalie and y < -0.38:
                intercept[1] += 0.38
            back = -np.dot(intercept, v) / speed**2
            closest = np.linalg.norm(intercept + v * back)
            if back > 90 or back < -320 or closest > 0.4:
                continue
            release = dt + back
            if release < -950:
                continue
            err = np.linalg.norm(future[:, 1:3] - [x, y] - (future[:, 0, None] - dt) * v, axis=1)
            ok = future[err < 0.16]
            span = ok[-1, 0] - dt
            if len(ok) < 4 or span < 140 or span * speed < 0.55:
                continue
            nearby = z[(z[:, 0] >= release - 260) & (z[:, 0] <= release + 120)]
            dists = np.linalg.norm(nearby[:, 1:3], axis=1)
            close = nearby[(dists <= 0.48) & (dists <= nearby[:, 3] + 0.055)]
            others = int(np.sum((nearby[:, 3] <= 0.38) & (nearby[:, 3] + 0.08 < dists)))
            if others >= 2 and not len(close):
                continue
            if len(close) == 0 and (r < 0.6 or hypot(x, y) > r + 0.08):
                continue
            score = (
                min(8, len(ok)) * 0.2
                + min(4, len(close)) * 0.25
                + min(0.9, span * speed)
                - abs(release) / 680
                - closest
                + back / 1000
                - others * 0.15
            )
            candidates.append(
                (
                    score,
                    dict(
                        t=int(release),
                        near=len(close),
                        others=others,
                        frames=len(ok),
                        speed=round(float(speed) * 1000, 2),
                        gap=int(-back),
                        min=round(float(closest), 2),
                    ),
                )
            )
    return max(candidates, key=lambda x: x[0])[1] if candidates else None
