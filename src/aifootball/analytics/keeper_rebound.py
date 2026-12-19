"""Look for a direct, deflected shot at an observed goalkeeper, without roster data."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist, hypot, isfinite

import polars as pl

from aifootball.analytics.events import SHOT_SPEED_MS, SHOT_WINDOW_S
from aifootball.geometry.registration import frame_homographies
from aifootball.perception.ball import MAX_BALL_SPEED_MS


@dataclass(frozen=True)
class _Ball:
    t: float
    frame: int
    pixel: tuple[float, float]
    x: float
    y: float
    confidence: float


def _samples(raw, registration, venue, starts):
    # At most one second to contact and 180 ms of recorded rebound.
    balls = raw.filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.6))
    balls = balls.filter(pl.any_horizontal(pl.col('ts').is_between(t, t + SHOT_WINDOW_S + 0.18) for t in starts))
    balls = balls.filter(pl.len().over('frame_id') == 1)
    if balls.is_empty():
        return []
    frames = frame_homographies(registration.filter(pl.col('frame_id').is_in(balls['frame_id'].implode())))
    reference = venue.require_homography()
    samples = []
    for frame, t, x, y, c in balls.select(
        'frame_id', 'ts', (pl.col('x1') + pl.col('x2')) / 2, (pl.col('y1') + pl.col('y2')) / 2, 'conf'
    ).iter_rows():
        if frame not in frames:
            continue
        u, v, w = reference @ frames[frame] @ [x, y, 1]
        if abs(w) > 1e-8 and isfinite(u / w) and isfinite(v / w):
            samples.append(_Ball(t, frame, (x, y), float(u / w), float(v / w), c))
    return sorted(samples, key=lambda p: p.t)


def _keepers(tracks, state, samples):
    """Two overlapping boxes give no evidence of which player blocked the shot."""
    pixels = {p.frame: p.pixel for p in samples}
    observed = pl.col('frame_id').is_in(list(pixels))
    contacts = defaultdict(list)
    for f, k, x, y, r, b, role, team in (
        tracks.filter(observed).select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'role', 'team').iter_rows()
    ):
        u, v = pixels[f]
        if x <= u <= r and y <= v <= b:
            contacts[f].append((k, role, team))
    result = {}
    for f, k, x, y in (
        state.filter(observed & ~pl.col('interpolated')).select('frame_id', 'track_id', 'x_m', 'y_m').iter_rows()
    ):
        if len(contacts[f]) == 1 and contacts[f][0][:2] == (k, 'goalkeeper'):
            result[f] = (k, contacts[f][0][2], (x, y))
    return result


def _flight(points):
    a, b = points[0], points[-1]
    dt = b.t - a.t
    if not 0.075 <= dt <= 0.18:
        return None
    vx, vy = (b.x - a.x) / dt, (b.y - a.y) / dt
    if any(hypot(p.x - a.x - vx * (p.t - a.t), p.y - a.y - vy * (p.t - a.t)) > 0.2 for p in points):
        return None
    return vx, vy, hypot(vx, vy)


def _deflected(points, gx, mid):
    """Incoming line intersects the 3 m goal. Outgoing line turns at least 60 degrees."""
    a, b = points[2:4]
    sign = 1 if gx else -1
    if any(not (0 < sign * (gx - p.x) <= 4 and abs(p.y - mid) < 2.5) for p in (a, b)):
        return False
    if any(not 0 < q.t - p.t <= 0.10 for p, q in pairwise(points)):
        return False
    if hypot(a.x - b.x, a.y - b.y) > MAX_BALL_SPEED_MS * (b.t - a.t):
        return False
    lead, tail = _flight(points[:3]), _flight(points[3:])
    if not lead or not tail:
        return False
    vx, vy, speed = lead
    wx, wy, exit_speed = tail
    return (
        sign * vx > 0
        and SHOT_SPEED_MS <= speed <= MAX_BALL_SPEED_MS
        and abs(a.y + (gx - a.x) * vy / vx - mid) <= 1.5
        and 4 <= exit_speed <= MAX_BALL_SPEED_MS
        and sign * wx < 0
        and vx * wx + vy * wy <= 0.5 * speed * exit_speed
    )


def _contacts(shot, samples, times, keepers, index, spans, venue, replays):
    start = shot['start_ms'] / 1000
    lo, hi = spans[shot['period'] - 1]
    team = 'B' if shot['team'] == 'A' else 'A'
    gx = venue.length_m if shot['direction'] == 'right' else 0
    mid = venue.width_m / 2
    for i in range(max(2, bisect_left(times, start)), min(len(samples) - 4, bisect_left(times, start + 1))):
        points = samples[i - 2 : i + 5]
        a, b = points[2:4]
        t = (a.t + b.t) / 2
        if not lo <= start <= points[0].t or points[-1].t > hi or t > start + 1:
            continue
        if any(start <= q and p <= points[-1].t for p, q in replays):
            continue
        one, two = keepers.get(a.frame), keepers.get(b.frame)
        if not one or not two or one[:2] != two[:2] or one[1] != team:
            continue
        k = one[0]
        if k not in index or index[k]['team'] != team or index[k]['role'] != 'goalkeeper':
            continue
        if not any(x <= a.t and b.t < y for x, y in index[k]['intervals']):
            continue
        if not all(dist(row[2], (gx, mid)) <= 6 for row in (one, two)) or not _deflected(points, gx, mid):
            continue
        ms = round(t * 1000)
        yield dict(
            period=shot['period'],
            kind='save',
            team=team,
            track_id=k,
            start_ms=ms,
            end_ms=ms,
            start_xy=[round((a.x + b.x) / 2, 3), round((a.y + b.y) / 2, 3)],
            end_xy=None,
            direction='left' if gx else 'right',
            sequence=None,
            recipient_track_id=None,
            opponent_track_id=None,
            opponent_ms=None,
            success=None,
            on_target=None,
            confidence=round(min(p.confidence for p in points), 3),
            excluded=False,
            evidence='rebound',
        )


def rebound_saves(*, ledger, state, tracks, index, spans, venue, replays, registration, raw):
    """Add only isolated shot–save pairs. Never rewrite the input or an existing save."""
    rows = sorted((r.copy() for r in ledger), key=lambda r: (r['period'], r['start_ms']))
    if raw is None or registration is None or raw.is_empty() or registration.is_empty():
        return rows
    events = [r for r in rows if r['kind'] in ('shot', 'shot_block', 'save')]
    shots = []
    for r in events:
        if r['kind'] != 'shot' or r['excluded'] or r.get('evidence') or not 1 <= r['period'] <= len(spans):
            continue
        shooter = index.get(r['track_id'])
        if r['direction'] not in ('left', 'right') or not shooter or shooter['team'] != r['team']:
            continue
        if not any(round(a * 1000) <= r['start_ms'] <= round(b * 1000) for a, b in shooter['intervals']):
            continue
        shots.append(r)
    if not shots:
        return rows
    samples = _samples(raw, registration, venue, {r['start_ms'] / 1000 for r in shots})
    if len(samples) < 7:
        return rows
    times = [p.t for p in samples]
    keepers = _keepers(tracks, state, samples)
    for shot in shots:
        hits = list(_contacts(shot, samples, times, keepers, index, spans, venue, replays))
        if len(hits) != 1:
            continue
        save = hits[0]
        if any(
            r is not shot
            and r['period'] == shot['period']
            and abs(r['start_ms'] - save['start_ms']) <= SHOT_WINDOW_S * 1000
            for r in events
        ):
            continue
        shot['on_target'] = True
        rows.append(save)
        events.append(save)
    return sorted(rows, key=lambda r: (r['period'], r['start_ms']))
