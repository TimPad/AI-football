"""Bounded offline ball reconstruction. Estimated positions are never ownership observations."""

from math import hypot, isfinite

import polars as pl

from aifootball.analytics.continuity import distance, overlaps

MAX_FLIGHT_SPEED = 25.0
MAX_GAP = 2.1
SHORT_GAP = 1.5


def _velocity(rows, i, step, blocked):
    """Estimate approach/departure velocity from a short measured baseline outside the hole."""
    anchor = rows[i]
    j = i + step
    far = anchor
    while 0 <= j < len(rows):
        r = rows[j]
        dt = abs(anchor['ts'] - r['ts'])
        if dt > 0.25 or abs(far['ts'] - r['ts']) > 0.13 or r['team'] not in (None, anchor['team']):
            break
        far = r
        j += step
    dt = far['ts'] - anchor['ts']
    if abs(dt) < 0.08 or overlaps(min(anchor['ts'], far['ts']), max(anchor['ts'], far['ts']), blocked):
        return None
    return (far['x_m'] - anchor['x_m']) / dt, (far['y_m'] - anchor['y_m']) / dt


def _tangent(rows, i, step, blocked, vx, vy):
    # A kick, a turn or a bad detection can make extrapolated endpoints diverge.
    # Limit the departure from the straight chord and reject unstable tangents.
    value = _velocity(rows, i, step, blocked)
    if value is None:
        return 0.0, 0.0
    ux, uy = value
    change = hypot(ux - vx, uy - vy)
    if change > 12 or hypot(ux, uy) > MAX_FLIGHT_SPEED:
        return 0.0, 0.0
    weight = min(0.5, 3 / max(0.01, change))
    return weight * (ux - vx), weight * (uy - vy)


def _carrier(a, b, frames, players):
    """Validate a continuous carrier track, independent of the ball locations in the hole."""
    track = a['track_id']
    if track is None or b['track_id'] != track or not a['team'] or a['team'] != b['team']:
        return None
    points = []
    for frame in frames:
        p = players.get((frame, track))
        if p is None or p[0] != a['team']:
            return None
        points.append(p[1:])
    if max(distance(anchor, dict(x_m=p[0], y_m=p[1])) for anchor, p in [(a, points[0]), (b, points[-1])]) > 1.5:
        return None
    dt = (b['ts'] - a['ts']) / (len(frames) - 1)
    if any(hypot(q[0] - p[0], q[1] - p[1]) > 9 * dt + 0.13 for p, q in zip(points, points[1:])):
        return None
    return points


def _inside(x, y, meta):
    return 0 <= x <= meta['length'] and 0 <= y <= meta['width']


def _bridge(i, rows, players, meta, blocked, side_map):
    a, b = rows[i : i + 2]
    dt = b['ts'] - a['ts']
    n = round(dt * meta['fps'])
    if n < 2 or dt > MAX_GAP or a.get('period') != b.get('period'):
        return []
    if any(not _inside(r['x_m'], r['y_m'], meta) for r in (a, b)) or overlaps(a['ts'], b['ts'], blocked):
        return []
    frame_step, rem = divmod(b['frame_id'] - a['frame_id'], n)
    if rem or frame_step < 1 or abs(dt * meta['fps'] - n) > 0.3:
        return []
    teams = {r['team'] for r in (a, b) if r['team'] is not None}
    if not teams.issubset(side_map) or len(teams) > 1:
        return []
    team = a['team'] if a['team'] == b['team'] else None
    vx = (b['x_m'] - a['x_m']) / dt
    vy = (b['y_m'] - a['y_m']) / dt
    if hypot(vx, vy) > MAX_FLIGHT_SPEED:
        return []
    frames = list(range(a['frame_id'], b['frame_id'] + 1, frame_step))
    carrier = _carrier(a, b, frames, players)
    if carrier is None and dt > (1.2 if team else 0.75):
        return []
    if dt > SHORT_GAP:
        # Longer losses need an uninterrupted player track plus direct
        # possession on at least one flank beyond the two endpoint frames.
        supporting = [
            r
            for r in rows[max(0, i - 12) : i] + rows[i + 2 : i + 14]
            if min(abs(r['ts'] - a['ts']), abs(r['ts'] - b['ts'])) <= 0.5
            and r['track_id'] == a['track_id']
            and r['team'] == team
            and not overlaps(min(a['ts'], r['ts']), max(b['ts'], r['ts']), blocked)
        ]
        if len(supporting) < 3 or hypot(vx, vy) > 5:
            return []
    ux, uy = _tangent(rows, i, -1, blocked, vx, vy)
    wx, wy = _tangent(rows, i + 1, 1, blocked, vx, vy)
    method = 'motion' if any((ux, uy, wx, wy)) else 'linear'
    if carrier is not None:
        method = 'carrier'
    if method == 'linear' and dt > 0.45:
        return []
    points = []
    prev = a
    for j in range(1, n):
        t = j / n
        x = a['x_m'] + t * vx * dt
        y = a['y_m'] + t * vy * dt
        # Cubic Hermite correction relative to the chord. At the two
        # observed endpoints the correction is zero by construction.
        dx = t * (1 - t) * dt * ((1 - t) * ux - t * wx)
        dy = t * (1 - t) * dt * ((1 - t) * uy - t * wy)
        # An almost stationary ball often has a moving player next to it.
        # Use the player's observed path as a constraint, not a proxy for the ball.
        # A small correction is indistinguishable from normal tracking jitter.
        damp = 0 if carrier is not None else max(0.0, 1 - 0.06 / max(0.001, hypot(dx, dy)))
        x += dx * damp
        y += dy * damp
        if dt > SHORT_GAP:
            method = 'long_carrier'
        if carrier is not None and hypot(x - carrier[j][0], y - carrier[j][1]) > 1.8:
            return []
        if not _inside(x, y, meta) or not isfinite(x + y):
            return []
        r = dict(
            ts=a['ts'] + t * dt,
            frame_id=frames[j],
            team=team,
            track_id=a['track_id'] if carrier else None,
            x_m=x,
            y_m=y,
            interpolated=True,
            method=method,
            start=a['ts'],
            end=b['ts'],
        )
        if distance(r, prev) > MAX_FLIGHT_SPEED * dt / n:
            return []
        points.append(r)
        prev = r
    if distance(b, prev) > MAX_FLIGHT_SPEED * dt / n:
        return []
    return points


def fill_gaps(samples, state, meta, period, side_map):
    """Return only estimated rows between direct anchors in one period.

    Team is context shared by both anchors, never inferred from proximity.
    Track IDs are local to the continuous measured carrier. Replays, inferred
    stops and opposing teams at the two ends are hard boundaries.
    """
    lo, hi = period['span']
    blocked = [*period['stops'], *meta['replays']]
    rows = [r for r in samples if not r['interpolated'] and lo <= r['ts'] <= hi]
    gaps = [
        i
        for i, (a, b) in enumerate(zip(rows, rows[1:]))
        if 1.5 < (b['ts'] - a['ts']) * meta['fps'] and b['ts'] - a['ts'] <= MAX_GAP
    ]
    if not gaps:
        return []
    tracks = {
        rows[i]['track_id']
        for i in gaps
        if rows[i]['track_id'] is not None and rows[i]['track_id'] == rows[i + 1]['track_id']
    }
    players = {}
    if tracks and not state.is_empty():
        direct = state.filter(
            ~pl.col('interpolated'),
            pl.col('ts').is_between(lo, hi),
            pl.col('track_id').is_in(tracks),
            pl.col('role').is_in(['player', 'goalkeeper']),
        )
        players = {
            (frame, track): (team, x, y)
            for frame, track, team, x, y in direct.select('frame_id', 'track_id', 'team', 'x_m', 'y_m').iter_rows()
        }
    return [point for i in gaps for point in _bridge(i, rows, players, meta, blocked, side_map)]
