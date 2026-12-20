"""Extend a team sequence through measured travel after its last touch."""

from math import dist

from aifootball.analytics.continuity import distance, overlaps


def _intercept(path, shot, response, end, side):
    """Linked block or save gives a landing time, even at low frame coverage."""
    origin, target = shot.get('start_xy'), response.get('start_xy')
    if not origin or not target:
        return None
    if any(not (0 <= x <= path.meta['length'] and 0 <= y <= path.meta['width']) for x, y in (origin, target)):
        return None
    stop = response['start_ms'] / 1000
    elapsed = stop - shot['start_ms'] / 1000
    if stop - end < 0.12 or not 0 < elapsed <= 1.25:
        return None
    length = dist(origin, target)
    if length < 3 or not 6 <= length / elapsed <= 32:
        return None
    points = path.window(end, stop - 0.001)
    if not any(path.side(q) is None for q in points):
        return None
    if any(path.edge(q) < 0 or path.side(q) not in (side, None) for q in points):
        return None
    # A linked event alone cannot establish that the ball reached this target.
    # Require direct observations along a nearly straight line to the block.
    coords = [origin, *((q['x_m'], q['y_m']) for q in points), target]
    if length < 0.90 * sum(dist(x, y) for x, y in zip(coords, coords[1:])):
        return None
    return stop


def _travel(path, side, end, limit):
    points = path.window(end - 0.16, min(limit, end + 0.12))
    if not points:
        return None
    first = min(points, key=lambda q: abs(q['ts'] - end))
    if path.side(first) not in (side, None) or path.edge(first) < 0:
        return None
    last = first
    length = 0.0
    free = 0
    for q in path.window(first['ts'], limit)[1:]:
        dt = q['ts'] - last['ts']
        step = distance(last, q)
        if dt > 0.4 or step > 25 * dt + 1 or path.edge(q) < 0 or path.side(q) not in (None, side):
            break
        if path.side(q) == side and (free or q['ts'] > end + 0.4):
            break
        if not path.side(q):
            free += 1
        length += step
        last = q
    elapsed = last['ts'] - first['ts']
    moved = distance(last, first)
    if free < 3 or last['ts'] - end < 0.3 or moved < max(3, 0.90 * length) or not 4 <= moved / elapsed <= 25:
        return None
    return last['ts']


def extend(rows, path, period, actions):
    """Retain row identity, starts and upstream decisions. Treat contacts as hard limits."""
    result = [dict(row) for row in rows]
    for i, row in enumerate(result):
        if row.get('v7') or row.get('contact_reason'):
            continue
        end, side = row['end'], row['side']
        limit = min(end + 2.2, period['span'][1])
        if i + 1 < len(rows):
            limit = min(limit, rows[i + 1]['start'])
        for start, stop in (*period['stops'], *path.meta['replays']):
            if stop > end:
                limit = min(limit, start)
        if limit - end < 0.12:
            continue
        events = sorted(
            (e for e in actions if end - 0.12 <= e['start_ms'] / 1000 <= limit),
            key=lambda e: e['start_ms'],
        )
        shot = next(
            (e for e in events if e['kind'] == 'shot' and e['side'] == side and e['start_ms'] / 1000 <= end + 0.001),
            None,
        )
        # Free motion after an unsuccessful pass or a clearance is
        # insufficient to attribute that flight to the prior team.
        if not shot:
            continue
        barrier = next(
            (e for e in events if e['side'] != side or e['kind'] == 'turnover' or e['start_ms'] / 1000 > end + 0.001),
            None,
        )
        if barrier:
            limit = min(limit, barrier['start_ms'] / 1000)
        if limit - end < 0.12:
            continue
        if (
            barrier
            and barrier['kind'] in ('save', 'shot_block')
            and barrier['side'] != side
            and shot.get('id')
            and barrier.get('shot_id') == shot['id']
        ):
            stop = _intercept(path, shot, barrier, end, side)
        else:
            stop = _travel(path, side, end, limit)
        if stop and not overlaps(end, stop, path.meta['replays']):
            row.update(end=stop, v7='shot_flight')
    return result
