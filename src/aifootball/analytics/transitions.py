"""Resolve contested possession changes using direct player observations and ball motion."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import hypot

import polars as pl

from aifootball.analytics.continuity import distance, overlaps
from aifootball.analytics.possession import BallPath


class EstimatedPath:
    """Time index for estimates kept separate from measured touches."""

    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda point: point['ts'])
        self.times = [r['ts'] for r in self.rows]

    def window(self, a, b):
        return self.rows[bisect_left(self.times, a) : bisect_right(self.times, b)]


def locations(state, period, side_map):
    frames = defaultdict(list)
    players = state.filter(
        ~pl.col('interpolated'),
        pl.col('ts').is_between(*period['span']),
        pl.col('role').is_in(['player', 'goalkeeper']),
    )
    for f, k, team, x, y in players.select('frame_id', 'track_id', 'team', 'x_m', 'y_m').iter_rows():
        if team in side_map:
            frames[f].append((k, side_map[team], x, y))
    return frames


def proximity(points, frames, side):
    own = opp = marked = 0
    rivals = Counter()
    for r in points:
        home = away = 100
        rival = None
        for k, s, x, y in frames[r['frame_id']]:
            d = hypot(r['x_m'] - x, r['y_m'] - y)
            if s == side:
                home = min(home, d)
            elif d < away:
                away = d
                rival = k
        if home <= 1.2:
            marked += 1
        if home <= 1.2 and away - home >= 0.45:
            own += 1
        if away <= 1.2 and home - away >= 0.45:
            opp += 1
            rivals[rival] += 1
    return own, opp, marked, max(rivals.values(), default=0)


def decisive(events):
    return any(
        z['kind'] in {'shot', 'save', 'interception', 'pickup', 'tackle', 'shot_block'}
        or (z['kind'] == 'pass' and z.get('success'))
        for z in events
    )


def assigned(path, z):
    return [q for q in path.window(z['start'], z['end']) if path.side(q) == z['side']]


def misleading(path, frames, z, events):
    # A pass across a defender can produce both recovery and failed-pass events.
    if decisive(events) or z['end'] - z['start'] > 2.65 or z.get('keeper') is not None:
        return False
    obs = path.window(z['start'], z['end'])
    touches = assigned(path, z)
    if len(obs) < 5 or len(touches) < 3:
        return False
    x, y, mark, one = proximity(touches, frames, z['side'])
    if x >= 5 and x >= len(touches) * 0.20:
        return False
    if one >= 5 and one >= len(touches) * 0.45 and x <= 0.15 * len(touches):
        return True
    motion = distance(obs[0], obs[-1])
    straight = motion / max(0.01, sum(distance(u, v) for u, v in zip(obs, obs[1:])))
    speed = distance(touches[0], touches[-1]) / max(0.01, touches[-1]['ts'] - touches[0]['ts'])
    if len(touches) < 6 and not y:
        return False
    if straight >= 0.94 and motion >= 4 and speed > 4.5 and mark <= len(touches) * 0.45:
        return True
    if (
        len(touches) >= 6
        and mark <= len(touches) * 0.12
        and (one >= 4 or straight > 0.95 or (motion >= 4 and not any(q['kind'] == 'carry' for q in events)))
    ):
        return True
    return False


def shadowed(path, frames, left, z, right, events):
    # With a temporarily missing attacker, the marker can inherit the ball until
    # a new track picks up the runner. Require visible same-side control either
    # side of the break, with only a recovery attributed to the marker.
    if not 2.6 < z['end'] - z['start'] <= 5 or any(q['kind'] != 'recovery' for q in events):
        return False
    inside = assigned(path, z)
    if len(inside) < 12 or len({q['track_id'] for q in inside}) != 1:
        return False
    before = path.window(left['end'] - 0.5, left['end'])
    after = path.window(right['start'], right['start'] + 0.5)
    if not before or not after or min(map(path.edge, inside)) < 0.4:
        return False
    side = right['side']

    def dominant(points):
        return Counter(q['track_id'] for q in points if path.side(q) == side).most_common(1)

    first, last = dominant(before), dominant(after)
    if not first or not last or min(first[0][1], last[0][1]) < 4 or first[0][0] == last[0][0]:
        return False
    if distance(before[-1], inside[0]) > 1.5 or distance(inside[-1], after[0]) > 1.5:
        return False
    obs = [q for q in inside if any(k in (first[0][0], last[0][0]) for k, s, x, y in frames[q['frame_id']])]
    n = len(inside)
    own, _, _, one = proximity(obs, frames, z['side'])
    return len(obs) < 0.7 * n and one >= 0.25 * n and own <= 0.1 * n


def cut(path, frames, left, right, estimates):
    """Trace the receiving player back to the first sustained advantage inside a duel."""
    a, b = left['start'], left['end']
    obs = path.window(right['start'], right['start'] + 0.9)
    ids = Counter(q['track_id'] for q in obs if path.side(q) == right['side'] and q['track_id'] is not None)
    if not ids or max(ids.values()) < 4:
        return
    k = ids.most_common(1)[0][0]
    hits = []
    for q in path.window(max(a, b - 3.5), b):
        players = frames[q['frame_id']]
        runner = next(
            (hypot(x - q['x_m'], y - q['y_m']) for kk, s, x, y in players if kk == k and s == right['side']), None
        )
        if runner is None or runner > 1.2:
            continue
        rival = min((hypot(x - q['x_m'], y - q['y_m']) for kk, s, x, y in players if s == left['side']), default=100)
        if rival - runner < 0.45:
            continue
        if hits and q['ts'] - hits[-1]['ts'] > 0.32:
            u = hits[-1]['ts']
            if q['ts'] - u > 0.65 or not any(
                abs(g['start'] - u) < 0.05 and abs(g['end'] - q['ts']) < 0.05 for g in estimates.window(u, q['ts'])
            ):
                hits = []
        hits.append(q)
    if len(hits) < 6 or hits[-1]['ts'] - hits[0]['ts'] < 0.3 or b - hits[0]['ts'] < 0.45:
        return
    if min(path.edge(q) for q in hits) < 0.65:
        return
    if hits[-1]['ts'] < b - 0.45:
        # A player can push the ball ahead while his marker is credited with a pass.
        u, v = hits[-1]['ts'], right['start'] + 0.08
        roll = sorted(path.window(u, v) + estimates.window(u, v), key=lambda q: q['ts'])
        if (
            len(roll) < 6
            or b - hits[-1]['ts'] > 1.7
            or distance(roll[0], roll[-1]) < 0.9 * sum(distance(u, v) for u, v in zip(roll, roll[1:]))
        ):
            return
        if any(distance(q, r) > 3 or r['ts'] - q['ts'] > 0.4 for q, r in zip(roll, roll[1:])):
            return
    return hits[0]['ts']


def merge(left, right, why, duel=()):
    return dict(
        left,
        end=right['end'],
        boundary=right['boundary'],
        sources=left['sources'] + right['sources'],
        deflections=left['deflections']
        + right['deflections']
        + [k for z in duel for k in z['sources'] + z['deflections']],
        v5=why,
        edits=[*left['edits'], *right['edits'], why],
        contact_reason='',
    )


def transitions(rows, samples, meta, period, side_map, actions, state, gaps):
    path = BallPath(samples, meta, side_map)
    frames = locations(state, period, side_map)
    events = {z['id']: z for z in actions}

    def evidence(e):
        return [events[k] for k in e['actions'] if k in events]

    def blocked(a, b):
        return overlaps(a, b, meta['replays']) or any(
            min(b, y) - max(a, x) > 0.4 for x, y in period['stops'] if y - x > 2
        )

    estimates = EstimatedPath(gaps)
    result = []
    for row in rows:
        if len(result) >= 2:
            left, z = result[-2:]
            gap = row['start'] - left['end']
            if (
                left['side'] == row['side'] != z['side']
                and not left['contact_reason']
                and not row['contact_reason']
                and z['contact_reason'] != 'keeper_conflict'
                and gap <= 5
                and not blocked(left['end'], row['start'])
                and not any(
                    e['kind'] in {'shot', 'save'} and e['start_ms'] / 1000 >= left['end'] - 0.75 for e in evidence(left)
                )
                and (
                    (gap <= 3.35 and misleading(path, frames, z, evidence(z)))
                    or shadowed(path, frames, left, z, row, evidence(z))
                )
            ):
                result[-2:] = [merge(left, row, 'challenge', [z])]
                continue
        result.append(row.copy())
    for left, r in zip(result, result[1:]):
        if (
            left['side'] == r['side']
            or left['contact_reason']
            or r['contact_reason'] == 'keeper_conflict'
            or r['start'] - left['end'] > 0.55
            or left.get('v5')
            or left.get('keeper') is not None
        ):
            continue
        t = cut(path, frames, left, r, estimates)
        if (
            t is not None
            and r['start'] - t < 1.5
            and any(0 <= a - r['start'] < 1 and b - a >= 5 for a, b in period['stops'])
        ):
            continue
        if (
            t is None
            or blocked(t, r['start'])
            or decisive([z for z in evidence(left) if z['start_ms'] / 1000 >= t - 0.15])
        ):
            continue
        left_side = assigned(path, left)
        own, _, _, one = proximity(left_side, frames, left['side'])
        if not r['contact_reason'] and (t - left['start'] < 1 or (not own and one >= len(left_side) * 0.5)):
            if (
                not left.get('v4')
                and t - left['start'] < 2.8
                and (own < 0.25 * len(left_side) and one >= 0.25 * len(left_side))
                and not any(e['kind'] in {'shot', 'save', 'interception', 'tackle'} for e in evidence(left))
                and not blocked(left['start'], r['start'])
            ):
                left['absorbed'] = True
                r['start'] = left['start']
                r['deflections'] = [*left['sources'], *left['deflections'], *r['deflections']]
                r['v5'] = 'reassigned'
            continue
        if (
            not r['contact_reason']
            and not decisive(evidence(left))
            and left['end'] - left['start'] < 5
            and own < 0.75 * len(left_side)
        ):
            if own < 0.40 * len(left_side) or t - left['start'] < 2.5 or one < 10:
                continue
        if r['contact_reason'] and r['end'] - t < 1.6:
            continue
        left.update(end=t, v5='switch', boundary='opponent')
        r.update(start=t, v5='switch', contact_reason='')
    kept = [e for e in result if not e.get('absorbed')]
    return reconnect(kept, path, estimates, period, events, state)


def reconnect(rows, path, estimates, period, events, state):
    result = []
    for i, r in enumerate(rows):
        if r['contact_reason'] == 'short_contact':
            sprint = breakaway(
                r, path, period, events, state, rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None
            )
            if sprint:
                r = sprint
        if (
            result
            and r.get('v5') == 'reassigned'
            and result[-1]['side'] == r['side']
            and not result[-1]['contact_reason']
            and r['start'] - result[-1]['end'] < 0.25
            and not overlaps(result[-1]['end'], r['start'], period['stops'] + path.meta['replays'])
        ):
            result[-1] = merge(result[-1], r, 'challenge')
            continue
        if not result or r['contact_reason'] or r.get('v5'):
            result.append(r)
            continue
        left = result[-1]
        a, b = left['end'], r['start']
        if (
            left['side'] != r['side']
            or left['contact_reason']
            or left.get('v5') not in (None, 'challenge')
            or b - a > 2.5
            or b - a < 0.25
            or overlaps(a, b, path.meta['replays'] + period['stops'])
            or any(
                e['kind'] in {'shot', 'save', 'interception', 'tackle', 'pickup', 'shot_block', 'turnover'}
                and a - 0.6 <= e['start_ms'] / 1000 <= b + 0.25
                for e in events.values()
            )
        ):
            result.append(r)
            continue
        points = path.window(a - 0.16, b + 0.16)
        filled = estimates.window(a, b)
        trace = sorted(path.window(a, b) + filled, key=lambda z: z['ts'])
        if (
            len(points) >= 4
            and len(filled) >= 3
            and min(map(path.edge, points)) >= 0.6
            and not any(path.side(q) not in (left['side'], None) for q in points)
            and trace[0]['ts'] - a <= 0.48
            and b - trace[-1]['ts'] <= 0.2
            and trace[-1]['ts'] - trace[0]['ts'] >= 0.45 * (b - a)
            and all(
                y['ts'] - x['ts'] < 0.14 and distance(x, y) <= 1 + 22 * (y['ts'] - x['ts'])
                for x, y in zip(trace, trace[1:])
            )
            and distance(points[0], points[-1]) >= 1.5
        ):
            result[-1] = merge(left, r, 'flight')
        else:
            result.append(r)
    return result


def breakaway(r, path, period, events, state, left, right):
    carry = next((events[k] for k in r['actions'] if k in events and events[k]['kind'] == 'carry'), None)
    if not carry or not carry.get('end_xy') or not carry.get('start_xy'):
        return
    a, b = r['start'], r['end']
    forward = 1 if carry['direction'] == 'right' else -1
    if (
        forward * (carry['end_xy'][0] - carry['start_xy'][0]) < 2
        or b - a < 0.65
        or min(carry['end_xy'][1], path.meta['width'] - carry['end_xy'][1]) < 2
    ):
        return
    lo = max(a - 1, period['span'][0], left['end'] if left else 0)
    hi = min(b + 1.35, period['span'][1], right['start'] if right else period['span'][1])
    if overlaps(lo, hi, path.meta['replays'] + period['stops']):
        return
    direct = assigned(path, r)
    if sum(q['track_id'] == carry['track_id'] for q in direct) < 4:
        return
    carrier = (
        state.filter(pl.col('track_id') == carry['track_id'], ~pl.col('interpolated'), pl.col('ts').is_between(lo, hi))
        .sort('ts')
        .to_dicts()
    )
    if (
        not carrier
        or any(path.side(q) != r['side'] for q in carrier)
        or any(y['ts'] - x['ts'] > 0.22 for x, y in zip(carrier, carrier[1:]))
    ):
        return
    if forward * (carrier[-1]['x_m'] - carrier[0]['x_m']) < 4:
        return
    near = path.window(lo, a)
    start = carrier[0]['ts']
    if any(path.side(q) not in (None, r['side']) for q in near):
        start = max(start, max(q['ts'] for q in near if path.side(q) not in (None, r['side'])))
    if start >= a or a - start < 0.25:
        return
    follows = path.window(b, hi + 0.25)
    end = b
    for q in follows:
        x = q['x_m'] if forward < 0 else path.meta['length'] - q['x_m']
        if overlaps(b, q['ts'], path.meta['replays'] + period['stops']):
            return
        # A first opposing touch at the goal can end a breakaway (e.g. a save).
        # Never extend past that touch or through an earlier turnover.
        if -0.5 <= x < 4 and abs(q['y_m'] - path.meta['width'] / 2) < 3:
            end = min(q['ts'], hi)
            break
        if path.side(q) not in (None, r['side']):
            return
    if end == b or end - start < 1.6:
        return
    return dict(r, start=start, end=end, v5='breakaway', contact_reason='', direct_start=a, direct_end=b)
