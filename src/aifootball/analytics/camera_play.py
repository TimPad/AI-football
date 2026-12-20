"""Recover touchline releases from the image plane, including off-court takers."""

from bisect import bisect_left, bisect_right
from math import hypot, isfinite

import polars as pl

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.possession import BallPath


def image_distance(p, q):
    return hypot(p['u'] - q['u'], p['v'] - q['v'])


class Stream:
    def __init__(self, frame, span):
        self.rows = frame.filter(pl.col('ts').is_between(*span)).sort('ts').to_dicts()
        self.times = [r['ts'] for r in self.rows]

    def window(self, a, b):
        return self.rows[bisect_left(self.times, a) : bisect_right(self.times, b)]


def quick_release(ball, q, meta, stops):
    t = q['ts']
    if not (
        q['team']
        and q['dist'] < 0.7
        and (q['rival'] is None or q['rival'] > q['dist'] + 0.15)
        and q['conf'] > 0.2
        and 0.05 < min(q['y_m'], meta['width'] - q['y_m']) < 1.3
        and 1 < q['x_m'] < meta['length'] - 1
    ):
        return False
    if not any(a < t - 1.6 and t <= b for a, b in stops):
        return False
    if any(distance(x, q) < 2 for x in ball.window(t - 0.45, t - 0.001)):
        return False
    chain = initial(ball, q)
    return (
        len(chain) >= 7
        and chain[1]['ts'] < t + 0.16
        and sum(x['conf'] > 0.5 for x in chain) >= 5
        and abs(chain[-1]['y_m'] - q['y_m']) > 4
        and 3 < chain[-1]['y_m'] < meta['width'] - 3
        and all(distance(x, y) < 24 * (y['ts'] - x['ts']) + 0.45 for x, y in zip(chain, chain[1:]))
    )


def setups(ball, meta, stops):
    for q in ball.rows:
        t = q['ts']
        if quick_release(ball, q, meta, stops):
            yield q
            continue
        if not (
            q['team']
            and q['dist'] < 0.85
            and (q['rival'] is None or q['rival'] > q['dist'] + 0.18)
            and q['conf'] > 0.16
            and -0.65 <= min(q['y_m'], meta['width'] - q['y_m']) < 1.2
            and 0.5 < q['x_m'] < meta['length'] - 0.5
        ):
            continue
        if not overlaps(t - 1, t + 0.6, stops):
            continue
        if any(distance(q, x) < 0.36 for x in ball.window(t + 0.001, t + 0.25)):
            continue
        before = [
            x
            for x in ball.window(t - 0.65, t)
            if distance(x, q) < 0.4 and x['track_id'] == q['track_id'] and x['team'] == q['team']
        ]
        if len(before) < 4 or before[0]['ts'] > t - 0.22:
            continue
        if any(distance(q, x) < 0.32 for x in ball.window(t + 0.25, t + 0.9)):
            continue
        if overlaps(t - 0.4, t + 0.6, meta['replays']):
            continue
        yield q


def line(q, x, dt):
    alpha = dt / (x['ts'] - q['ts'])
    return q['u'] + alpha * (x['u'] - q['u']), q['v'] + alpha * (x['v'] - q['v'])


def initial(ball, q):
    """Fit competing initial directions. Do not select a stationary false ball."""
    t = q['ts']
    nearby = [x for x in ball.window(t + 0.02, t + 0.62) if x['conf'] > 0.16 and image_distance(q, x) > 10]
    best = []
    for r in nearby:
        d = image_distance(q, r)
        if not (90 < d < 2350 * (r['ts'] - t) and d > 240 * (r['ts'] - t)):
            continue
        chain = [q]
        for x in nearby:
            if x['ts'] <= chain[-1]['ts']:
                continue
            u, v = line(q, r, x['ts'] - t)
            if hypot(x['u'] - u, x['v'] - v) > 19 + 0.075 * image_distance(q, x):
                continue
            if image_distance(q, x) < image_distance(q, chain[-1]) - 5:
                continue
            chain.append(x)
        if (
            len(chain) >= 5
            and chain[-1]['ts'] - chain[1]['ts'] >= 0.11
            and image_distance(chain[1], chain[-1]) > 60
            and image_distance(q, chain[-1]) > 125
            and len(chain) > len(best)
        ):
            best = chain
    return best


def follow(ball, chain, end):
    """Track past the launch using local velocity. Break at turns or long outages."""
    for r in ball.window(chain[-1]['ts'] + 0.001, end):
        p = chain[-1]
        dt = r['ts'] - p['ts']
        if dt > 0.28:
            break
        if dt <= 0 or r['conf'] < 0.16:
            continue
        q = next((x for x in reversed(chain[:-1]) if x['ts'] <= p['ts'] - 0.07), chain[-2])
        u, v = line(q, p, r['ts'] - q['ts'])
        if hypot(r['u'] - u, r['v'] - v) < 14 + dt * 240 and image_distance(p, r) < 2400 * dt + 8:
            chain.append(r)
    return chain


def landed(ball, q, start, end, meta, minimum, receiver=False):
    """Reacquire a moving ball with a sequence of mutually plausible floor points."""
    pts = [
        p
        for p in ball.window(start, end)
        if p['conf'] > 0.21
        and 0.1 < p['x_m'] < meta['length'] - 0.1
        and 0.3 < p['y_m'] < meta['width'] - 0.3
        and minimum < distance(q, p) < 26 * (p['ts'] - q['ts']) + 1
    ]
    for i, p in enumerate(pts):
        part = [p]
        for x in pts[i + 1 :]:
            dt = x['ts'] - part[-1]['ts']
            if dt > (0.55 if receiver else 0.28):
                break
            if dt > 0.28 and (x['track_id'] != part[-1]['track_id'] or distance(part[-1], x) > 2.5):
                continue
            if dt > 0 and distance(part[-1], x) < 24 * dt + 0.45 and image_distance(part[-1], x) < dt * 2100 + 5:
                part.append(x)
        if len(part) >= 4 and part[-1]['ts'] - p['ts'] >= 0.11 and distance(p, part[-1]) > 0.55:
            return part
    return []


def change(row, method, **fields):
    return dict(row, **fields, v9=method, edits=[*row['edits'], method])


def new_play(number, side, a, b, method):
    key = f'{number}-flight-{round(a * 1000)}'
    return dict(
        id=key,
        period=number,
        side=side,
        start=a,
        end=b,
        v9=method,
        edits=[method],
        contact_reason='',
        inferred=True,
        sources=[key],
        deflections=[],
        actions=[],
        boundary='gap',
    )


def return_pass(path, ball, cam, q, right, side, z, meta, stop):
    """The ball leaves the frame during a pan, then returns to the same taker."""
    if not right or side != right['side'] or right['contact_reason'] or right.get('v9'):
        return
    t, hi = q['ts'], right['start']
    if not 0.6 < hi - z[-1]['ts'] < 3 or len(z) < 6 or 120 < z[-1]['u'] < 1800:
        return
    views = cam.window(t, hi)
    if len(views) < 5:
        return
    pan = views[-1]['view_x'] - views[0]['view_x']
    if not isfinite(pan) or not 4 <= abs(pan) <= meta['length'] or (z[-1]['x_m'] - q['x_m']) * pan <= 0:
        return
    pts = path.window(hi, hi + 0.45)
    if sum(path.side(x) == side and x['track_id'] == q['track_id'] for x in pts) < 5:
        return
    if any(path.side(g[0]) != side and confirmed(g, meta['fps']) for g in stable_control(path.window(t + 0.25, hi))):
        return
    tail = landed(ball, q, z[-1]['ts'] + 0.01, hi, meta, 2)
    if len(tail) < 8 or hi - tail[-1]['ts'] > 0.25:
        return
    tail = [x for x in tail if distance(z[-1], x) < 6 or x['ts'] > hi - 0.5]
    if len(tail) < 8 or distance(tail[-1], pts[0]) > 2 or distance(q, tail[-1]) > distance(q, tail[0]) - 3:
        return
    # Only override the next inferred pause if the observed return pass
    # already covers its onset and continues to the same taker's reception.
    if stop < hi and tail[0]['ts'] > stop + 0.15:
        return
    if any(y['ts'] - x['ts'] > 0.28 or distance(x, y) > 18 * (y['ts'] - x['ts']) + 0.5 for x, y in zip(tail, tail[1:])):
        return
    return 'pan_receiver', hi, z + tail


def second_arc(ball, tail, meta, hi):
    """Look for a deflection rising up from the landing area near goal.

    Keep the missing part blank. Stop when the descending arc is visibly
    beyond the end line, before the rebound behind the goal.
    """
    p = tail[-1]
    if min(p['x_m'], meta['length'] - p['x_m']) > 6:
        return []
    for q in ball.window(p['ts'] + 0.01, min(hi, p['ts'] + 0.5)):
        if not (q['conf'] > 0.55 and image_distance(p, q) < 130 and distance(p, q) < 5):
            continue
        arc = initial(ball, q)
        if len(arc) < 8 or arc[1]['ts'] > q['ts'] + 0.1:
            continue
        arc = follow(ball, arc, min(hi, q['ts'] + 1.4))
        top = min(range(len(arc)), key=lambda i: arc[i]['v'])
        if q['v'] - arc[top]['v'] < 60 or arc[top]['y_m'] >= 0:
            continue
        for i, x in enumerate(arc[top:], top):
            if x['ts'] > hi:
                break
            if x['v'] - arc[top]['v'] > 25 and x['y_m'] >= 0 and min(x['x_m'], meta['length'] - x['x_m']) < -0.5:
                return arc[: i + 1]
    return []


def interception(ball, q, group):
    """Don't end a flying pass at the first approach to another player."""
    first = group[0]
    for x in group:
        if x['ts'] > first['ts'] + 0.28:
            break
        for p in ball.window(x['ts'] - 0.001, x['ts'] + 0.001):
            if p['team'] == x['team'] and p['dist'] < 0.6 and distance(p, x) < 0.5 and distance(q, p) > 2.7:
                return p['ts']
    return first['ts']


def proposal(ball, cam, q, right, side, hi, meta, path):
    t = q['ts']
    z = initial(ball, q)
    same = (
        right and right['side'] == side and not right['contact_reason'] and not right.get('v9') and right['start'] <= hi
    )
    if not z:
        if not same or hi - t > 3.5 or q['dist'] > 0.45:
            return
        # The camera or another player hid the kick. Require the nearby receiver
        # to be visible repeatedly before merging with an existing possession.
        tail = landed(ball, q, t + 0.2, hi, meta, 2, receiver=True)
        if not tail or tail[0]['ts'] > t + 0.85 or hi - tail[-1]['ts'] > 0.25:
            return
        if sum(x['team'] == q['team'] and x['dist'] < 0.5 for x in tail) < 4:
            return
        if any(x['team'] != q['team'] and x['dist'] is not None and x['dist'] < 0.5 for x in tail):
            return
        return 'hidden_receiver', hi, [q, *tail]
    z = follow(ball, z, min(t + 3.5, hi))
    z = [x for x in z if x['ts'] <= hi]
    if len(z) < 5:
        return
    last = z[-1]
    loop = return_pass(path, ball, cam, q, right, side, z, meta, hi)
    if loop:
        return loop
    if q['y_m'] < 1.5 and any(x['y_m'] < -5 for x in z):
        # A lofted pass cannot be mapped to the floor mid-flight.
        if len(z) < 8 or z[1]['ts'] - t > 0.22:
            return
        tail = landed(ball, q, max(last['ts'] + 0.01, t + 1.1), min(t + 3.6, hi + 0.3), meta, 10)
        if not tail or tail[0]['ts'] > hi:
            return
        views = cam.window(t, tail[-1]['ts'])
        if len(views) < 5:
            return
        dx = tail[0]['x_m'] - q['x_m']
        pan = views[-1]['view_x'] - views[0]['view_x']
        if not isfinite(pan) or not 3 <= abs(pan) <= meta['length'] or pan * dx <= 0 or (z[-1]['u'] - q['u']) * dx <= 0:
            return
        if same and hi - tail[-1]['ts'] <= 0.5:
            return 'pan_receiver', hi, z + tail
        tail += second_arc(ball, tail, meta, hi)
        return 'pan_flight', min(hi, tail[-1]['ts']), z + tail
    floor = [x for x in z if 0 < x['x_m'] < meta['length'] and 0.25 < x['y_m'] < meta['width'] - 0.25]
    if not any(x['ts'] - t < 0.65 for x in floor[1:]) or len(floor) < 3 or max(distance(x, q) for x in floor) < 3.5:
        return
    b = floor[-1]['ts']
    if b - t < 0.32:
        return
    if same:
        if hi - t > 3.6:
            return
        ext = landed(ball, q, b + 0.01, hi, meta, 2)
        if ext and ext[0]['ts'] - b < 0.5 and distance(floor[-1], ext[0]) < 4:
            z = [x for x in z if x['ts'] <= b] + ext
            b = ext[-1]['ts']
        if b < hi - 0.4:
            pts = path.window(b, hi)
            if (
                not pts
                or pts[0]['ts'] > b + 0.45
                or hi - pts[-1]['ts'] > 0.3
                or any(path.side(p) not in (side, None) for p in pts)
                or any(
                    y['ts'] - x['ts'] > 0.5 or distance(x, y) > 15 * (y['ts'] - x['ts']) + 0.7
                    for x, y in zip(pts, pts[1:])
                )
            ):
                return
        return 'hidden_receiver', hi, z
    # Reacquire a low pass after a short occlusion on the same line.
    if b - t < 0.6 and b == last['ts']:
        ext = landed(ball, q, b + 0.01, min(hi, t + 2.5), meta, 3)
        if (
            ext
            and ext[0]['ts'] - b < 0.35
            and distance(last, ext[0]) < 25 * (ext[0]['ts'] - b)
            and distance(q, ext[-1]) > 0.94 * (distance(q, last) + distance(last, ext[-1]))
            and distance(q, ext[-1]) > distance(q, last) + 4
        ):
            z += ext
            b = ext[-1]['ts']
    # Prefer the start of measured opponent control to a moving ball after contact.
    intercepted = False
    pts = path.window(t + 0.22, min(hi + 0.25, b + 0.55))
    for group in stable_control(pts):
        if path.side(group[0]) != side and len(group) >= 3 and distance(q, group[0]) >= 2.7:
            first = group[0]
            if first['ts'] <= b + 0.25 and (first['ts'] <= b or distance(first, floor[-1]) < 3):
                b = min(hi, interception(ball, q, group))
                intercepted = True
                for p in group:
                    if z[-1]['ts'] < p['ts'] <= b:
                        candidates = [
                            x
                            for x in ball.window(p['ts'] - 0.001, p['ts'] + 0.001)
                            if distance(p, x) < 0.4 and image_distance(z[-1], x) < 2200 * (p['ts'] - z[-1]['ts'])
                        ]
                        if candidates:
                            z.append(max(candidates, key=lambda x: x['conf']))
            break
    if not intercepted and right and right['side'] != side and right['start'] <= hi and right['start'] < b + 0.35:
        b = right['start']
    if b - t < 0.30:
        return
    return 'image_pass', b, z


def refine_camera(rows, samples, meta, number, period, side_map, actions, raw, camera, flights, hints):
    path = BallPath(samples, meta, side_map)
    ball = Stream(raw, period['span'])
    cam = Stream(camera, period['span'])
    result = list(rows)
    stops = period['stops'] + [(r['start'], r['end']) for r in rows if r['contact_reason'] == 'restart_setup']
    for q in setups(ball, meta, stops):
        t = q['ts']
        nominal = side_map.get(q['team'])
        side = hints.get((q['frame_id'], q['track_id']), nominal)
        i = next((i for i, r in enumerate(result) if r['end'] > t), len(result))
        right = result[i] if i < len(result) else None
        hi = right['start'] if right else period['span'][1]
        if side != nominal and (not right or right['side'] != side):
            continue
        for start, _ in period['stops']:
            if start > t:
                hi = min(hi, start)
        if not side or hi - t < 0.4:
            continue
        proposed = proposal(ball, cam, q, right, side, hi, meta, path)
        if not proposed:
            continue
        if side != nominal and not proposed[0].endswith('receiver'):
            continue
        method, b, z = proposed
        for event in actions:
            when = event['start_ms'] / 1000
            if t <= when < b and (event['side'] != side or event['kind'] == 'turnover'):
                # A recovery predicted during camera motion can point at a
                # different ball. Require an impossible jump and no sustained touch.
                xy = event.get('start_xy')
                if (
                    method == 'pan_flight'
                    and event['kind'] == 'recovery'
                    and xy
                    and any(
                        0 < p['ts'] - when < 0.35
                        and hypot(p['x_m'] - xy[0], p['y_m'] - xy[1]) > 35 * (p['ts'] - when) + 2
                        for p in z
                        if 0 < p['y_m'] < meta['width']
                    )
                    and not any(
                        len(g) >= 3 and path.side(g[0]) != side
                        for g in stable_control(path.window(when - 0.2, when + 0.3))
                    )
                ):
                    continue
                b = when
        if b - t < 0.30 or (method.endswith('receiver') and b < proposed[1]):
            continue
        if any(path.side(g[0]) != side and confirmed(g, meta['fps']) for g in stable_control(path.window(t + 0.22, b))):
            continue
        if not any(t < x['ts'] <= b for x in z):
            continue
        if overlaps(t - 0.65, max(b, z[-1]['ts']), meta['replays']):
            continue
        if method.endswith('receiver'):
            end = right['end']
            if method == 'pan_receiver':
                for p in path.window(right['start'] + 0.25, end):
                    if path.edge(p) < -0.1 and not any(p['ts'] <= a['start_ms'] / 1000 < end for a in actions):
                        end = p['ts']
                        break
            row = change(right, method, start=t, end=end)
            result[i] = row
        else:
            if right and right['side'] == side and b >= right['start'] - 0.5:
                continue
            row = new_play(number, side, t, b, method)
            result.insert(i, row)
        flights.append((row.copy(), [x for x in z if x['ts'] <= b]))
    return result
