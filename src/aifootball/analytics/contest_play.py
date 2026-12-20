"""Resolve the end of a contest from measured motion and player tracks.

Only correct episode intervals. Do not edit the action ledger, the track registry
or the frame owners. The optional evidence stream holds original detections.
"""

from collections import Counter
from itertools import combinations

import polars as pl

from aifootball.analytics.camera_play import Stream, follow, initial
from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.possession import BallPath


def edit(row, method, **fields):
    edits = fields.pop('edits', row['edits'])
    return dict(row, **fields, v10=method, edits=[*edits, method])


def straight(points):
    length = sum(distance(p, q) for p, q in zip(points, points[1:]))
    return distance(points[0], points[-1]) / length if length else 0


def events(actions, a, b):
    return [e for e in actions if a <= e['start_ms'] / 1000 < b]


def control(path, a, b, side):
    return any(path.side(g[0]) == side and confirmed(g, path.meta['fps']) for g in stable_control(path.window(a, b)))


def pass_through(path, right, actions):
    """A brief approach to a pass in flight followed by a different receiver."""
    a = right['start']
    early = events(actions, a - 0.04, min(right['end'], a + 1.15))
    if not early:
        return
    first = min(early, key=lambda e: e['start_ms'])
    t = first['start_ms'] / 1000
    if (
        first['kind'] not in ('recovery', 'interception')
        or first['side'] != right['side']
        or first.get('track_id') is None
        or not a + 0.32 < t < right['end'] - 0.4
    ):
        return
    points = path.window(a - 0.16, t)
    if len(points) < 7 or points[0]['ts'] > a or points[-1]['ts'] < t - 0.16 or straight(points) < 0.965:
        return
    if distance(points[0], points[-1]) < 4 or any(path.edge(x) < 0 for x in points):
        return
    if any(
        y['ts'] - x['ts'] > 0.2 or distance(x, y) > 28 * (y['ts'] - x['ts']) + 0.35 for x, y in zip(points, points[1:])
    ):
        return
    passed = [x for x in points if path.side(x) == right['side'] and x['ts'] < t - 0.14]
    if (
        not passed
        or any(x['track_id'] == first['track_id'] for x in passed)
        or passed[-1]['ts'] - passed[0]['ts'] > 0.26
    ):
        return
    if not any(
        x['track_id'] == first['track_id'] and path.side(x) == right['side'] and x['ts'] < right['end']
        for x in path.window(t - 0.15, t + 1.1)
    ):
        return
    if any(x['kind'] in ('save', 'shot_block', 'turnover', 'pickup') for x in events(actions, a - 0.25, t)):
        return
    return t


def keeper_hold(path, right, ball, players, actions):
    """After a rebound, wait for the keeper to secure the ball near goal."""
    a = right['start']
    if events(actions, a - 0.05, a + 0.91) or right['end'] < a + 1:
        return
    pts = path.window(a - 0.32, a + 1.2)
    if len(pts) < 12 or pts[0]['ts'] > a - 0.16:
        return
    keepers = {
        x['track_id']
        for x in players.window(a - 0.04, a + 1.2)
        if x['role'] == 'goalkeeper' and path.side(x) == right['side']
    }
    touches = [
        p
        for p in ball.window(a - 0.04, min(right['end'], a + 1.2))
        if p['track_id'] in keepers
        and path.side(p) == right['side']
        and p['dist'] < 0.55
        and 0 < min(p['x_m'], path.meta['length'] - p['x_m']) < 4
        and abs(p['y_m'] - path.meta['width'] / 2) < 3.5
    ]
    if not touches or touches[0]['ts'] > a + 0.2 or distance(pts[0], touches[0]) < 1.5:
        return
    for p in touches:
        t = p['ts']
        if t > a + 0.9:
            break
        stable = [x for x in touches if t <= x['ts'] <= t + 0.321 and x['track_id'] == p['track_id']]
        if (
            len({x['ts'] for x in stable}) < 5
            or stable[-1]['ts'] - t < 0.26
            or any(distance(x, y) > 0.25 for x, y in combinations(stable, 2))
        ):
            continue
        to_goal = 1 if touches[0]['x_m'] > path.meta['length'] / 2 else -1
        peak = max((x for x in touches if x['ts'] <= t), key=lambda x: x['x_m'] * to_goal)
        if t - a < 0.26 or distance(peak, p) < 0.85 or peak['ts'] >= t - 0.15:
            return
        # The ball has travelled back towards the shooter after first contact.
        if (p['x_m'] - peak['x_m']) * to_goal > -0.45 or (peak['x_m'] - pts[0]['x_m']) * to_goal < 0.7:
            return
        if not control(path, a, t + 0.25, right['side']):
            return
        return t


def shielded(path, ball, players, row, limit, actions):
    """Retained by the same runner before and after a gap under close pressure."""
    b, side = row['end'], row['side']
    if limit - b < 1.3 or row['boundary'] not in ('gap', 'stop'):
        return
    nearby = path.window(b - 0.33, b + 0.06)
    if not nearby:
        return
    p = nearby[-1]
    k = p['track_id']
    if not k or abs(p['ts'] - b) > 0.12 or path.side(p) != side or sum(x['track_id'] == k for x in nearby) < 2:
        return
    end = min(b + 3.1, limit - 0.05)
    later = path.window(b + 0.06, end)
    own = [x for x in later if x['track_id'] == k and path.side(x) == side]
    if len(own) < 2 or own[-1]['ts'] - b < 1.3 or any(path.edge(x) < 0 for x in own):
        return
    t = own[-1]['ts']
    if len([x for x in own if t - x['ts'] < 0.28]) < 2:
        return
    if any(x['team'] and x['team'] != p['team'] and x['ts'] < t for x in later):
        return
    if any(
        e['side'] != side or e['kind'] not in ('recovery', 'shot', 'carry') or e.get('track_id') != k
        for e in events(actions, b - 0.06, t)
    ):
        return
    track = [x for x in players.window(b - 0.04, t + 0.04) if x['track_id'] == k and x['team'] == p['team']]
    if (
        not track
        or len(track) < 0.8 * (t - b) * path.meta['fps']
        or any(
            y['ts'] - x['ts'] > 0.16 or distance(x, y) > 10 * (y['ts'] - x['ts']) + 0.35
            for x, y in zip(track, track[1:])
        )
    ):
        return
    if distance(track[0], p) > 1.65 or distance(track[-1], own[-1]) > 1.65:
        return
    dual = Counter()
    for x in track:
        for y in players.window(x['ts'], x['ts']):
            if y['team'] in path.side_map and y['team'] != p['team'] and distance(x, y) < 2:
                dual[y['track_id']] += 1
    if not dual or max(dual.values()) < 0.2 * path.meta['fps']:
        return
    # A distant out-of-court detection can be equipment by the boards.
    # A line crossing next to the runner always vetoes continuation.
    for x in later:
        if x['ts'] >= t:
            break
        d = min(distance(x, y) for y in track)
        if (path.edge(x) > 0 and d > 3) or (path.edge(x) <= 0 and d < 3):
            return
    if t - b > 1.65 and not any(b + 0.5 < x['ts'] < t - 0.4 for x in own):
        rival = dual.most_common(1)[0][0]
        if dual[rival] < 0.6 * path.meta['fps']:
            return
        inside = [
            x
            for x in ball.window(b + 0.2, t - 0.2)
            if x['track_id'] == rival
            and x['dist'] < 0.4
            and x['rival'] is not None
            and x['rival'] < 0.55
            and distance(p, x) < 3
        ]
        if len({x['ts'] for x in inside}) < 2:
            return
        # A clearance from the challenge confirms the end independently
        # of detections on shoes in the middle of the duel.
        for x in ball.window(t + 0.02, min(t + 0.35, limit - 0.01)):
            if not (x['conf'] > 0.2 and distance(x, own[-1]) < 4.5):
                continue
            flight = initial(ball, x)
            if flight and flight[-1]['ts'] < limit and distance(x, flight[-1]) > 5 and straight(flight) > 0.92:
                return x['ts']
        return
    return t


def second_shot(path, ball, row, limit, actions, goal):
    """Require a measured reception in traffic and a separate fast shot crossing the line."""
    b = row['end']
    if row['boundary'] != 'gap' or limit - b < 1 or goal is None:
        return
    start = path.window(b - 0.3, b)
    if len(start) < 4 or abs(start[-1]['ts'] - b) > 0.1 or abs(goal - start[-1]['x_m']) > 12:
        return
    if distance(start[0], start[-1]) < 2 or abs(start[0]['x_m'] - goal) < abs(start[-1]['x_m'] - goal):
        return
    close = [
        p
        for p in ball.window(b + 0.05, b + 1.1)
        if path.side(p) == row['side']
        and p['dist'] < 0.25
        and p['rival'] is not None
        and p['dist'] + 0.18 < p['rival'] < 1
        and distance(start[-1], p) < 2.5
    ]
    for p, q in zip(close, close[1:]):
        if p['track_id'] is None or q['track_id'] != p['track_id'] or not 0 < q['ts'] - p['ts'] < 0.16:
            continue
        for x in ball.window(q['ts'] + 0.1, min(q['ts'] + 0.8, limit)):
            if not (x['conf'] > 0.3 and distance(q, x) < 3.5 and 2 < abs(goal - x['x_m']) < 10):
                continue
            f = initial(ball, x)
            if not f or f[1]['ts'] - x['ts'] > 0.14:
                continue
            f = follow(ball, f, min(limit, x['ts'] + 1.2))
            for i, y in enumerate(f[1:], 1):
                if not 0 < y['y_m'] < path.meta['width'] or y['ts'] >= limit:
                    break
                if 0 <= y['x_m'] <= path.meta['length']:
                    continue
                if i < 6 or abs(y['x_m'] - goal) > 1.5 or distance(x, y) < 5 or abs(f[i - 1]['x_m'] - goal) > 0.65:
                    break
                if events(actions, b, y['ts']) or any(
                    confirmed(g, path.meta['fps']) for g in stable_control(path.window(b, y['ts']))
                ):
                    break
                return f[i - 1]['ts']
            break


def close_to(row, k, side, path, threshold, margin):
    return (
        row['track_id'] == k
        and path.side(row) == side
        and row['dist'] is not None
        and row['dist'] < threshold
        and (row['rival'] is None or row['dist'] + margin < row['rival'])
        and path.edge(row) > 0
    )


def early_tackle(path, ball, players, left, right, actions):
    """Follow a moving tackler when simultaneous distant candidates corrupt a pass."""
    a, side = right['start'], right['side']
    after = events(actions, a - 0.01, min(a + 1.1, right['end']))
    claims = [e for e in after if e['side'] == side and e['kind'] in ('recovery', 'interception')]
    if len(claims) != 1 or not claims[0].get('track_id'):
        return
    k = claims[0]['track_id']
    start = max(a - 1.6, left['start'] + 0.55)
    raw = ball.window(start, min(a + 0.35, right['end']))
    near = [r for r in raw if close_to(r, k, side, path, 0.3, 0.24)]
    current = [r for r in near if r['ts'] >= a - 0.04]
    before = [r for r in near if r['ts'] < a - 0.28]
    if len({r['ts'] for r in current}) < 4 or len({r['ts'] for r in before}) < 3:
        return
    t = before[0]['ts']
    if (
        current[0]['ts'] > a + 0.1
        or before[-1]['ts'] - t < 0.14
        or any(q['ts'] - p['ts'] > 1 or distance(p, q) > 9 * (q['ts'] - p['ts']) + 0.45 for p, q in zip(near, near[1:]))
    ):
        return
    # The competing object must be visible simultaneously with the tackler's ball.
    if not any(
        x['ts'] == y['ts'] and distance(x, y) > 3 and path.side(y) == left['side'] and y['dist'] < 0.5
        for x in before
        for y in raw
    ):
        return
    track = [x for x in players.window(t - 0.04, a + 0.04) if x['track_id'] == k and path.side(x) == side]
    if len(track) < 0.75 * (a - t) * path.meta['fps'] or not track or distance(track[0], track[-1]) < 1.6:
        return
    if any(
        y['ts'] - x['ts'] > 0.2 or distance(x, y) > 10 * (y['ts'] - x['ts']) + 0.35 for x, y in zip(track, track[1:])
    ):
        return
    if any(
        not any(abs(p['ts'] - x['ts']) < 0.08 and distance(p, x) < 1.45 for x in track) for p in before + [current[0]]
    ):
        return
    if any(e['kind'] not in ('pass', 'carry') for e in events(actions, t, a - 0.01)):
        return
    return t


def ghost_touch(path, ball, mid, receiver):
    """Require a second moving ball aligned with the passer and the eventual receiver."""
    a, b = mid['start'], mid['end']
    side = receiver['side']
    points = path.window(a, b)
    anchor = [p for p in points if path.side(p) == mid['side']]
    if len(anchor) < 3 or any(distance(anchor[0], x) > 0.55 for x in anchor):
        return False
    raw = ball.window(a - 0.6, a + 0.75)
    stationary = [p for p in raw if distance(p, anchor[0]) < 0.45]
    if not stationary or stationary[-1]['ts'] - stationary[0]['ts'] < 0.5:
        return False
    flight = [p for p in points if p['ts'] > anchor[-1]['ts'] and distance(p, anchor[0]) > 1.5]
    if len(flight) < 6 or flight[-1]['ts'] < b - 0.15 or distance(flight[0], flight[-1]) < 4 or straight(flight) < 0.93:
        return False
    if not any(
        close_to(x, receiver['track_id'], side, path, 0.45, 0.25) and distance(x, flight[-1]) < 2
        for x in ball.window(b - 0.1, b + 0.3)
    ):
        return False
    for p in raw:
        k = p['track_id']
        if not (
            a + 0.1 < p['ts'] <= min(a + 0.55, flight[0]['ts'])
            and k
            and close_to(p, k, side, path, 0.45, 0.4)
            and distance(p, anchor[0]) > 2
        ):
            continue
        if not any(x['ts'] == p['ts'] for x in stationary):
            continue
        before = [
            x for x in raw if x['ts'] < a - 0.1 and close_to(x, k, side, path, 0.45, 0.4) and distance(x, p) < 1.6
        ]
        if (
            len({x['ts'] for x in before}) >= 2
            and straight([p, *flight]) > 0.93
            and distance(p, flight[0]) < 22 * (flight[0]['ts'] - p['ts']) + 0.4
        ):
            return True
    return False


def disputed(path, ball, actions, stops, left, mid, right):
    if (
        any(x['contact_reason'] for x in (left, mid, right))
        or left['side'] != right['side']
        or mid['side'] == left['side']
    ):
        return
    a, b = mid['start'], mid['end']
    if (
        b - a > 2.2
        or a - left['end'] > 0.65
        or right['start'] - b > 0.12
        or left['boundary'] != 'opponent'
        or mid['boundary'] != 'opponent'
    ):
        return
    if any(
        e['kind'] not in ('pass', 'carry', 'recovery')
        for e in events(actions, left['end'] - 0.001, right['start'] + 0.001)
    ):
        return
    if overlaps(left['end'], right['start'], stops) or not path.live(left['end'], right['start']):
        return
    own = sorted(events(actions, a - 0.001, b - 0.001), key=lambda e: e['start_ms'])
    if [e['kind'] for e in own] != ['recovery', 'pass'] or own[1]['success'] is not False:
        return
    if own[0].get('track_id') is None or any(
        e['side'] != mid['side'] or e.get('track_id') != own[0]['track_id'] for e in own
    ):
        return
    receivers = [
        e for e in events(actions, b - 0.001, b + 0.25) if e['side'] == right['side'] and e['kind'] == 'recovery'
    ]
    if len(receivers) != 1 or not receivers[0].get('track_id'):
        return
    receiver = receivers[0]
    if ghost_touch(path, ball, mid, receiver):
        return 'ghost_touch'
    if control(path, a, b, mid['side']) or a - left['end'] > 0.1:
        return
    k = receiver['track_id']
    early = [
        x
        for x in ball.window(a, min(a + 0.55, own[1]['start_ms'] / 1000))
        if close_to(x, k, left['side'], path, 0.35, 0.15)
    ]
    later = [x for x in ball.window(b, b + 0.45) if close_to(x, k, left['side'], path, 0.3, 0.1)]
    if len({x['ts'] for x in early}) < 3 or len({x['ts'] for x in later}) < 2 or early[0]['ts'] > a + 0.35:
        return
    flight = path.window(own[1]['start_ms'] / 1000, b)
    if len(flight) < 5 or straight(flight) < 0.78 or distance(flight[-1], later[0]) > 2.5:
        return
    if any(path.side(x) == mid['side'] for x in flight):
        return
    return 'contested_return'


def combine(rows, path, ball, actions, stops):
    result = []
    for row in rows:
        if len(result) >= 2:
            left, mid = result[-2:]
            method = disputed(path, ball, actions, stops, left, mid, row)
            if method:
                result.pop()
                result[-1] = edit(
                    left,
                    method,
                    end=row['end'],
                    boundary=row['boundary'],
                    sources=left['sources'] + row['sources'],
                    deflections=left['deflections'] + mid['sources'] + mid['deflections'] + row['deflections'],
                    actions=left['actions'] + row['actions'],
                    edits=[*left['edits'], *row['edits']],
                )
                continue
        result.append(row)
    return result


def refine_contests(rows, samples, meta, number, period, side_map, actions, state, raw):
    if any(r['period'] != number for r in rows):
        raise ValueError('Contest crosses a period boundary')
    path = BallPath(samples, meta, side_map)
    # Close-up cuts and failed camera registration can leave image points
    # without floor coordinates. They cannot establish control or a line crossing.
    ball = Stream(raw.filter(pl.col('x_m').is_finite() & pl.col('y_m').is_finite()), period['span'])
    players = Stream(
        state.filter(~pl.col('interpolated')).select('ts', 'team', 'track_id', 'x_m', 'y_m', 'role'), period['span']
    )
    goals = {e['side']: meta['length'] if e['direction'] == 'right' else 0 for e in actions if e.get('direction')}
    result = list(rows)
    for i, r in enumerate(result):
        if r['contact_reason']:
            continue
        side, b = r['side'], r['end']
        right = result[i + 1] if i + 1 < len(result) else None
        limit = right['start'] if right else period['span'][1]
        if (
            right
            and right['side'] != side
            and not right['contact_reason']
            and abs(b - limit) < 0.12
            and not r.get('v10')
        ):
            t = pass_through(path, right, actions)
            method = 'pass_through'
            if t is None:
                t = keeper_hold(path, right, ball, players, actions)
                method = 'keeper_hold'
            if t is None and r['boundary'] == 'opponent':
                t = early_tackle(path, ball, players, r, right, actions)
                method = 'early_tackle'
            if t is None:
                continue
            # A detected release may still be inside a coarse stoppage. Never
            # cross the start of another pause to reassign a shared boundary.
            stops = period['stops']
            if method == 'keeper_hold' and r.get('v9') == 'image_pass':
                stops = [(x, y) for x, y in stops if x > r['start']]
            if (
                r['start'] + 0.3 < t < right['end'] - 0.3
                and not overlaps(min(t, b) - 0.2, max(limit, t), meta['replays'])
                and not overlaps(min(b, t), max(limit, t), stops)
            ):
                result[i] = edit(r, method, end=t)
                result[i + 1] = edit(right, method, start=t)
        if limit - b < 1 or r.get('v10'):
            continue
        t = shielded(path, ball, players, r, limit, actions)
        method = 'protected_ball'
        if t is None:
            t = second_shot(path, ball, r, limit, actions, goals.get(side))
            method = 'second_shot'
        # Auto stops are second-resolution. Allow only marginal overlap at
        # the end, or an ongoing challenge inside one coarse stop window.
        if t and any(b < x < t - 0.75 or b <= x < y < t for x, y in period['stops']):
            continue
        if t and t <= limit and not overlaps(b - 0.35, t + 0.25, meta['replays']):
            result[i] = edit(r, method, end=t)
    return combine(result, path, ball, actions, period['stops'])
