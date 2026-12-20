"""Locate the end of a shot in the original frames, without editing the action ledger."""

from math import hypot, isfinite

from aifootball.analytics.camera_play import image_distance
from aifootball.analytics.contest_play import events, straight
from aifootball.analytics.continuity import distance, overlaps


def edit(row, method, **changes):
    return dict(row, **changes, v11=method, edits=[*row['edits'], method])


def repeated(shot, row, ball, shots):
    """Catch missing replay flags by matching moving image points throughout a short sequence."""
    t = shot['start_ms'] / 1000
    if row['end'] - row['start'] > 7:
        return False
    for earlier in shots:
        delta = t - earlier['start_ms'] / 1000
        if not (5 < delta < 55 and earlier['side'] == row['side'] and earlier.get('start_xy')):
            continue
        if hypot(*(a - b for a, b in zip(earlier['start_xy'], shot['start_xy']))) > 0.25:
            continue
        points = [x for x in ball.window(row['start'], t + 0.26) if x['conf'] > 0.4]
        same = [
            x
            for x in points
            if any(image_distance(x, y) < 8 for y in ball.window(x['ts'] - delta - 0.09, x['ts'] - delta + 0.09))
        ]
        if (
            len({x['ts'] for x in same}) >= 12
            and len(same) >= 0.62 * len(points)
            and same[0]['ts'] < row['start'] + 0.45
            and same[-1]['ts'] > t + 0.1
            and image_distance(same[0], same[-1]) > 145
        ):
            return True
    return False


def depth(point, goal):
    return goal - point['x_m'] if goal else point['x_m']


def crossing(raw, goal, origin, after, width):
    """Require measured progress towards the same end line, with a second point beyond it."""
    for q in raw:
        if not (after + 0.08 < q['ts'] and -1.6 < depth(q, goal) < 0 and 1 < q['y_m'] < width - 1):
            continue
        if not any(
            0.015 < z['ts'] - q['ts'] <= 0.16 and -2.5 < depth(z, goal) < 0 and distance(q, z) < 1.9 for z in raw
        ):
            continue
        dt = q['ts'] - origin['ts']
        if dt < 0.16 or not 5 < distance(origin, q) / dt < 32:
            continue
        chain = []
        for x in raw:
            if x['ts'] >= q['ts']:
                break
            if x['ts'] < origin['ts'] - 0.16 or not 0 <= depth(x, goal) <= depth(origin, goal) + 1.5:
                continue
            f = (x['ts'] - origin['ts']) / dt
            miss = hypot(*(x[k] - origin[k] - f * (q[k] - origin[k]) for k in ('x_m', 'y_m')))
            if miss > 3.1:
                continue
            if chain:
                last = chain[-1]
                gap = x['ts'] - last['ts']
                if gap <= 0 or depth(x, goal) > depth(last, goal) + 0.2 or distance(last, x) > 33 * gap + 0.45:
                    continue
            chain.append(x)
        if len(chain) < 4 or distance(chain[0], chain[-1]) < 2.8 or straight([*chain, q]) < 0.9:
            continue
        if chain[0]['ts'] > origin['ts'] + 0.28 or depth(chain[-1], goal) > 2.5:
            continue
        if any(
            y['ts'] - x['ts'] > 0.32 or distance(x, y) > 32 * (y['ts'] - x['ts']) + 0.45
            for x, y in zip(chain, chain[1:] + [q])
        ):
            continue
        return q['ts']


def saved(raw, goal, origin, after, path, players):
    """Accept an on-target flight ending by a measured keeper, even with a sparse middle section."""
    start = origin['ts']
    if depth(origin, goal) < 6:
        return
    for q in raw:
        dt = q['ts'] - start
        if not (
            0.3 < dt < 1.3
            and q['ts'] > after + 0.14
            and 0 < depth(q, goal) < 3.5
            and abs(q['y_m'] - path.meta['width'] / 2) < 2.2
        ):
            continue
        if not 6 < distance(origin, q) / dt < 26:
            continue
        if not any(
            x['role'] == 'goalkeeper' and distance(q, x) < 1.2 for x in players.window(q['ts'] - 0.045, q['ts'] + 0.045)
        ):
            continue
        if not any(0 < x['ts'] - q['ts'] < 0.1 and distance(x, q) < 0.9 for x in raw):
            continue
        mid = [
            x
            for x in raw
            if start + 0.15 < x['ts'] < q['ts'] - 0.12
            and 2 < distance(q, x) < 0.8 * distance(origin, q)
            and straight([origin, x, q]) > 0.97
            and 4 < distance(x, q) / (q['ts'] - x['ts']) < 26
        ]
        if len({x['ts'] for x in mid}) < 2:
            continue
        if not any(abs(x['ts'] - start) < 0.16 and distance(origin, x) < 2.2 for x in raw):
            continue
        if any(depth(x, goal) < 0 and distance(x, q) < 4 for x in raw if start < x['ts'] < q['ts'] + 0.15):
            continue
        return q['ts']


def redirect(raw, goal, contact, after, width):
    """A brief nominal block followed by a near-post redirection with no settled possession."""
    near = [
        q
        for q in raw
        if after <= q['ts'] <= contact['end'] and 2 < depth(q, goal) < 6 and abs(q['y_m'] - width / 2) < 1.4
    ]
    for q in raw:
        if not (
            contact['end'] < q['ts'] <= contact['end'] + 0.36
            and -0.5 < depth(q, goal) < 0
            and abs(q['y_m'] - width / 2) < 1.6
        ):
            continue
        if not any(
            0.02 < x['ts'] - q['ts'] < 0.12 and depth(x, goal) < depth(q, goal) - 0.3 and distance(q, x) < 1.6
            for x in raw
        ):
            continue
        chain = [x for x in near if 0.1 < q['ts'] - x['ts'] < 0.55 and 6 < distance(x, q) / (q['ts'] - x['ts']) < 24]
        if (
            len(chain) >= 4
            and chain[-1]['ts'] - chain[0]['ts'] > 0.15
            and depth(chain[0], goal) - depth(chain[-1], goal) > 1.3
            and straight([*chain[-3:], q]) > 0.94
            and chain[-1]['ts'] >= contact['end'] - 0.08
        ):
            return q['ts']


def rebound(raw, goal, origin, width):
    """Stop at a wide shot hitting the boards even if the ball rolls back in."""
    t = origin['ts']
    for p in raw:
        if not (
            t + 0.12 < p['ts'] < t + 0.9 and -1 < depth(p, goal) < 0 and 2.5 < abs(p['y_m'] - width / 2) < width / 2 - 1
        ):
            continue
        incoming = [
            x
            for x in raw
            if t - 0.1 < x['ts'] < p['ts'] and x['conf'] > 0.4 and depth(x, goal) > 0 and distance(x, p) < 6
        ]
        if len(incoming) < 3 or depth(incoming[-1], goal) > 1.3 or straight([origin, *incoming, p]) < 0.95:
            continue
        beyond = [
            x
            for x in raw
            if p['ts'] < x['ts'] < p['ts'] + 0.38
            and x['conf'] > 0.4
            and -3 < depth(x, goal) < -1
            and distance(x, p) < 3
        ]
        if len({x['ts'] for x in beyond}) < 4 or beyond[-1]['ts'] - beyond[0]['ts'] < 0.15:
            continue
        peak = min(beyond, key=lambda x: depth(x, goal))
        if not depth(peak, goal) < depth(beyond[-1], goal) - 0.4:
            continue
        if any(
            peak['ts'] + 0.12 < x['ts'] < peak['ts'] + 0.6
            and 0 < depth(x, goal) < 2
            and abs(x['y_m'] - peak['y_m']) < 1.5
            for x in raw
        ):
            return p['ts']


def adjust_shots(rows, path, ball, players, actions, period):
    shots = [e for e in actions if e['kind'] == 'shot' and e.get('start_xy')]
    result = []
    i = 0
    while i < len(rows):
        r = rows[i]
        i += 1
        result.append(r)
        if r['contact_reason']:
            continue
        end = r['end']
        attempts = [
            e
            for e in shots
            if e['side'] == r['side'] and e['id'] in r['actions'] and end - 0.5 <= e['start_ms'] / 1000 <= end + 0.001
        ]
        if not attempts:
            out = rolling_exit(r, ball, path, actions)
            if out:
                result[-1] = edit(r, 'shot_exit', end=out, boundary='stop')
                continue
            # A projected crossing alone may be an airborne shot. Require
            # travel beyond the line and reversal before cutting a live spell.
            for e in shots:
                t = e['start_ms'] / 1000
                if e['id'] not in r['actions'] or e.get('on_target') is not False or t > end - 1:
                    continue
                if overlaps(t - 0.15, end, path.meta['replays']) or events(actions, t + 0.001, t + 1.25):
                    continue
                goal = path.meta['length'] if e['direction'] == 'right' else 0
                origin = dict(ts=t, x_m=e['start_xy'][0], y_m=e['start_xy'][1])
                finish = rebound(ball.window(t - 0.1, min(end, t + 1.5)), goal, origin, path.meta['width'])
                if finish and finish > r['start']:
                    result[-1] = edit(r, 'shot_exit', end=finish, boundary='stop')
                    break
            continue
        shot = max(attempts, key=lambda x: x['start_ms'])
        if repeated(shot, r, ball, shots):
            result[-1] = edit(r, 'shot_replay', contact_reason='shot_replay')
            continue
        t = shot['start_ms'] / 1000
        goal = path.meta['length'] if shot['direction'] == 'right' else 0
        width = path.meta['width']
        origin = dict(ts=t, x_m=shot['start_xy'][0], y_m=shot['start_xy'][1])
        if path.edge(origin) < 0:
            continue
        limit = period['span'][1]
        following = rows[i] if i < len(rows) else None
        contact = (
            following
            and following['contact_reason'] == 'short_contact'
            and following['side'] != r['side']
            and abs(following['start'] - end) < 0.05
            and following['end'] - end < 0.45
        )
        if contact:
            if i + 1 < len(rows):
                limit = rows[i + 1]['start']
        elif following:
            limit = following['start']
        limit = min(t + 1.35, limit)
        if limit - end < 0.12:
            continue
        raw = [
            q for q in ball.window(t - 0.16, limit) if q['conf'] >= 0.095 and isfinite(q['x_m']) and isfinite(q['y_m'])
        ]
        extra = events(actions, t + 0.001, limit)
        if contact:
            if len(extra) != 1 or extra[0]['kind'] != 'shot_block' or abs(extra[0]['start_ms'] / 1000 - end) > 0.05:
                continue
            finish = redirect(raw, goal, following, end, width)
            method = 'shot_block'
        else:
            finish = across_goal(raw, goal, origin, width) or crossing(raw, goal, origin, end, width)
            # A high ball projects behind the line before it reaches the
            # keeper. A linked catch takes precedence over that projection.
            method = 'shot_flight'
            if (
                following
                and following['side'] != r['side']
                and not following['contact_reason']
                and following['start'] <= limit
            ):
                catches = [
                    x
                    for x in actions
                    if x['kind'] == 'save'
                    and x.get('shot_id') == shot['id']
                    and x['side'] == following['side']
                    and abs(x['start_ms'] / 1000 - following['start']) < 0.02
                    and (
                        (finish and x.get('evidence') == 'held' and 0 <= following['start'] - finish < 0.4)
                        or (
                            x.get('start_xy')
                            and x.get('track_id') is not None
                            and hypot(x['start_xy'][0] - goal, x['start_xy'][1] - width / 2) < 2.5
                            and len(
                                {
                                    p['ts']
                                    for p in raw
                                    if p['track_id'] == x['track_id']
                                    and p['dist'] is not None
                                    and p['dist'] < 0.65
                                    and abs(p['ts'] - following['start']) < 0.25
                                    and abs(p['x_m'] - goal) < 4
                                }
                            )
                            >= 3
                        )
                    )
                ]
                if catches:
                    finish = following['start']
                    method = 'shot_save'
            if not finish and shot.get('on_target'):
                finish = saved(raw, goal, origin, end, path, players)
                method = 'shot_save'
        if not finish or finish - end < 0.15 or overlaps(t - 0.18, finish, path.meta['replays']):
            continue
        if any(x <= t - 0.5 and t <= y or t < x < finish - 0.35 for x, y in period['stops']):
            continue
        if any(x['kind'] != 'shot_block' and x['start_ms'] / 1000 < finish - 0.0005 for x in extra):
            continue
        if contact:
            i += 1
            result[-1] = edit(
                r,
                method,
                end=finish,
                boundary='stop',
                deflections=[*r['deflections'], *following['sources'], *following['deflections']],
            )
        else:
            result[-1] = edit(r, method, end=finish, boundary=r['boundary'] if method == 'shot_flight' else 'opponent')
    return result


def across_goal(raw, goal, origin, width):
    """Distinguish a pass across the goalmouth from the first projected goal-line crossing."""
    if depth(origin, goal) > 5 or min(origin['y_m'], width - origin['y_m']) > 5:
        return

    def remaining(q):
        return q['y_m'] if origin['y_m'] > width / 2 else width - q['y_m']

    chain = []
    for q in raw:
        if not (
            origin['ts'] + 0.35 < q['ts']
            and 0 < depth(q, goal) < 6
            and -1 < remaining(q) < width * 0.35
            and q['conf'] > 0.15
        ):
            continue
        if chain and (remaining(q) > remaining(chain[-1]) + 0.15 or q['ts'] <= chain[-1]['ts']):
            continue
        chain.append(q)
    if len(chain) < 8 or remaining(chain[0]) < 3 or remaining(chain[-2]) >= 0:
        return
    first = next(i for i, x in enumerate(chain) if remaining(x) < 0)
    if first < 6 or straight(chain[: first + 1]) < 0.77:
        return
    if any(
        y['ts'] - x['ts'] > 0.14 or distance(x, y) > 30 * (y['ts'] - x['ts']) + 0.45 for x, y in zip(chain, chain[1:])
    ):
        return
    return chain[first]['ts']


def rolling_exit(row, ball, path, actions):
    """A low cross can be recorded as a failed pass when it runs wide of goal."""
    end = row['end']
    attempts = [e for e in events(actions, max(row['start'], end - 3), end) if e['id'] in row['actions']]
    if not attempts:
        return
    last = max(attempts, key=lambda x: x['start_ms'])
    if last['kind'] != 'pass' or last['success'] is not False or not last.get('start_xy'):
        return
    goal = path.meta['length'] if last['direction'] == 'right' else 0
    if abs(last['start_xy'][0] - goal) > 6:
        return
    t = last['start_ms'] / 1000
    if overlaps(t, end, path.meta['replays']) or events(actions, t + 0.001, end - 0.001):
        return
    chain = []
    for q in ball.window(t, end - 0.1):
        if not (
            q['conf'] > 0.15
            and -0.8 < depth(q, goal) < 5
            and 0 < q['y_m'] < path.meta['width']
            and q['dist'] is not None
            and q['dist'] > 0.65
        ):
            continue
        if chain:
            dt = q['ts'] - chain[-1]['ts']
            if dt <= 0 or distance(chain[-1], q) > 12 * dt + 0.45:
                continue
            if dt > 0.18:
                chain = []
        chain.append(q)
        outside = [p for p in chain if depth(p, goal) < 0]
        if (
            len(chain) >= 10
            and len(outside) >= 3
            and abs(outside[0]['y_m'] - path.meta['width'] / 2) > 3
            and distance(chain[0], outside[0]) > 4
            and straight(chain) > 0.87
            and outside[0]['ts'] < end - 0.3
        ):
            return outside[0]['ts']
