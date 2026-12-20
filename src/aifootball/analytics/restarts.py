"""Refine restart and possession times on the measured ball timeline."""

from collections import Counter

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.possession import BallPath


def change(row, method, **fields):
    return dict(row, **fields, v8=method, edits=[*row['edits'], method])


def launches(path):
    """Last observation at rest, before a kick or a short occlusion."""
    rows = path.rows
    for i, q in enumerate(rows[:-1]):
        t = q['ts']
        r = rows[i + 1]
        if distance(q, r) < 0.18 and r['ts'] - t < 0.24:
            continue
        edge = min(q['y_m'], path.meta['width'] - q['y_m'])
        central = abs(q['x_m'] - path.meta['length'] / 2) < 1.2 and abs(q['y_m'] - path.meta['width'] / 2) < 2.5
        if not central and edge > 1.5:
            continue
        if path.edge(q) < -0.5:
            continue
        prev = path.window(t - 0.6, t)
        if len(prev) < 5 or t - prev[0]['ts'] < 0.25 or any(distance(q, x) > 0.45 for x in prev):
            continue
        nxt = path.window(t + 0.001, t + 2.25)
        if not nxt or distance(q, nxt[0]) > 32 * (nxt[0]['ts'] - t) + 1:
            continue
        if not any(distance(q, x) > 2.5 and path.edge(x) > 0.3 for x in nxt):
            continue
        if any(distance(q, x) < 0.2 and t + 0.18 < x['ts'] < t + 1 for x in nxt):
            continue
        team = Counter(path.side(x) for x in prev if path.side(x)).most_common()
        if len(team) > 1 and team[0][1] == team[1][1]:
            continue
        if overlaps(t - 0.4, r['ts'], path.meta['replays']):
            continue
        side = team[0][0] if team and team[0][1] >= 2 else None
        yield q, side, nxt


def advance(path, q, side, hi):
    """Stop following the pass at the first opponent, break in motion or exit."""
    first = q['ts']
    last = q
    seen = []
    flight = path.window(first, min(hi, first + 3))
    for i, p in enumerate(flight[1:], 1):
        dt = p['ts'] - last['ts']
        if dt > 1.55 or distance(last, p) > 30 * dt + 1 or path.edge(p) < -0.5:
            break
        if path.side(p) not in (side, None):
            # One proximity sample during a fast, straight pass does not
            # establish a turnover. Never skip two consecutive observations.
            if i + 1 == len(flight):
                break
            following = flight[i + 1]
            elapsed = following['ts'] - last['ts']
            if not (
                elapsed <= 0.28
                and path.side(following) in (side, None)
                and 8 * elapsed < distance(last, following)
                and distance(last, following) >= 0.95 * (distance(last, p) + distance(p, following))
            ):
                break
        if p['ts'] - first > 0.45 and distance(q, p) < 1:
            break
        seen.append(p)
        last = p
    return seen


def interrupted(side, start, end, actions, meta):
    return overlaps(start, end, meta['replays']) or any(
        start <= a['start_ms'] / 1000 < end - 0.01 and (a['side'] != side or a['kind'] == 'turnover') for a in actions
    )


def prepare(row, q, side, path, actions, limit):
    """Discard standing time only if followed by a verified departure."""
    t = q['ts']
    if not side or row['side'] != side or row['contact_reason'] or row.get('v8') or t - row['start'] < 0.5:
        return
    prev = path.window(row['start'], t)
    setup = path.window(max(row['start'], t - 1.2), t)
    if max(distance(p, q) for p in setup) > 0.85 or any(path.side(p) not in (side, None) for p in setup):
        return
    # A player carrying through the centre can slow down before a normal pass.
    # Require the centre spot to have been occupied throughout the setup.
    if path.edge(q) > 2 and max(distance(p, q) for p in prev) > 1:
        return
    if max(distance(p, q) for p in prev) > 1.8 and not (
        t - row['start'] >= 2
        and any(e['kind'] == 'pass' and e['side'] == side and abs(e['start_ms'] / 1000 - t) < 0.25 for e in actions)
    ):
        return
    if t - row['start'] < 2.5 and any(
        e['kind'] == 'recovery' and row['start'] <= e['start_ms'] / 1000 < t for e in actions
    ):
        return
    if any(row['start'] <= a['start_ms'] / 1000 < t - 0.25 and a['kind'] != 'recovery' for a in actions):
        return
    flight = advance(path, q, side, limit)
    if not flight or max(distance(q, p) for p in flight) < 3 or not any(path.edge(p) > 1.5 for p in flight):
        return
    b = row['end']
    if b < t + 0.6:
        if interrupted(side, t, flight[-1]['ts'], actions, path.meta):
            return
        if len(flight) < 5 or flight[-1]['ts'] < t + 0.7:
            return
        b = flight[-1]['ts']
    if any(e['side'] != side and t <= e['start_ms'] / 1000 < min(t + 0.35, b) for e in actions) or overlaps(
        row['start'], b, path.meta['replays']
    ):
        return
    return change(row, 'first_kick', start=t, end=b)


def new_play(number, side, a, b, method):
    key = f'{number}-restart-{round(1000 * a)}'
    return dict(
        id=key,
        period=number,
        side=side,
        start=a,
        end=b,
        v8=method,
        edits=[method],
        contact_reason='',
        inferred=True,
        sources=[key],
        deflections=[],
        actions=[],
        boundary='gap',
    )


def restart_shot(q, side, path, actions, number, limit):
    """Stop at the goal line, before the ball bounces back from the boards."""
    a = q['ts']
    shot = any(e['kind'] == 'shot' and e['side'] == side and abs(e['start_ms'] / 1000 - a) < 0.15 for e in actions)
    if shot:
        flight = path.window(a, min(limit, a + 2.6))
        for i, p in enumerate(flight):
            if i and (
                p['ts'] - flight[i - 1]['ts'] > 0.6
                or distance(p, flight[i - 1]) > 32 * (p['ts'] - flight[i - 1]['ts']) + 0.9
                or (path.side(p) not in (None, side) and path.side(flight[i - 1]) == path.side(p))
            ):
                break
            if (
                i >= 6
                and min(p['x_m'], path.meta['length'] - p['x_m']) <= 0.5
                and abs(p['y_m'] - q['y_m']) > path.meta['width'] * 0.5
                and not interrupted(side, a, p['ts'], actions, path.meta)
            ):
                return new_play(number, side, a, p['ts'], 'restart_shot')


def release(q, side, following, path, period, actions, number, limit, right):
    """Use a launch within a stop to amend a receiver or infer a missing pass."""
    a = q['ts']
    if limit - a < 0.4 or not overlaps(a - 1, a + 0.6, period['stops']):
        return
    early = [x for x in following if x['ts'] < min(a + 1.25, limit)]
    if not early:
        return
    teams = Counter(path.side(x) for x in early if path.side(x))
    if side:
        shot = restart_shot(q, side, path, actions, number, limit)
        if shot:
            return shot
    if path.edge(q) < -0.2:
        return
    if not side:
        if len(teams) != 1 or sum(teams.values()) < 4 or min(q['x_m'], path.meta['length'] - q['x_m']) < 2:
            return
        side = next(iter(teams))
    center = abs(q['y_m'] - path.meta['width'] / 2) < 1
    if (
        center
        and right
        and right['side'] == side
        and 0.35 < limit - a <= 5
        and not right['contact_reason']
        and not right.get('v8')
    ):
        pts = path.window(a, limit)
        if (
            len(pts) >= 7
            and not interrupted(side, a, limit, actions, path.meta)
            and all(path.side(x) in (side, None) and path.edge(x) > 0 for x in pts)
            and distance(q, pts[-1]) > 3
            and any(distance(q, x) > 3 and x['ts'] <= a + 1.5 for x in pts)
        ):
            return change(right, 'kickoff', start=a)
    flight = advance(path, q, side, limit)
    if not flight:
        return
    b = flight[-1]['ts']
    reach = max(distance(q, x) for x in flight)
    if reach < 4 or interrupted(side, a, b, actions, path.meta) or not any(path.edge(x) > 2 for x in flight):
        return
    if right and right['side'] == side and limit - a < 5:
        if not center and (b - a < 0.6 or path.side(q) != side):
            return
        if (
            right['contact_reason']
            or right.get('v8')
            or b < limit - 0.45
            or interrupted(side, a, limit, actions, path.meta)
        ):
            return
        return change(right, 'restart_pass', start=a)
    if (
        len(flight) >= 3
        and path.side(q) == side
        and abs(flight[-1]['y_m'] - q['y_m']) > path.meta['width'] * 0.7
        and any(path.side(x) == side for x in flight[-2:])
    ):
        exits = path.window(b, min(limit, b + 1))[1:]
        if (
            exits
            and path.edge(exits[0]) < 0
            and distance(flight[-1], exits[0]) < 25 * (exits[0]['ts'] - b)
            and not interrupted(side, a, exits[0]['ts'], actions, path.meta)
        ):
            return new_play(number, side, a, exits[0]['ts'], 'diagonal')
    if b - a < 0.45 or reach / (b - a) < 3 or len(flight) < 4:
        return
    if len([x for x in flight if path.side(x) is None]) < 3:
        return
    if not any(path.side(x) == side and distance(q, x) > 4 for x in flight):
        return
    if not center and (
        reach < 8
        or distance(q, flight[-1]) < 0.75 * reach
        or not any(1.5 < distance(q, p) < 0.85 * reach for p in flight)
    ):
        return
    # A fixed object near the boards sometimes replaces the moving ball.
    for p in flight:
        if path.side(p) or p['ts'] > b - 1:
            continue
        samples = path.window(p['ts'], p['ts'] + 1)
        if len(samples) >= 12 and max(distance(p, x) for x in samples) < 0.4:
            return
    if center and any(distance(q, x) < 0.8 for x in path.window(b + 0.3, min(limit, b + 8))):
        return
    return new_play(number, side, a, b, 'dead_ball_pass')


def refine_restarts(rows, samples, meta, number, period, side_map, actions):
    """Preserve v7 rows unless a measured launch, reception or finish changes them."""
    path = BallPath([p for p in samples if period['span'][0] <= p['ts'] <= period['span'][1]], meta, side_map)
    result = keeper_resets(rows, path, actions)
    for q, side, following in launches(path):
        a = q['ts']
        # A reviewed contact is also a hard boundary for a new passage of play.
        index = next((i for i, r in enumerate(result) if r['end'] >= a), len(result))
        row = result[index] if index < len(result) else None
        if row and row['start'] <= a:
            limit = result[index + 1]['start'] if index + 1 < len(result) else period['span'][1]
            amended = prepare(row, q, side, path, actions, limit)
            if amended:
                result[index] = amended
        else:
            limit = row['start'] if row else period['span'][1]
            amended = release(q, side, following, path, period, actions, number, limit, row)
            if amended:
                if row and amended['id'] == row['id']:
                    result[index] = amended
                else:
                    result.insert(index, amended)
    with_pass = []
    directions = {e['side']: e['direction'] for e in actions}
    for r in [*result, None]:
        lo = with_pass[-1]['end'] if with_pass else period['span'][0]
        hi = r['start'] if r else period['span'][1]
        extra = hidden_pass(path, period, lo, hi, directions, actions, number)
        if extra:
            with_pass.append(extra)
        if r:
            with_pass.append(r)
    result = discard_preparation(join_receivers(with_pass, path, actions), path)
    return [
        finish(r, path, period, actions, result[i + 1]['start'] if i + 1 < len(result) else period['span'][1])
        for i, r in enumerate(result)
    ]


def keeper_resets(rows, path, actions):
    """Distinguish fetching the ball behind goal from the actual throw."""
    result = []
    directions = {e['side']: e['direction'] for e in actions}
    for r in rows:
        if r['contact_reason'] or r['side'] not in directions:
            result.append(r)
            continue
        a, b = r['start'], r['end']
        side = r['side']
        goal = 0 if directions[side] == 'right' else path.meta['length']
        outside = [
            p
            for p in path.window(a, b)
            if abs(p['x_m'] - goal) < 2 and path.edge(p) < -0.2 and abs(p['y_m'] - path.meta['width'] / 2) < 4
        ]
        if outside and outside[-1]['ts'] - a > 1 and not overlaps(a, b, path.meta['replays']):
            t = outside[-1]['ts']
            events = [e for e in actions if a <= e['start_ms'] / 1000 < b]
            passes = [e for e in events if e['kind'] == 'pass' and e['side'] == side]
            if len(passes) == 1 and all(e['side'] == side and e['kind'] in ('recovery', 'pass') for e in events):
                kick = passes[0]['start_ms'] / 1000
                pts = path.window(t, min(kick + 0.1, b))
                owned = [p for p in pts if path.side(p) == side and path.edge(p) > 1]
                if owned and 0 < kick - t < 3 and abs(goal - owned[0]['x_m']) < 5 and owned[0]['ts'] - a > 1.2:
                    u = owned[0]
                    flight = path.window(u['ts'], min(b, kick + 1.2))
                    if (
                        len(flight) > 6
                        and distance(u, flight[-1]) > 4
                        and all(path.side(x) in (side, None) for x in flight)
                    ):
                        r = change(r, 'goal_restart', start=u['ts'])
        if (
            result
            and result[-1].get('v8') == 'goal_restart'
            and result[-1]['side'] == side
            and 0 <= a - result[-1]['end'] < 1
            and any(x['kind'] == 'carry' and x['side'] == side and abs(a - x['start_ms'] / 1000) < 0.2 for x in actions)
        ):
            left = result[-1]
            mid = path.window(left['end'] - 0.08, a + 0.12)
            if (
                len(mid) >= 3
                and distance(mid[0], mid[-1]) < 2
                and not overlaps(left['end'], a, path.meta['replays'])
                and not any(confirmed(g, path.meta['fps']) and path.side(g[0]) != side for g in stable_control(mid))
                and not any(
                    left['end'] <= x['start_ms'] / 1000 < a
                    and x['side'] != side
                    and x['kind'] not in ('recovery', 'turnover')
                    for x in actions
                )
            ):
                result[-1] = change(
                    dict(left, edits=left['edits'] + r['edits']),
                    'restart_reception',
                    end=b,
                    boundary=r['boundary'],
                    sources=left['sources'] + r['sources'],
                    deflections=left['deflections'] + r['deflections'],
                    actions=left['actions'] + r['actions'],
                )
                continue
        result.append(r)
    return result


def finish(row, path, period, actions, limit):
    if row['contact_reason']:
        return row
    b = row['end']
    side = row['side']
    for a, z in period['stops']:
        if z > b:
            limit = min(limit, a)
    if limit - b < 0.25:
        return row
    points = path.window(b - 0.3, min(limit, b + 2.2))
    if len(points) < 6 or points[0]['ts'] > b or points[-1]['ts'] < b + 0.25:
        return row
    for e in actions:
        t = e['start_ms'] / 1000
        if (
            e['kind'] == 'shot'
            and (abs(t - b) < 0.08 or (row.get('v7') == 'shot_flight' and 0 < b - t < 1))
            and e['side'] == side
        ):
            for reply in actions:
                end = min(limit, reply['start_ms'] / 1000)
                if (
                    reply.get('shot_id') != e['id']
                    or reply['start_ms'] / 1000 > limit + 0.001
                    or reply['kind'] not in ('save', 'shot_block')
                    or not b + 0.2 < end <= min(limit, b + 1.2)
                ):
                    continue
                flight = path.window(b - 0.04, end - 0.001)
                if (
                    len(flight) >= 5
                    and not interrupted(side, b, end, actions, path.meta)
                    and reply['side'] != side
                    and end - t <= 1.25
                    and all(path.edge(p) >= 0 for p in flight)
                    and not any(
                        path.side(g[0]) != side and (confirmed(g, path.meta['fps']) or distance(g[0], g[-1]) < 0.6)
                        for g in stable_control(flight)
                    )
                    and distance(flight[0], flight[-1]) > 3
                    and end - flight[-1]['ts'] < 0.1
                    and all(distance(p, q) < 30 * (q['ts'] - p['ts']) + 0.7 for p, q in zip(flight, flight[1:]))
                ):
                    return change(row, 'last_shot', end=end)
    # Do not ascribe a long clearance across the court to the last carrier.
    if (
        row.get('v8')
        or row['boundary'] not in ('gap', 'stop')
        or path.edge(points[0]) < 2.5
        or any(e['kind'] == 'carry' and e['side'] == side and b - 4 < e['start_ms'] / 1000 <= b for e in actions)
    ):
        return row
    points = [
        p
        for i, p in enumerate(points)
        if not (
            0 < i < len(points) - 1
            and path.side(p)
            and not path.side(points[i - 1])
            and not path.side(points[i + 1])
            and distance(points[i - 1], p) + distance(p, points[i + 1]) > 4 * distance(points[i - 1], points[i + 1])
            and distance(p, points[i - 1]) > 4
        )
    ]
    for i, p in enumerate(points):
        if (
            path.side(p)
            or path.edge(p) < -0.15
            or (
                i
                and (
                    p['ts'] - points[i - 1]['ts'] > 1.1
                    or distance(points[i - 1], p) > 25 * (p['ts'] - points[i - 1]['ts']) + 0.45
                )
            )
        ):
            break
        if p['ts'] > b + 0.3 and path.edge(p) < 0.7 and not interrupted(side, b, p['ts'], actions, path.meta):
            length = sum(distance(u, v) for u, v in zip(points[:i], points[1 : i + 1]))
            if distance(points[0], p) > max(0.94 * length, 3.5) and length / (p['ts'] - points[0]['ts']) > 3:
                return change(row, 'touchline', end=p['ts'])
    return row


def discard_preparation(rows, path):
    """Do not publish an interval only showing the ball being set down."""
    result = []
    for r in rows:
        a, b = r['start'], r['end']
        points = path.window(a, b)
        if points and not r['contact_reason'] and not r['actions'] and not r.get('v8') and b - a >= 1.5:
            last = points[-1]
            still = path.window(b - 1.5, b)
            if (
                b - last['ts'] < 0.1
                and min(last['y_m'], path.meta['width'] - last['y_m']) < 1.2
                and len(still) >= 8
                and max(distance(q, last) for q in still) < 0.7
                and max(distance(q, last) for q in points) < 1.8
            ):
                r = change(r, 'setup_only', contact_reason='restart_setup')
        result.append(r)
    return result


def hidden_pass(path, period, lo, hi, directions, actions, number):
    """Recover a long corner or keeper pass ending in measured team control."""
    if hi - lo < 2:
        return
    for _, z in period['stops']:
        if not lo < z < hi:
            continue
        for q in path.window(max(lo, z - 2.5), min(hi, z + 0.15)):
            t = q['ts']
            if path.edge(q) < -0.2:
                continue
            u = q
            flight = [q]
            for p in path.window(t, min(hi, t + 1.6))[1:]:
                dt = p['ts'] - u['ts']
                if dt > 0.5 or distance(u, p) > 26 * dt + 0.45 or path.edge(p) < 0.2:
                    break
                u = p
                flight.append(p)
            if (
                len(flight) < 8
                or u['ts'] - t < 0.45
                or distance(q, u) < 10
                or distance(q, u) < 0.90 * sum(distance(x, y) for x, y in zip(flight, flight[1:]))
            ):
                continue
            after = path.window(u['ts'] + 0.01, min(hi, t + 6))
            own = [p for p in after if path.side(p)]
            if len(own) < 5 or own[-1]['ts'] > hi - 0.4:
                continue
            sides = set(path.side(p) for p in flight + own if path.side(p))
            if len(sides) != 1 or own[0]['ts'] - u['ts'] > 3 or distance(u, own[0]) > 12:
                continue
            side = sides.pop()
            if side not in directions:
                continue
            length, width = path.meta['length'], path.meta['width']
            goal = 0 if directions.get(side) == 'right' else length
            if abs(q['x_m'] - goal) < 5:
                releases = [x for x in flight if path.side(x) == side and abs(x['y_m'] - width / 2) < 3.5]
                if len(releases) < 3 or path.edge(own[-1]) > 1.5:
                    continue
                t = releases[0]['ts']
            elif abs(q['x_m'] - (length - goal)) < 3 and min(q['y_m'], width - q['y_m']) < 3:
                if not any(confirmed(g, path.meta['fps']) for g in stable_control(own)):
                    continue
            else:
                continue
            if not interrupted(side, t, own[-1]['ts'], actions, path.meta):
                return new_play(number, side, t, own[-1]['ts'], 'restart_receiver')


def join_receivers(rows, path, actions):
    """No new possession when a completed restart ends exactly at reception."""
    result = []
    for r in rows:
        a, side = r['start'], r['side']
        if (
            result
            and result[-1].get('v8') == 'first_kick'
            and result[-1]['boundary'] == 'stop'
            and not r['contact_reason']
            and not r.get('v8')
            and result[-1]['side'] == side
            and a == result[-1]['end']
        ):
            left = result[-1]
            received = path.window(a, a + 0.35)
            if (
                len(received) >= 4
                and all(path.side(x) == side for x in received)
                and any(
                    e['side'] == side
                    and e['kind'] == 'pass'
                    and e.get('success')
                    and left['start'] <= e['start_ms'] / 1000 < a
                    for e in actions
                )
                and not interrupted(side, left['start'], a + 0.15, actions, path.meta)
            ):
                result.pop()
                r = change(
                    dict(r, edits=left['edits'] + r['edits']),
                    'kick_reception',
                    start=left['start'],
                    sources=left['sources'] + r['sources'],
                    deflections=left['deflections'] + r['deflections'],
                    actions=left['actions'] + r['actions'],
                )
        result.append(r)
    return result
