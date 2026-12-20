"""Split a possession only when the ball leaves play and a new kick-in is observed."""

from aifootball.analytics.camera_play import follow, initial
from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control


def _edge(p, width):
    return min(p['y_m'], width - p['y_m'])


def _release(ball, p, width, until=None):
    t = p['ts']
    if not (-0.5 <= _edge(p, width) <= 0.8 and p['team'] and p['dist'] < 0.6):
        return
    if any(distance(x, p) < 0.42 for x in ball.window(t + 0.001, t + 0.25)):
        return
    at_rest = [x for x in ball.window(t - 0.5, t) if distance(x, p) < 0.35]
    same = {x['ts'] for x in at_rest if x['team'] == p['team']}
    if len(same) < 3 or at_rest[0]['ts'] > t - 0.15:
        return
    kick = initial(ball, p)
    if not kick or kick[1]['ts'] > t + 0.4:
        return
    if until is not None:
        kick = follow(ball, kick, until)
    if _edge(kick[-1], width) < 1.8:
        return
    if distance(p, kick[-1]) < 3 or any(
        distance(x, y) > 28 * (y['ts'] - x['ts']) + 0.45 for x, y in zip(kick, kick[1:])
    ):
        return
    return kick


def _exit(path, players, period, row, p):
    t, width = p['ts'], path.meta['width']
    nearby = [
        x
        for x in path.window(max(row['start'] + 0.5, t - 5), t - 0.4)
        if distance(p, x) < 1.8 and -0.9 < _edge(x, width) < 0.22
    ]
    if len(nearby) < 3 or nearby[-1]['ts'] - nearby[0]['ts'] < 0.15:
        return
    if any(_edge(x, width) > 1.2 for x in path.window(nearby[0]['ts'], t)):
        return
    # A kick-in taker may stand outside the court. Require a persistent track
    # on the line even when control.parquet follows another player's feet.
    taker = [
        x
        for x in players.window(t - 0.45, t + 0.03)
        if x['role'] == 'player'
        and x['track_id'] == p['track_id']
        and x['team'] == p['team']
        and distance(p, x) < 1.1
        and _edge(x, width) <= 0.24
    ]
    if len(taker) < 4 or taker[-1]['ts'] - taker[0]['ts'] < 0.2 or taker[-1]['ts'] < t - 0.12:
        return
    crossing = [x for x in nearby if _edge(x, width) < -0.1]
    if len(crossing) >= 2:
        return crossing[0]['ts']
    # Registration at the boards is approximate. In a marginal case demand
    # a pause, a break in measurements and a change of taker across teams.
    if path.side(p) == row['side'] or min(_edge(x, width) for x in nearby) > 0.1:
        return
    for x, y in zip(nearby, nearby[1:]):
        if (
            0.32 < y['ts'] - x['ts'] < 2
            and overlaps(nearby[0]['ts'], x['ts'], period['stops'])
            and path.side(x) == row['side']
            and not path.window(x['ts'] + 0.001, y['ts'] - 0.001)
        ):
            return nearby[0]['ts']


def _split(row, path, ball, players, actions, period):
    a, b = row['start'], row['end']
    for p in ball.window(a + 1.4, b - 0.85):
        t = p['ts']
        side = path.side(p)
        if not side or not 1 < p['x_m'] < path.meta['length'] - 1:
            continue
        kick = _release(ball, p, path.meta['width'])
        if not kick:
            continue
        out = _exit(path, players, period, row, p)
        if out is None or overlaps(out - 0.2, t + 0.8, path.meta['replays']):
            continue
        if any(out <= e['start_ms'] / 1000 < t for e in actions):
            continue
        # A pass out of play cannot by itself prove a restart. Confirm the
        # original team's return from a measured carry at the end of the kick.
        for e in actions:
            u = e['start_ms'] / 1000
            if not (
                t + 0.3 <= u <= min(b - 0.4, t + 1.4)
                and e['kind'] in ('carry', 'recovery', 'interception')
                and e['side'] == row['side']
                and e.get('track_id') is not None
            ):
                continue
            if not any(
                x['track_id'] == e['track_id']
                and path.side(x) == row['side']
                and x['dist'] < 0.45
                and abs(x['ts'] - u) < 0.18
                for x in kick
            ):
                continue
            groups = stable_control(path.window(u, min(b, u + 1.25)))
            if not any(
                confirmed(g, path.meta['fps']) and g[0]['track_id'] == e['track_id'] and path.side(g[0]) == row['side']
                for g in groups
            ):
                continue
            if any(t <= other['start_ms'] / 1000 < u and other['side'] != side for other in actions):
                continue
            return out, t, side, u


def _opening(row, path, ball, earliest, actions, stops):
    """Keep the original kick-in when only the receiving end was labelled."""
    a = row['start']
    for p in ball.window(max(earliest, a - 1.5), a - 0.3):
        t = p['ts']
        if path.side(p) != row['side'] or (p['rival'] is not None and p['rival'] < p['dist'] + 0.3):
            continue
        if not overlaps(t - 1.2, t + 0.2, stops) or not 1 < p['x_m'] < path.meta['length'] - 1:
            continue
        kick = _release(ball, p, path.meta['width'], a + 0.1)
        if not kick or kick[-1]['ts'] < a - 0.12 or overlaps(t - 0.2, a, path.meta['replays']):
            continue
        if any(t <= e['start_ms'] / 1000 < a for e in actions):
            continue
        pts = path.window(t, a + 0.1)
        if not pts or distance(kick[-1], pts[-1]) > 2 or distance(p, kick[-1]) < 4:
            continue
        if any(path.side(g[0]) != row['side'] and confirmed(g, path.meta['fps']) for g in stable_control(pts)):
            continue
        return t
    return a


def _new(row, method, side, start, end, boundary, actions):
    key = f'{row["id"]}-{method}-{round(start * 1000)}'
    return dict(
        id=key,
        period=row['period'],
        start=start,
        end=end,
        side=side,
        boundary=boundary,
        sources=[key],
        deflections=[],
        split_from=row['id'],
        actions=actions,
        contact_reason='',
        inferred=True,
        edits=[method],
        v11=method,
    )


def adjust_throws(rows, path, ball, players, actions, period):
    result = []
    for row in rows:
        if row['contact_reason'] or row.get('v11'):
            result.append(row)
            continue
        earliest = result[-1]['end'] if result else period['span'][0]
        start = _opening(row, path, ball, earliest, actions, period['stops'])
        if start < row['start']:
            row = dict(row, start=start, v11='kick_in', edits=[*row['edits'], 'kick_in'])
        split = _split(row, path, ball, players, actions, period)
        if not split:
            result.append(row)
            continue
        out, t, side, u = split
        ids = set(row['actions'])
        late = [
            e['id'] for e in actions if e['id'] in ids and e['start_ms'] / 1000 >= (u if side != row['side'] else t)
        ]
        early = [e['id'] for e in actions if e['id'] in ids and e['start_ms'] / 1000 <= out]
        result.append(
            dict(
                row,
                start=start,
                end=out,
                boundary='stop',
                actions=early,
                edits=[*row['edits'], 'touchline_exit'],
                v11='touchline_exit',
            )
        )
        if side != row['side']:
            result.append(_new(row, 'touchline_restart', side, t, u, 'opponent', []))
        else:
            u = t
        result.append(_new(row, 'touchline_return', row['side'], u, row['end'], row['boundary'], late))
    return result
