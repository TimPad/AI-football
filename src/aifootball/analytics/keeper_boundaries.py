"""Refine the start of goalkeeper restarts and receptions using observed ball motion."""

from aifootball.analytics.camera_play import image_distance, initial
from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control


def _release(path, ball, row, event, goal, held, keeper, period):
    """Distinguish holding the ball during a stoppage from an actual throw."""
    a = row['start']
    t = event['start_ms'] / 1000
    if not any(x < a and a - 3 <= y <= t for x, y in period['stops']):
        return
    if not 0.25 < t - a < 3 or len(held) < 5 or held[-1]['ts'] - held[0]['ts'] < 0.3:
        return
    # Some keepers are tagged as outfield players. Require evidence along
    # the end line when the role is absent. The floor projection of a ball
    # held at chest height often lies just beyond that line.
    sign = 1 if goal == 0 else -1
    if not keeper and sum((x['x_m'] - goal) * sign < 0 for x in held) < 3:
        return
    if sum(x['dist'] > 0.3 for x in held) < 0.6 * len(held):
        return
    for p in ball.window(max(a + 0.28, t - 0.5), t + 0.35):
        if p['conf'] < 0.25 or not 0 < sign * (p['x_m'] - goal) < 7 or not 1 < p['y_m'] < path.meta['width'] - 1:
            continue
        if not any(0 <= p['ts'] - q['ts'] < 0.26 and image_distance(p, q) < 170 for q in held):
            continue
        chain = initial(ball, p)
        if not chain or chain[1]['ts'] - p['ts'] > 0.12:
            continue
        end = chain[-1]
        if (end['x_m'] - p['x_m']) * sign < 2.5 or not 0 < end['y_m'] < path.meta['width']:
            continue
        if any(image_distance(q, r) > 2400 * (r['ts'] - q['ts']) + 9 for q, r in zip(chain, chain[1:])):
            continue
        # A wind-up may fit the outgoing line. After a gap, take the
        # earliest moving sample outside reach instead of the wind-up.
        gaps = [q for q, r in zip(chain, chain[1:]) if r['ts'] - q['ts'] > 0.16]
        if not gaps:
            return p['ts']
        for q in ball.window(gaps[-1]['ts'] + 0.01, end['ts'] - 0.1):
            if q['dist'] is None or q['dist'] < 0.8 or not 0 < (q['x_m'] - goal) * sign < 6:
                continue
            rest = [r for r in chain if r['ts'] > q['ts']]
            if (
                len(rest) >= 3
                and image_distance(q, rest[0]) < 2400 * (rest[0]['ts'] - q['ts']) + 9
                and (end['x_m'] - q['x_m']) * sign > 2
            ):
                return q['ts']


def _catch(path, ball, row, event, goal, players):
    """Wait for a high incoming ball to approach the player who next distributes."""
    a = row['start']
    t = event['start_ms'] / 1000
    if t - a < 1 or abs(event['start_xy'][1] - path.meta['width'] / 2) > 3:
        return
    high = [x for x in ball.window(a - 0.4, a + 0.75) if x['y_m'] < -4 and x['conf'] > 0.4]
    if len(high) < 4 or high[-1]['v'] - high[0]['v'] < 50:
        return
    track = event['track_id']
    # Closest player to the airborne ball may be a defender. Check the
    # central receiver stays near goal and distributes after the descent.
    approach = [
        x
        for x in ball.window(high[-1]['ts'], min(a + 2.25, t - 0.35))
        if x['track_id'] == track and path.side(x) == row['side'] and 0.8 <= x['dist'] < 1.6 and x['conf'] > 0.45
    ]
    if len(approach) < 4:
        return
    last = approach[-1]
    near = [x for x in approach if last['ts'] - x['ts'] < 0.25]
    if len(near) < 4 or last['ts'] - near[0]['ts'] < 0.09 or image_distance(near[0], last) < 35:
        return
    if near[0]['dist'] - last['dist'] < 0.15 or last['ts'] < a + 0.4:
        return
    if any(image_distance(x, y) > 1900 * (y['ts'] - x['ts']) + 8 for x, y in zip(near, near[1:])):
        return
    anchor = [
        p
        for p in players.window(a, t)
        if p['track_id'] == track
        and path.side(p) == row['side']
        and abs(p['x_m'] - goal) < 5.5
        and abs(p['y_m'] - path.meta['width'] / 2) < 3
    ]
    if len(anchor) < 0.7 * (t - a) * path.meta['fps'] or distance(anchor[0], anchor[-1]) > 3:
        return
    if any(confirmed(group, path.meta['fps']) for group in stable_control(path.window(a, last['ts']))):
        return
    # A catch often hides the ball. Estimate the short remaining approach
    # from image velocity and the next sighting in this keeper's hands.
    held = [
        p
        for p in ball.window(last['ts'] + 0.1, t + 0.65)
        if p['track_id'] == track and path.side(p) == row['side'] and p['dist'] < 0.8 and image_distance(last, p) < 180
    ]
    if len(held) < 2:
        return
    du, dv = last['u'] - near[0]['u'], last['v'] - near[0]['v']
    projection = (held[0]['u'] - last['u']) * du + (held[0]['v'] - last['v']) * dv
    dt = projection * (last['ts'] - near[0]['ts']) / (du**2 + dv**2)
    if 0 <= dt <= 0.32 and last['ts'] + dt <= held[0]['ts']:
        return round(last['ts'] + dt, 6)


def adjust_keepers(rows, path, ball, players, actions, period):
    """Trim preparation and premature defensive assignments, preserving other rows."""
    result = list(rows)
    passes = [
        e
        for e in actions
        if e['kind'] == 'pass'
        and e.get('track_id') is not None
        and e.get('start_xy')
        and e.get('end_xy')
        and e.get('direction') in ('left', 'right')
    ]
    for i, row in enumerate(rows):
        if row.get('contact_reason') or row.get('v11'):
            continue
        a, b = row['start'], row['end']
        for e in passes:
            t = e['start_ms'] / 1000
            if e['side'] != row['side'] or not a + 0.25 < t < min(b - 0.3, a + 4):
                continue
            goal = 0 if e['direction'] == 'right' else path.meta['length']
            delta = abs(e['end_xy'][0] - goal) - abs(e['start_xy'][0] - goal)
            if abs(e['start_xy'][0] - goal) > 6 or delta < 6 or overlaps(a - 0.4, t + 0.6, path.meta['replays']):
                continue
            k = e['track_id']
            track = [p for p in players.window(a - 0.3, t + 0.1) if p['track_id'] == k and path.side(p) == row['side']]
            if len(track) < 0.5 * (t - a) * path.meta['fps']:
                continue
            before = [x for x in actions if a - 0.01 <= x['start_ms'] / 1000 < t]
            if any(
                x['kind'] in ('save', 'shot', 'shot_block', 'turnover', 'pickup') or x['side'] != row['side']
                for x in before
            ):
                continue
            held = [
                p
                for p in ball.window(a - 0.6, t + 0.1)
                if p['track_id'] == k and path.side(p) == row['side'] and p['conf'] > 0.25 and p['dist'] < 0.8
            ]
            start = None
            if all(x['kind'] in ('carry', 'recovery') and x.get('track_id') == k for x in before):
                keeper = any(p['role'] == 'goalkeeper' for p in track)
                start = _release(path, ball, row, e, goal, held, keeper, period)
            method = 'keeper_release'
            if start is None and not overlaps(a, t, period['stops']):
                start = _catch(path, ball, row, e, goal, players)
                method = 'high_catch'
            if start and a + 0.25 < start < b - 0.4 and not any(a < x < start for x, _ in period['stops']):
                result[i] = dict(row, start=start, v11=method, edits=[*row.get('edits', []), method])
                break
    return result
