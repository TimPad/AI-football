"""Refine goalkeeper distribution, restarts after touch and shot endpoints within one period."""

import polars as pl

from aifootball.analytics.camera_play import Stream
from aifootball.analytics.contest_play import events
from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.keeper_boundaries import adjust_keepers
from aifootball.analytics.possession import BallPath
from aifootball.analytics.shot_boundaries import adjust_shots
from aifootball.analytics.throw_boundaries import adjust_throws
from aifootball.analytics.wide_restart import adjust_wide


def refine_boundaries(rows, samples, meta, number, period, side_map, actions, state, raw, tracks=None, camera=None):
    if any(row['period'] != number for row in rows):
        raise ValueError('Boundaries must refer to the current period')
    path = BallPath(samples, meta, side_map)
    ball = Stream(raw, period['span'])
    players = Stream(
        state.filter(~pl.col('interpolated')).select('ts', 'team', 'track_id', 'x_m', 'y_m', 'role'), period['span']
    )
    inputs = (path, ball, players, actions, period)
    rows = adjust_throws(rows, *inputs)
    rows = adjust_keepers(rows, *inputs)
    adjusted = corner_setup(rows, path, ball, actions, period)
    rows = adjust_wide(adjusted, path, ball, actions, period, tracks, camera, number)
    rows = restart_reception(rows, *inputs)
    return adjust_shots(rows, *inputs)


def corner_setup(rows, path, ball, actions, period):
    """Distinguish a ball handed over for an opponent's corner from a goalkeeper throw."""
    result = list(rows)
    for i, first in enumerate(rows[:-3]):
        if first.get('v11') != 'keeper_release':
            continue
        touch, last, corner = rows[i + 1 : i + 4]
        if (
            touch['contact_reason'] != 'short_contact'
            or last['contact_reason']
            or corner['contact_reason']
            or last['side'] != first['side']
            or touch['side'] != corner['side']
            or corner['side'] == last['side']
            or last['boundary'] != 'stop'
        ):
            continue
        if touch['start'] - first['end'] > 0.1 or last['start'] - touch['end'] > 0.1:
            continue
        a, b = first['start'], corner['start']
        if not 4 < b - last['end'] < 12 or b - a > 22 or overlaps(a, b, path.meta['replays']):
            continue
        if not any(last['end'] - 0.2 < x < b - 3 and abs(y - b) < 1.2 for x, y in period['stops']):
            continue
        moves = sorted(events(actions, a, b), key=lambda e: e['start_ms'])
        if not moves or moves[0]['kind'] != 'pass' or moves[0]['success'] is not False:
            continue
        if any(e['kind'] not in ('turnover', 'recovery') for e in moves[1:]):
            continue
        points = path.window(touch['start'], touch['end'])
        if (
            len(points) < 6
            or points[-1]['ts'] - points[0]['ts'] < 0.55
            or max(distance(points[0], x) for x in points) > 0.75
        ):
            continue
        # The same recipient takes the rolling ball across the sideline and
        # places it by the corner flag, far from the original crossing.
        width = path.meta['width']
        goal = path.meta['length'] if moves[0]['direction'] == 'left' else 0
        near = [
            p
            for p in ball.window(b - 1.6, b - 0.1)
            if path.side(p) == corner['side']
            and p['track_id'] is not None
            and p['dist'] is not None
            and p['dist'] < 0.6
            and abs(p['x_m'] - goal) < 1.6
            and abs(min(p['y_m'], width - p['y_m'])) < 0.45
        ]
        if not near:
            continue
        q = near[-1]
        still = [x for x in near if x['track_id'] == q['track_id'] and distance(x, q) < 0.3]
        if len(still) < 6 or q['ts'] - still[0]['ts'] < 0.4 or b - q['ts'] > 1:
            continue
        if any(distance(x, q) < 0.35 for x in ball.window(q['ts'] + 0.01, b + 0.15)):
            continue
        rolling = [
            x
            for x in ball.window(last['end'], b - 1.6)
            if x['track_id'] == q['track_id']
            and abs(x['y_m'] - q['y_m']) < 1
            and path.edge(x) < 0
            and abs(x['x_m'] - q['x_m']) > 3
        ]
        if len(rolling) < 3:
            continue
        for j in (i, i + 2):
            old = rows[j]
            result[j] = dict(
                old, contact_reason='restart_setup', v11='corner_setup', edits=[*old['edits'], 'corner_setup']
            )
        result[i + 3] = dict(corner, start=q['ts'], v11='kick_in', edits=[*corner['edits'], 'kick_in'])
    return result


def restart_reception(rows, path, ball, players, actions, period):
    """Continue backwards from a confirmed recovery to the same runner after a kick-in."""
    result = list(rows)
    for i, r in enumerate(rows):
        if r['contact_reason'] or r.get('v11'):
            continue
        a = r['start']
        prior = rows[i - 1]['end'] if i else period['span'][0]
        if a - prior < 1.4:
            continue
        claims = [e for e in events(actions, a - 0.04, a + 0.08) if e['kind'] == 'recovery' and e['side'] == r['side']]
        if len(claims) != 1 or not claims[0].get('track_id'):
            continue
        k = claims[0]['track_id']
        for left, b in period['stops']:
            if not (1.3 < a - b < 3.2 and left < b - 1.6 and prior <= b):
                continue
            if events(actions, b, a - 0.04) or overlaps(b - 0.6, a, path.meta['replays']):
                continue
            # A stationary ball near the line precedes the delivery.
            edge = [
                x
                for x in ball.window(b - 1.25, b)
                if abs(min(x['y_m'], path.meta['width'] - x['y_m'])) < 0.45 and x['conf'] > 0.3
            ]
            if len(edge) < 5 or edge[-1]['ts'] - edge[0]['ts'] < 0.35 or distance(edge[0], edge[-1]) > 0.65:
                continue
            points = [
                x
                for x in ball.window(b, a + 0.06)
                if path.side(x) == r['side']
                and x['track_id'] == k
                and x['dist'] is not None
                and x['dist'] < 0.8
                and x['conf'] > 0.1
                and path.edge(x) > 0
            ]
            if len(points) < 10 or points[0]['ts'] > a - 0.8 or points[-1]['ts'] < a - 0.06:
                continue
            if any(
                y['ts'] - x['ts'] > 0.8 or distance(x, y) > 12 * (y['ts'] - x['ts']) + 0.55
                for x, y in zip(points, points[1:])
            ):
                continue
            head = [x for x in points if x['ts'] - points[0]['ts'] < 0.18 and x['conf'] > 0.3]
            if len({x['ts'] for x in head}) < 3 or min(x['dist'] for x in head) > 0.55 or points[-1]['dist'] > 0.25:
                continue
            t = head[-1]['ts']
            if t <= edge[-1]['ts'] or not 4 < distance(edge[-1], head[-1]) / (t - edge[-1]['ts']) < 28:
                continue
            # A competing stationary detection during the camera pan must
            # not overrule an actual sustained reception by the other team.
            if any(confirmed(g, path.meta['fps']) for g in stable_control(path.window(b, a))):
                continue
            track = [x for x in players.window(t, a) if x['track_id'] == k and path.side(x) == r['side']]
            if (
                len(track) < 0.8 * (a - t) * path.meta['fps']
                or distance(track[0], head[-1]) > 2
                or distance(track[-1], points[-1]) > 1.5
            ):
                continue
            if not any(
                x['ts'] < t - 0.08
                and 1.5 < distance(x, head[-1]) < 7
                and distance(x, edge[-1]) + distance(x, head[-1]) < 1.1 * distance(edge[-1], head[-1])
                for x in ball.window(b, t)
            ):
                continue
            result[i] = dict(r, start=t, v11='restart_reception', edits=[*r['edits'], 'restart_reception'])
            break
    return result
