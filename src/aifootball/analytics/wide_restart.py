"""Estimate a kick-in during a fast pan from an unassigned taker and subsequent reception."""

from math import dist, isfinite

import polars as pl

from aifootball.analytics.camera_play import Stream, image_distance
from aifootball.analytics.continuity import distance, overlaps
from aifootball.analytics.duel_control import LAB


def candidates(tracks, side_map, period):
    """Use a short, consistent colour vote, without reassigning the track or its role."""
    if tracks is None or 'x1' not in tracks.columns:
        return
    visible = tracks.drop_nulls(LAB)
    players = visible.filter((pl.col('role') == 'player') & pl.col('team').is_in(list(side_map)))
    centres = {side_map[k]: xyz for k, *xyz in players.group_by('team').agg(pl.col(LAB).median()).iter_rows()}
    if len(centres) != 2 or dist(*centres.values()) < 55:
        return
    missing = visible.filter(
        pl.col('ts').is_between(*period['span'])
        & pl.col('team').is_null()
        & pl.col('role').is_in(['unknown', 'referee'])
    )
    for person in missing.sort('ts').partition_by('track_id'):
        if person.height < 7:
            continue
        color = person.select(LAB).median().row(0)
        (err, side), (other, _) = sorted((dist(x, color), s) for s, x in centres.items())
        if err > 34 or other - err < 38:
            continue
        strong = [r for r in person.to_dicts() if dist([r[k] for k in LAB], centres[side]) < 42]
        if len(strong) >= 7:
            yield side, strong


def release(ball, person, width):
    """Find a set ball at the line and a boot moving towards it."""
    near = []
    for player in person:
        x = (player['x1'] + player['x2']) / 2
        y = player['y2']
        height = max(60, min(320, y - player['y1']))
        for q in ball.window(player['ts'], player['ts']):
            if not -0.65 < min(q['y_m'], width - q['y_m']) < 1.1 or q['conf'] < 0.16:
                continue
            if abs(q['u'] - x) < 0.6 * height and abs(q['v'] - y) < 0.28 * height:
                near.append(q)
    if not near:
        return
    q = near[-1]
    still = [
        x for x in ball.window(q['ts'] - 0.6, q['ts'] - 0.12) if image_distance(x, q) < 40 and distance(x, q) < 0.55
    ]
    if not still or any(distance(q, x) < 0.5 for x in ball.window(q['ts'] + 0.01, q['ts'] + 0.38)):
        return
    if len(still) < 3 and not (q['v'] > 1000 and still[0]['ts'] < q['ts'] - 0.25):
        return
    return q


def receive(path, ball, right, side, launch, claim):
    """Resolve the end from a measured receiver or a tackle after a team-mate's reception."""
    t = launch['ts']
    a = right['start']
    u = claim['start_ms'] / 1000
    frames = ball.window(t + 0.25, min(right['end'], u + 0.18))
    touches = [
        x
        for x in frames
        if path.side(x) == right['side']
        and x['track_id'] == claim['track_id']
        and x['dist'] is not None
        and x['dist'] < 0.48
        and path.edge(x) > 0
    ]
    if len({x['ts'] for x in touches}) < 2:
        return
    first = touches[0]
    if first['ts'] < t + 0.6:
        return
    if abs(u - a) < 0.15 and abs(first['ts'] - a) < 0.6:
        own = [
            q
            for q in frames
            if path.side(q) == side
            and q['dist'] is not None
            and q['dist'] < 0.45
            and t + 0.3 < q['ts'] < first['ts']
            and distance(q, launch) > 6
        ]
        if len({q['ts'] for q in own}) >= 2:
            return a
    if not a + 0.45 < u < right['end'] - 0.2 or not a + 0.3 < first['ts'] <= u:
        return
    # Long airborne pass. Ignore a stationary second detection during the pan
    # only if the moving ball can be followed to the subsequent ball carrier.
    arrival = [
        x
        for x in frames
        if a <= x['ts'] < first['ts']
        and x['conf'] > 0.4
        and image_distance(x, first) < 520
        and 0 < path.edge(x)
        and abs(x['u'] - first['u']) > 65
    ]
    if len(arrival) < 7 or distance(arrival[0], arrival[-1]) < 6 or distance(arrival[-1], first) > 3:
        return
    if any(x['team'] for x in path.window(a, first['ts'] - 0.01)):
        return
    return first['ts']


def adjust_wide(rows, path, ball, actions, period, tracks, camera, number):
    if tracks is None or camera is None:
        return rows
    cam = Stream(camera, period['span'])
    result = list(rows)
    for side, person in candidates(tracks, path.side_map, period):
        launch = release(ball, person, path.meta['width'])
        if not launch:
            continue
        t = launch['ts']
        if not any(x < t - 1.6 and abs(y - t) < 1 for x, y in period['stops']):
            continue
        i = next((i for i, r in enumerate(result) if r['end'] > t), None)
        if i is None:
            continue
        right = result[i]
        a = right['start']
        if not t + 0.45 < a < t + 2.7 or right['side'] == side or right['contact_reason'] or right.get('v11'):
            continue
        claims = sorted(
            (e for e in actions if t <= e['start_ms'] / 1000 < min(right['end'], t + 2.9)), key=lambda x: x['start_ms']
        )
        if not claims:
            continue
        claim = claims[0]
        u = claim['start_ms'] / 1000
        if not (
            claim['kind'] in ('carry', 'recovery', 'interception')
            and claim['side'] == right['side']
            and claim.get('track_id')
        ):
            continue
        if overlaps(t - 0.35, u, path.meta['replays']) or any(t < x < u for x, y in period['stops']):
            continue
        view = cam.window(t - 0.2, u)
        if (
            not view
            or not all(p['view_x'] is not None and isfinite(p['view_x']) for p in (view[0], view[-1]))
            or abs(view[-1]['view_x'] - view[0]['view_x']) < 5
        ):
            continue
        end = receive(path, ball, right, side, launch, claim)
        if end is None:
            continue
        if end != a:
            result[i] = dict(right, start=end, v11='touchline_return', edits=[*right['edits'], 'touchline_return'])
        key = f'{number}-wide-{round(t * 1000)}'
        result.insert(
            i,
            dict(
                id=key,
                period=number,
                side=side,
                start=t,
                end=end,
                actions=[],
                boundary='opponent',
                sources=[key],
                deflections=[],
                contact_reason='',
                inferred=True,
                v11='kick_in',
                edits=['kick_in'],
            ),
        )
    return result
