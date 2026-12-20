"""Offline tactical episodes. All times are source-video seconds, all distances metres."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import hypot

import polars as pl

from aifootball.analytics.continuity import confirmed, join_fragments, overlaps, stable_control


@dataclass
class Episode:
    period: int
    side: str
    start: float
    end: float
    evidence: list = field(default_factory=list)
    controls: int = 0
    boundary: str = 'gap'


def recover(samples, events, period, spans, replays, side_map, fps):
    start, end = spans['span']
    stops = spans['stops']
    # A stoppage is a CV estimate. Short estimates can occur during live play.
    hard = [*replays, *[(a, b) for a, b in stops if b - a >= 3]]
    anchors = []
    for run in stable_control(samples):
        a, b = run[0]['ts'], run[-1]['ts']
        if not confirmed(run, fps):
            continue
        if overlaps(a, b, replays) or any(x <= a and b < y for x, y in stops):
            continue
        anchors.append((a, b, side_map[run[0]['team']], None))
    for e in events:
        a, b = max(start, e['start_ms'] / 1000), min(end, e['end_ms'] / 1000)
        if (
            b < a
            or a >= end
            or overlaps(a, b, replays)
            or e['kind'] not in {'pass', 'carry', 'recovery', 'turnover', 'shot', 'pickup', 'interception'}
        ):
            continue
        if not any(x <= a and b < y for x, y in hard):
            anchors.append((a, b, e['side'], e))
    episodes = []
    for a, b, side, event in sorted(anchors, key=lambda v: (v[0], v[3] is None)):
        prev = episodes[-1] if episodes else None
        if prev and side != prev.side and a < prev.end:
            # Ball in transit is not a second simultaneous possession.
            prev.end = max(prev.start, a)
        if prev:
            stop = any(prev.end <= y and a >= x and min(a, y) - max(prev.end, x) >= 1.0 for x, y in hard)
            if overlaps(prev.end, a, replays) or stop:
                prev.boundary = 'stop'
            elif a - prev.end > 3:
                prev.boundary = 'gap'
            elif prev.side != side:
                prev.boundary = 'opponent'
            else:
                prev.end = max(prev.end, b)
                if event:
                    prev.evidence.append(event)
                else:
                    prev.controls += 1
                continue
        episodes.append(Episode(period, side, a, b, [event] if event else [], int(event is None)))
    if episodes and end - episodes[-1].end <= 1:
        episodes[-1].boundary = 'period'
    return [
        p
        for p in episodes
        if p.end - p.start >= 0.3 and (p.controls or any(e['kind'] in {'pass', 'carry', 'shot'} for e in p.evidence))
    ]


def sustained(times, minimum=0.16, gap=0.12):
    first = last = None
    for t in times:
        if last is None or t - last > gap + 1e-6:
            first = t
        elif t - first >= minimum - 1e-6:
            return first
        last = t
    return None


def pressure(frames, side, side_map, forward, length):
    """Two high defenders plus active closing velocity towards the carrier."""
    high = []
    active = []
    visible = 0
    for ball, players in frames:
        if ball['interpolated'] or not ball['team'] or side_map[ball['team']] != side:
            continue
        owner = players.get(ball['track_id'])
        if not owner or forward(owner[2]) >= length / 2 or forward(ball['x_m']) >= length / 2:
            continue
        defenders = [v for v in players.values() if v[0] == 'player' and v[1] and side_map[v[1]] != side]
        if len(defenders) < 2:
            continue
        visible += 1
        block = [v for v in defenders if forward(v[2]) < length / 2]
        if len(block) < 2:
            continue
        high.append(ball['ts'])
        for _, _, x, y, vx, vy in block:
            dx, dy = owner[2] - x, owner[3] - y
            d = hypot(dx, dy)
            if 0 < d <= 3.0 and vx is not None and vy is not None and (dx * vx + dy * vy) / d >= 0.8:
                active.append(ball['ts'])
                break
    return sustained(active), sustained(high), visible


def keeper_support(frames, side, side_map, forward, length):
    """Follow a goalkeeper track from its own half, including support off the ball."""
    own = {}
    near_line = {}
    contacts = {}
    advanced = {}
    for ball, players in frames:
        t = ball['ts']
        for track, (role, team, x, *_) in players.items():
            if role != 'goalkeeper' or not team or side_map[team] != side:
                continue
            # The camera may first pick up the runner on the line. In that case
            # also require the original team label and a forward run of >=1.5 m.
            if forward(x) <= length / 2 + 0.3:
                near_line[track] = (t, forward(x))
            if forward(x) < length * 0.45:
                own[track] = t
            if (
                not ball['interpolated']
                and track == ball['track_id']
                and ball['team']
                and side_map[ball['team']] == side
                and forward(x) < length / 2
            ):
                contacts.setdefault(track, t)
            last, x0 = near_line.get(track, (-100, 0))
            started_near = t - last <= 3 and forward(x) - x0 >= 1.5
            if forward(x) > length / 2 + 0.3 and (t - own.get(track, float('-inf')) <= 8 or started_near):
                advanced.setdefault(track, []).append(t)
    runs = [(t, k) for k, times in advanced.items() if (t := sustained(times, 0.3, 0.17)) is not None]
    return min(runs, default=(None, None)), min(contacts.values(), default=None)


def decision(p, press, forward, length):
    """Count the next completed pass in the opposing half or an immediate shot."""
    if press is None:
        return None, None
    route = 'unknown'
    crossed = False
    passes = 0
    loss = False
    reset = False
    for e in sorted(p.evidence, key=lambda v: v['start_ms']):
        if e['end_ms'] / 1000 < press or e['end_ms'] / 1000 > p.end + 0.001:
            continue
        if e['kind'] == 'turnover':
            loss = True
        if e['kind'] == 'shot':
            return 'shot', route
        if e['kind'] not in ('pass', 'carry') or not e['start_xy'] or not e['end_xy']:
            continue
        a, b = forward(e['start_xy'][0]), forward(e['end_xy'][0])
        if not (0 <= a <= length and 0 <= b <= length):
            continue
        if e['kind'] == 'pass' and e['success'] and min(a, b) >= length / 2 and e['start_ms'] / 1000 >= press:
            return 'settled', route
        if a < length / 2 <= b and not crossed:
            if e['kind'] == 'carry':
                route = 'carry'
            elif a < length / 4 or b >= 3 * length / 4:
                route = 'long_pass'
            else:
                route = 'combination' if passes else 'pass'
            crossed = bool(e['success'])
        if e['kind'] == 'pass' and e['success']:
            passes += 1
            if b < length / 2 and a - b > 2:
                reset = True
    if loss or p.boundary == 'opponent':
        return 'lost', route
    if reset or p.boundary in ('stop', 'period'):
        return 'reset', route
    return 'unknown', route


def analyze(
    state,
    control,
    meta,
    side_map,
    rows,
    *,
    refine=False,
    rebuild=False,
    live=False,
    duels=False,
    gap_estimates=None,
    crowded=False,
    releases=False,
    restarts=False,
    camera=None,
    contests=False,
    boundaries=False,
    tracks=None,
):
    """One result per possession, no references to video annotations or protocol."""
    contests = contests or boundaries
    if contests and camera is None:
        raise ValueError('Contests require camera detections')
    restarts = restarts or camera is not None
    releases = releases or restarts
    crowded = crowded or releases
    if crowded:
        from aifootball.analytics.duel_control import resolve, shirt_hints

        hints = shirt_hints(tracks, side_map)
    duels = duels or crowded
    live = live or duels
    rebuild = rebuild or live
    length = meta['length']
    events = [e for e in rows if not e.get('skip') and not e.get('excluded')]
    out = []
    offset = 0
    for number, period in enumerate(meta['periods'], 1):
        actions = [e for e in events if e['period'] == number]
        directions = {side: {e['direction'] for e in actions if e['side'] == side} for side in ('home', 'away')}
        if (
            set(side_map.values()) != {'home', 'away'}
            or any(len(v) != 1 for v in directions.values())
            or directions['home'] | directions['away'] != {'left', 'right'}
            or any(side_map[e['team']] != e['side'] for e in actions)
        ):
            raise ValueError(f'Inconsistent attack directions or team mapping in period {number}')
        balls = control.filter(pl.col('period') == number).sort('ts')
        samples = balls.to_dicts()
        times = balls['ts'].to_list()
        positions = {}
        players = state.filter(~pl.col('interpolated')).join(balls.select('frame_id'), on='frame_id', how='semi')
        for frame, track, *values in players.select(
            'frame_id', 'track_id', 'role', 'team', 'x_m', 'y_m', 'vx', 'vy'
        ).iter_rows():
            positions.setdefault(frame, {})[track] = values
        original = recover(samples, actions, number, period, meta['replays'], side_map, meta['fps'])
        if refine or rebuild:
            groups = join_fragments(original, samples, meta, period, side_map, actions)
        else:
            groups = [(p, [i], []) for i, p in enumerate(original)]
        if rebuild:
            from aifootball.analytics.possession import refine_possessions

            sequences = refine_possessions(groups, samples, meta, number, period, side_map, actions, state)
            groups = [(s.episode, s.sources, s.deflections) for s in sequences]
        items = []
        for index, (p, sources, deflections) in enumerate(groups):
            tags = dict(id=f'{number}-{offset + sources[0] + 1:04d}')
            if rebuild:
                tags.update(edits=sequences[index].edits, contact_reason=sequences[index].reason)
            if refine or rebuild:
                tags.update(
                    sources=[f'{number}-{offset + j + 1:04d}' for j in sources],
                    deflections=[f'{number}-{offset + j + 1:04d}' for j in deflections],
                )
            items.append((p, tags))
        if live:
            items = live_items(items, samples, meta, number, period, side_map, actions, state)
        if duels:
            from aifootball.analytics.ball_gaps import fill_gaps
            from aifootball.analytics.transitions import transitions

            gaps = fill_gaps(samples, state, meta, period, side_map) if gap_estimates is None else gap_estimates[number]
            items = list(items)
            candidates = duel_candidates(items)
            changes = transitions(candidates, samples, meta, period, side_map, actions, state, gaps)
            items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v5')
            if crowded:
                items = list(items)
                candidates = duel_candidates(items)
                changes = resolve(candidates, samples, meta, period, side_map, actions, state, hints)
                items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v6')
                if releases:
                    from aifootball.analytics.release_play import refine_releases

                    items = list(items)
                    changes = refine_releases(
                        duel_candidates(items), samples, meta, number, period, side_map, actions, state
                    )
                    items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v7')
                    if restarts:
                        from aifootball.analytics.restarts import refine_restarts

                        items = list(items)
                        changes = refine_restarts(
                            duel_candidates(items), samples, meta, number, period, side_map, actions
                        )
                        items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v8')
        if camera is not None:
            from aifootball.analytics.camera_play import refine_camera

            items = list(items)
            changes = refine_camera(
                duel_candidates(items), samples, meta, number, period, side_map, actions, *camera, hints
            )
            items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v9')
            if contests:
                from aifootball.analytics.contest_play import refine_contests

                items = list(items)
                changes = refine_contests(
                    duel_candidates(items), samples, meta, number, period, side_map, actions, state, camera[0]
                )
                items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v10')
                if boundaries:
                    from aifootball.analytics.play_boundaries import refine_boundaries

                    items = list(items)
                    changes = refine_boundaries(
                        duel_candidates(items),
                        samples,
                        meta,
                        number,
                        period,
                        side_map,
                        actions,
                        state,
                        camera[0],
                        tracks,
                        camera[1],
                    )
                    items = revised_items(items, changes, samples, meta, number, side_map, actions, 'v11')
        for p, tags in items:
            frames = [
                (b, positions.get(b['frame_id'], {}))
                for b in samples[bisect_left(times, p.start) : bisect_right(times, p.end)]
            ]
            right = directions[p.side] == {'right'}
            forward = lambda x, right=right: x if right else length - x
            press, block, visible = pressure(frames, p.side, side_map, forward, length)
            result, route = decision(p, press, forward, length)
            (keeper, track), outlet = keeper_support(frames, p.side, side_map, forward, length)
            if keeper is not None and not any(
                not b['interpolated'] and b['team'] and side_map[b['team']] == p.side and abs(b['ts'] - keeper) <= 1.5
                for b, _ in frames
            ):
                keeper = track = None
            out.append(
                dict(
                    **tags,
                    side=p.side,
                    period=number,
                    start=p.start,
                    end=p.end,
                    press=press,
                    result=result,
                    route=route,
                    keeper=keeper,
                    keeper_track=track,
                    keeper_own=outlet,
                    high_block=block,
                    observed_frames=visible,
                    control_runs=p.controls,
                    boundary=p.boundary,
                    short_fragment=p.end - p.start < 2,
                    actions=[e['id'] for e in p.evidence],
                )
            )
        offset += len(original)
    return out


def duel_candidates(items):
    return [
        dict(
            **tags,
            start=p.start,
            end=p.end,
            side=p.side,
            boundary=p.boundary,
            period=p.period,
            actions=[e['id'] for e in p.evidence],
        )
        for p, tags in items
    ]


def live_items(items, samples, meta, number, period, side_map, actions, state):
    """Rebuild the evidence before computing pressure and keeper support on revised windows."""
    from aifootball.analytics.live_play import adjust

    rows = [
        dict(**tags, start=p.start, end=p.end, side=p.side, boundary=p.boundary, period=p.period) for p, tags in items
    ]
    changes = adjust(rows, samples, meta, number, period, side_map, actions, state)
    return revised_items(items, changes, samples, meta, number, side_map, actions, 'v4')


def revised_items(items, changes, samples, meta, number, side_map, actions, version):
    by_id = {tags['id']: p for p, tags in items}
    times = [r['ts'] for r in samples]
    for row in changes:
        inherited = row.pop('actions', None)
        a, b, side = row.pop('start'), row.pop('end'), row.pop('side')
        boundary = row.pop('boundary')
        row.pop('period')
        if not row.get(version):
            yield by_id[row['id']], row
            continue
        if version in ('v10', 'v11'):
            # Don't reintroduce discarded actions during the extension. Keep
            # terminal shots from either parent, including one at exactly b.
            allowed = set(inherited)
            evidence = [
                e
                for e in actions
                if e['id'] in allowed and e['side'] == side and a - 0.0005 <= e['start_ms'] / 1000 <= b + 0.0005
            ]
        else:
            evidence = [e for e in actions if e['side'] == side and a <= e['start_ms'] / 1000 < b]
        clip = samples[bisect_left(times, a) : bisect_right(times, b)]
        controls = sum(confirmed(r, meta['fps']) and side_map[r[0]['team']] == side for r in stable_control(clip))
        yield Episode(number, side, a, b, evidence, controls, boundary), row
