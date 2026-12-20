"""Refine inferred stoppages using direct observations of the ball and team control."""

from bisect import bisect_left
from collections import Counter

import polars as pl

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.possession import BallPath


def travel(path, anchor, limit, reverse=False):
    """Trace the flight on one side of a controlled touch, without bridging a cut."""
    a = anchor['ts']
    side = path.side(anchor)
    rows = path.window(limit, a)[::-1] if reverse else path.window(a, limit)
    last = anchor
    end = anchor
    rival = 0
    for r in rows:
        dt = abs(r['ts'] - last['ts'])
        if dt > 0.65 or distance(r, last) > dt * 25 + 0.9 or path.edge(r) < -0.35:
            break
        if path.side(r) not in (side, None):
            rival += 1
            if rival >= 3:
                break
        else:
            rival = 0
            if distance(anchor, r) > 1 or path.side(r) == side:
                end = r
        last = r
    return end


def tempo(state, period):
    field = state.filter(pl.col('role') == 'player', ~pl.col('interpolated'), pl.col('ts').is_between(*period['span']))
    speeds = field.group_by((pl.col('ts') * 2).floor().cast(pl.Int32).alias('half')).agg(
        pl.col('speed').quantile(0.8).alias('fast')
    )
    return {i: v for i, v in speeds.iter_rows() if v is not None}


def pause_candidates(episodes, samples, meta, period, side_map, actions, state):
    path = BallPath(samples, meta, side_map)
    speed = tempo(state, period)
    active = [e for e in episodes if not e['contact_reason']]
    ends = [e['end'] for e in active]
    groups = []
    for run in stable_control(path.rows):
        if not confirmed(run, meta['fps']):
            continue
        side = path.side(run[0])
        a, b = run[0]['ts'], run[-1]['ts']
        i = bisect_left(ends, a)
        if i < len(active) and active[i]['start'] <= b:
            continue
        if not side or not overlaps(a - 0.5, b + 0.5, period['stops']) or overlaps(a, b, meta['replays']):
            continue
        if min(map(path.edge, run)) < -0.4:
            continue
        if groups and groups[-1][0:2] == (i, side):
            prev = groups[-1][2][-1][-1]
            if (
                a - prev['ts'] <= 2.5
                and not overlaps(prev['ts'], a, meta['replays'])
                and not any(path.side(r) not in (None, side) or path.edge(r) < -0.4 for r in path.window(prev['ts'], a))
            ):
                groups[-1][2].append(run)
                continue
        groups.append((i, side, [run]))
    for i, side, runs in groups:
        left = active[i - 1] if i else None
        right = active[i] if i < len(active) else None
        lo = left['end'] if left else period['span'][0]
        hi = right['start'] if right else period['span'][1]
        first, last = runs[0][0], runs[-1][-1]
        a, b = first['ts'], last['ts']
        start = travel(path, first, max(lo, a - 2.6), True)
        finish = travel(path, last, min(hi, b + 2.6))
        x, y = start['ts'], finish['ts']
        if overlaps(x, y, meta['replays']):
            continue
        before = distance(first, start)
        after = distance(last, finish)
        dribble = max(distance(r[0], r[-1]) for r in runs)
        width = max(distance(first, q) for r in runs for q in (r[0], r[-1]))
        shot = any(e['kind'] == 'shot' and e['side'] == side and x <= e['start_ms'] / 1000 <= y + 0.6 for e in actions)
        near_line = path.edge(start) < 1.4
        inbound = near_line and before >= 3 and path.edge(first) >= path.edge(start) + 1
        opts = []
        if left and left['side'] == side and left['boundary'] != 'opponent':
            opts.append((x - lo, lo, x, left))
        if right and right['side'] == side:
            opts.append((hi - y, y, hi, right))
        source = None
        if opts:
            gap, u, t, e = min(opts, key=lambda r: r[0])
            bridge = path.window(u, t)
            if (
                gap <= 2.5
                and not overlaps(u, t, meta['replays'])
                and not any(path.edge(r) < -0.35 for r in bridge)
                and sum(path.side(r) not in (None, side) for r in bridge) < 3
                and not any(
                    z['kind'] in ('shot', 'interception', 'save', 'turnover', 'pickup')
                    and u <= z['start_ms'] / 1000 < t
                    for z in actions
                )
            ):
                source = e['id']
        same = right and right['id'] == source
        length = hi - x if same else (y - lo if source else y - x)
        floor = round(
            sum(speed.get(j, 0) for j in range(int(x * 2), int(y * 2) + 1)) / (int(y * 2) - int(x * 2) + 1), 1
        )
        observed = path.window(x, y)
        missing = max((v['ts'] - u['ts'] for u, v in zip(observed, observed[1:])), default=0)
        move = before + after + width
        method = 'inbound' if inbound else 'live'
        if source:
            if any(z['kind'] == 'save' and x <= z['start_ms'] / 1000 <= y for z in actions):
                continue
            if not same and path.edge(finish) < 0.3:
                continue
            if same and right['end'] - right['start'] > 10 and dribble < 0.75 and not inbound:
                continue
            if (
                length > 4.25
                or floor < 1.2
                or missing > 0.95
                or move < 4
                or y - x < 1.2
                or max(before, after) < 3
                or not (same or not near_line and after >= 3)
            ):
                continue
            if gap > 1.5 and near_line:
                continue
            reason = 'adjacent_play'
        elif (
            ((move >= 9 and before >= 4 and after >= 4 and dribble >= 0.4) or (shot and move >= 6 and dribble >= 0.7))
            and floor >= 1.8
            and y - x >= 2.4
            and missing < 0.9
            and (not near_line or inbound or shot)
        ):
            reason = 'pass_and_control'
        elif (
            len(runs) >= 2
            and width >= 3
            and dribble >= 1.2
            and floor >= 1.8
            and max(before, after) >= 3
            and missing < 0.9
            and y - x >= 2.5
        ):
            reason = 'repeated_control'
        elif near_line and len(runs) >= 2 and width >= 4 and shot and dribble > 1.5 and floor >= 2:
            reason = 'restart_shot'
        else:
            continue
        if not source and y - x >= 5:
            # Slow preparation before a kick: retain the departure, not the setup.
            for part in runs:
                for q in reversed(part):
                    t = q['ts']
                    seen = path.window(t - 0.45, t)
                    if len(seen) >= 5 and seen[0]['ts'] <= t - 0.35 and max(distance(q, z) for z in seen) < 0.28:
                        x = max(x, t)
                        method = 'restart'
                        reason = 'static_release'
                        break
            if len(runs) > 1 and x > start['ts'] and x < runs[-1][0]['ts'] and runs[-1][0]['ts'] - x >= 1.5:
                x = runs[-1][0]['ts']
            if y - x < 1:
                continue
        if not source:
            # Follow an immediately subsequent same-side shot, but never a loose rebound.
            for e in actions:
                t = e['start_ms'] / 1000
                if e['kind'] == 'shot' and e['side'] == side and y < t <= min(hi, y + 2.5):
                    obs = path.window(y, t)
                    if (
                        sum(path.side(r) not in (None, side) for r in obs) < 3
                        and len(obs) >= 5
                        and not overlaps(y, t, meta['replays'])
                    ):
                        y = t
                        break
        # A slow roll from the goal mouth is frequently just retrieval.
        if (
            not source
            and not shot
            and min(start['x_m'], meta['length'] - start['x_m']) < 2
            and abs(start['y_m'] - meta['width'] / 2) < 2.5
        ):
            if after / max(0.01, finish['ts'] - b) < 4 or width < 1:
                continue
        if not source and distance(start, finish) < 0.7 and path.edge(start) < 0 and path.edge(finish) < 0:
            # One recurring, unowned point outside the pitch before and after the
            # control is not evidence for two passes.
            if len(runs) < 2:
                continue
            # With no direct flight, require a preceding same-side moving run
            # linked to this sequence, rather than attributing the static point.
            history = path.window(max(x - 2, lo), a)
            prior = [
                r
                for r in stable_control(history)
                if confirmed(r, meta['fps']) and path.side(r[0]) == side and distance(r[0], r[-1]) >= 1.2
            ]
            if not prior or any(path.side(r) not in (side, None) for r in history if r['ts'] >= prior[-1][0]['ts']):
                continue
            x, y = prior[-1][0]['ts'], b
            method = 'live'
        yield dict(side=side, start=x, end=y, source=source, method=method, reason=reason)


def line_releases(path, period):
    """Last stationary observation, followed by an inbound ball at playing speed."""
    stationary = []
    for r in path.rows:
        t = r['ts']
        if path.edge(r) > 1.35 or path.edge(r) < -0.45 or not overlaps(t - 0.35, t + 0.35, period['stops']):
            stationary = []
            continue
        if stationary and (distance(stationary[0], r) > 0.38 or t - stationary[-1]['ts'] > 0.45):
            stationary = []
        stationary.append(r)
        if len(stationary) < 4 or t - stationary[0]['ts'] < 0.45:
            continue
        obs = path.window(t + 0.001, t + 1.6)
        if not obs or overlaps(t, obs[-1]['ts'], path.meta['replays']):
            continue
        if distance(r, obs[0]) < 0.17:
            continue
        last = r
        seen = []
        for q in obs:
            dt = q['ts'] - last['ts']
            if dt > 0.65 or distance(q, last) > 27 * dt + 0.8 or path.edge(q) < -0.35:
                break
            seen.append(q)
            last = q
        if len(seen) < 5 or max(distance(r, q) for q in seen) < 3.0 or max(path.edge(q) for q in seen) < 1.25:
            continue
        owners = Counter(path.side(q) for q in stationary if q['ts'] >= t - 0.5 and path.side(q))
        receiving = Counter(path.side(q) for q in seen if path.side(q))
        side = owners.most_common(1)[0][0] if owners else (receiving.most_common(1)[0][0] if receiving else None)
        if not side:
            continue
        yield stationary[0]['ts'], t, side, owners[side], receiving[side], seen[-1]['ts']
        stationary = []


def restart_candidates(active, path, releases, period, actions):
    for ready, t, side, sender, receiver, until in releases:
        origin = path.window(t, t)[0]
        if any(0 < other - t < 1 for _, other, *_ in releases):
            continue
        if not sender and t - ready > 2.5:
            continue
        if path.edge(origin) < -0.2 and receiver < 15:
            continue
        flight = path.window(t + 0.001, until)
        if flight and flight[0]['ts'] - t > 0.55:
            continue
        if abs(origin['y_m'] - path.meta['width'] / 2) < 2.5:
            continue
        if sender < 5 and (receiver < 3 or min(origin['x_m'], path.meta['length'] - origin['x_m']) < 2):
            continue
        if distance(origin, path.window(until, until)[0]) < 2:
            continue
        # The same player can shield a stationary ball, then dribble up the line.
        if (
            receiver
            and origin['track_id'] is not None
            and all(q['track_id'] == origin['track_id'] for q in flight if path.side(q))
        ):
            continue
        # Apply the last kick, not the preceding wait at the sideline.
        right = next((e for e in active if e['end'] > t), None)
        if right and right['start'] <= t + 2.6 and right['side'] == side:
            a = right['start']
            if not sender and receiver < 15 and a - t < 1:
                continue
            if (
                a < ready - 0.3
                or right['end'] - t < 1
                or (t - a < 0.6 and a - t < 0.25)
                or (a > t and (receiver < 4 or a > until + 1.1))
            ):
                continue
            if any(
                z['kind'] in ('shot', 'interception', 'recovery', 'turnover', 'save')
                and min(a, t) <= z['start_ms'] / 1000 < max(a, t)
                for z in actions
            ):
                continue
            yield dict(
                start=t, end=right['end'], side=side, source=right['id'], method='restart', reason='release_time'
            )
            continue
        limit = min(period['span'][1], right['start'] if right else period['span'][1], t + 4.5)
        if limit - t < 0.65:
            continue
        motion = path.window(t, limit)
        observed = []
        for r in motion:
            if observed and (
                r['ts'] - observed[-1]['ts'] > 0.65
                or distance(r, observed[-1]) > 27 * (r['ts'] - observed[-1]['ts']) + 0.8
                or path.edge(r) < -0.35
            ):
                break
            observed.append(r)
        touches = [r for r in observed if path.side(r) == side and r['ts'] >= t + 0.25]
        shot = next(
            (
                z['start_ms'] / 1000
                for z in actions
                if z['side'] == side and z['kind'] == 'shot' and t - 0.2 <= z['start_ms'] / 1000 <= min(t + 2, limit)
            ),
            None,
        )
        if not shot and (len(touches) < 3 or touches[-1]['ts'] - t < 0.65):
            continue
        if sender < 5 and len(touches) < 5 and (not touches or ready > t - 0.6):
            continue
        end = observed[-1]['ts']
        for run in stable_control(observed):
            if path.side(run[0]) != side and confirmed(run, path.meta['fps']):
                end = run[0]['ts']
                break
        if shot:
            end = min(end, shot + 1.25)
        if end - t < 0.75 or overlaps(t, end, path.meta['replays']):
            continue
        if (
            right
            and right['side'] == side
            and 0 <= right['start'] - end <= 0.6
            and not shot
            and not overlaps(end, right['start'], path.meta['replays'])
        ):
            yield dict(
                start=t, end=right['end'], side=side, source=right['id'], method='restart', reason='release_chain'
            )
        elif not right or right['side'] != side or right['start'] - end > 1.5:
            # A quick one-two at the line can make the return pass appear to
            # be the kick. Look for an earlier short pass by another player.
            history = path.window(t - 1.6, t)
            short_pass = [
                r
                for r in stable_control(history)
                if confirmed(r, path.meta['fps'])
                and path.side(r[0]) == side
                and r[0]['track_id'] != origin['track_id']
                and distance(r[0], r[-1]) >= 1.1
                and min(map(path.edge, r)) <= 0.65
            ]
            if short_pass and not any(path.side(r) not in (None, side) for r in history):
                t = short_pass[-1][0]['ts']
            yield dict(start=t, end=end, side=side, source=None, method='restart', reason='release_receive')


def adjust(episodes, samples, meta, number, period, side_map, actions, state):
    """Apply higher-confidence pause repairs first. Keep unresolved contacts separate."""
    from aifootball.analytics.short_control import recover_short

    short = recover_short(episodes, samples, meta, number, period, side_map, actions, state)
    path = BallPath(samples, meta, side_map)
    primary = {e['id']: e.copy() for e in episodes if not e['contact_reason']}
    held = {e['id']: e for e in episodes if e['contact_reason']}
    known = list(primary.values())
    releases = list(line_releases(path, period))
    starts = list(restart_candidates(known, path, releases, period, actions))
    signals = list(pause_candidates(episodes, samples, meta, period, side_map, actions, state))
    for c in [*signals, *starts, *short, *delayed_holds(known, path, state, period, actions)]:
        key = c.get('source')
        parent = primary.get(key)
        a, b = c['start'], c['end']
        side = c['side']
        if c['method'] == 'regain' and overlaps(a, b, period['stops']):
            obs = path.window(a - 1.1, a)
            if (
                len(obs) >= 4
                and path.edge(obs[0]) < 0.9
                and distance(obs[0], obs[-1]) >= 3
                and path.edge(obs[-1]) - path.edge(obs[0]) > 2
                and a - obs[0]['ts'] > 0.3
                and not path.window(obs[0]['ts'] - 0.5, obs[0]['ts'] - 0.001)
            ):
                a = obs[0]['ts']
                c = dict(c, method='inbound', reason='restart_reception')
        if c['reason'] == 'release_receive':
            # A passing lane across an opponent can be mistaken for an interception.
            # Only bridge a fast, uninterrupted flight directly into a known reception.
            nxt = next((z for z in known if z['start'] >= b), None)
            if nxt and nxt.get('reason') == 'adjacent_play' and nxt['side'] == side and 0 < nxt['start'] - b <= 0.8:
                until = nxt['start']
                flight = path.window(b, until)
                if (
                    len(flight) >= 5
                    and distance(flight[0], flight[-1]) > 7 * (until - b)
                    and all(
                        v['ts'] - u['ts'] < 0.18 and distance(u, v) < 0.9 + 22 * (v['ts'] - u['ts'])
                        for u, v in zip(flight, flight[1:])
                    )
                    and not any(b <= z['start_ms'] / 1000 <= until for z in actions)
                ):
                    parent = nxt
                    key = parent['id']
                    c = dict(c, reason='release_chain')
        if c['method'] == 'regain' and (
            b - a < 0.5 or c['reason'] == 'opponent_to_carry' or any(x <= a < y for x, y in period['stops'])
        ):
            # Coupled movement is credible, but the preceding change of team
            # remains uncertain. Preserve it for review outside the main count.
            c = dict(c, provisional=True)
        estimated = None
        if not parent and not c.get('provisional') and (c['method'] == 'regain' or c['reason'] == 'release_receive'):
            limit = min((z['start'] for z in primary.values() if z['start'] >= b), default=period['span'][1])
            until = carry_after_jump(path, state, actions, side, b, min(b + 2.5, limit))
            if until > b:
                estimated = b
                b = until
        if c['method'] == 'save':
            b = keeper_release(c, path, state, period, actions)
            if b > c['end']:
                estimated = c['end']
        if c['method'] in ('inbound', 'live'):
            for ready, t, s, sender, receiver, _ in releases:
                if s == side and a <= t <= b - 0.8 and ready >= a - 0.7 and sender >= 5:
                    a = t
                    c = dict(c, method='restart', reason='release_to_play')
        if parent:
            if side != parent['side']:
                continue
            if c['reason'] == 'release_time':
                if parent.get('v4') and a < parent['start']:
                    continue
                b = parent['end']
            else:
                a = min(parent['start'], a)
                b = max(parent['end'], b)
            if (a, b) == (parent['start'], parent['end']):
                continue
        if (
            c['method'] == 'restart'
            and c['reason'] == 'release_time'
            and any(abs(r['ts'] - a) < 0.3 and path.side(r) not in (side, None) for r in path.window(a - 0.3, a))
        ):
            continue
        if a < period['span'][0] or b > period['span'][1] or b - a < 0.3 or overlaps(a, b, meta['replays']):
            continue
        if any(z['id'] != key and z['start'] < b and z['end'] > a for z in primary.values()):
            continue
        if key and key not in primary and key not in held:
            continue
        if key in held and any(
            z['id'] != key and z['start'] < held[key]['end'] and z['end'] > held[key]['start'] for z in primary.values()
        ):
            continue
        if any(
            z['start'] < b and z['end'] > a and (z['side'] != side or z['contact_reason'] == 'keeper_conflict')
            for z in held.values()
        ):
            continue
        if not parent:
            key = key or f'{number}-play-{round(a * 1000)}'
            parent = dict(
                id=key,
                period=number,
                side=side,
                sources=held.get(key, {}).get('sources', [key]),
                deflections=[],
                edits=[],
                contact_reason='',
                boundary='gap',
            )
            if c.get('provisional'):
                parent['contact_reason'] = 'uncertain_regain'
            primary[key] = parent
        parent.update(start=a, end=b, v4=c['method'], reason=c['reason'])
        if estimated is not None:
            parent['estimated_from'] = estimated
    for key, contact in held.items():
        covered = next(
            (e for e in primary.values() if e['start'] < contact['end'] and e['end'] > contact['start']), None
        )
        if covered is None:
            primary[key] = contact
        elif key != covered['id']:
            covered['sources'] = [*covered['sources'], *contact['sources']]
    return sorted(primary.values(), key=lambda z: z['start'])


def keeper_release(candidate, path, state, period, actions):
    """Follow a confirmed catch through occlusion until the keeper finishes stepping out."""
    a, b, side = candidate['start'], candidate['end'], candidate['side']
    delayed = candidate['reason'] == 'delayed_hold'
    upper = min(period['span'][1], b + (3 if delayed else 2.25))
    if overlaps(b, upper, path.meta['replays']) or (not delayed and overlaps(b, upper, period['stops'])):
        return b
    obs = path.window(a, b)
    if not obs:
        return b
    tracks = state.filter(
        pl.col('role') == 'goalkeeper', ~pl.col('interpolated'), pl.col('ts').is_between(a, upper)
    ).sort('ts')
    frames = {v['frame_id']: v for v in obs}
    counts = Counter()
    for z in tracks.iter_rows(named=True):
        ball = frames.get(z['frame_id'])
        if ball and path.side(z) == side and distance(z, ball) <= 1.25:
            counts[z['track_id']] += 1
    if not counts or max(counts.values()) < 5:
        return b
    track = counts.most_common(1)[0][0]
    rows = tracks.filter(pl.col('track_id') == track, pl.col('ts') >= b - 0.05).to_dicts()
    if not rows or rows[0]['ts'] > b + 0.12:
        return b
    origin = rows[0]
    previous = origin
    deceleration = None
    peak = 0
    for z in rows[1:]:
        t = z['ts']
        if t - previous['ts'] > 0.17 or path.side(z) != side or z['speed'] is None or z['speed'] > 7:
            break
        previous = z
        peak = max(peak, z['speed'])
        if t - b < 0.5 or distance(origin, z) < 1.5 or z['speed'] > 1.3:
            deceleration = None
            continue
        if deceleration is None:
            deceleration = t
        if peak < 4 and t - deceleration < 0.2 - 1e-6:
            continue
        if any(path.side(r) not in (side, None) for r in path.window(b + 0.01, t)):
            break
        if any(
            e['kind'] in ('shot', 'interception', 'pass', 'save', 'turnover') and b + 0.1 < e['start_ms'] / 1000 < t
            for e in actions
        ):
            break
        # A visible, moving ball far from the keeper takes priority over his movement.
        if any(
            distance(r[0], r[-1]) > 1.5
            for r in stable_control(path.window(b + 0.01, t))
            if confirmed(r, path.meta['fps'])
        ):
            return b
        return t
    if any(
        e['kind'] in ('shot', 'interception', 'pass', 'save', 'turnover')
        and b + 0.1 < e['start_ms'] / 1000 < previous['ts']
        for e in actions
    ):
        return b
    if (
        delayed
        and previous['ts'] - b > 1
        and distance(origin, previous) > 1.5
        and not any(path.side(r) not in (side, None) for r in path.window(b + 0.01, previous['ts']))
    ):
        return previous['ts']
    # In a quick distribution the keeper can continue running after the throw.
    if deceleration is not None and not any(
        path.side(r) not in (side, None) for r in path.window(b + 0.01, deceleration)
    ):
        return deceleration
    return b


def delayed_holds(active, path, state, period, actions):
    """The ball often disappears under a diving keeper before the first track in his hands."""
    ends = [e['end'] for e in active]
    directions = {e['side']: e['direction'] for e in actions if e.get('direction')}
    keepers = state.filter(
        pl.col('role') == 'goalkeeper', ~pl.col('interpolated'), pl.col('ts').is_between(*period['span'])
    )
    for run in stable_control(path.rows):
        a, b = run[0]['ts'], run[-1]['ts']
        i = bisect_left(ends, a)
        if not i or (i < len(active) and active[i]['start'] <= b) or not confirmed(run, path.meta['fps']):
            continue
        side = path.side(run[0])
        last = active[i - 1]
        if side not in directions:
            continue
        own_goal = 0 if directions[side] == 'right' else path.meta['length']
        if (
            last['side'] == side
            or a - last['end'] > 5
            or b - a < 0.6
            or not overlaps(a, b, period['stops'])
            or abs(run[0]['x_m'] - own_goal) > 3
            or abs(run[0]['y_m'] - path.meta['width'] / 2) > 3.5
        ):
            continue
        frame = {r['frame_id']: r for r in run}
        rows = keepers.filter(pl.col('ts').is_between(a, b)).iter_rows(named=True)
        hits = Counter(
            q['track_id']
            for q in rows
            if q['frame_id'] in frame and path.side(q) == side and distance(frame[q['frame_id']], q) <= 1.25
        )
        if not hits or max(hits.values()) < 5:
            continue
        saves = [
            e['start_ms'] / 1000
            for e in actions
            if e['kind'] == 'save' and e['side'] == side and max(last['end'], a - 2.25) <= e['start_ms'] / 1000 <= a
        ]
        nearby = path.window(max(last['end'], a - 1.6), a - 0.1)
        if saves:
            start = max(saves)
        elif max(hits.values()) >= path.meta['fps'] and b - a >= 1.2 and distance(run[0], run[-1]) < 1.6:
            # Require direct evidence near the keeper even before the long hold.
            glimpse = [r for r in nearby if path.side(r) == side and distance(r, run[0]) < 1.5]
            if len(glimpse) < 2:
                continue
            start = glimpse[0]['ts']
        else:
            continue
        if overlaps(start, b, path.meta['replays']) or any(
            path.side(r) not in (side, None) for r in path.window(start, a)
        ):
            continue
        yield dict(start=start, end=b, side=side, method='save', reason='delayed_hold')


def revised_stops(stops, old, updated):
    """Correct estimated stops only where an interval changed. Times are half-open."""
    previous = {e['id']: e for e in old}
    spans = [(a, b) for a, b in stops]
    live = []
    for row in updated:
        if not row.get('v4') or row.get('contact_reason'):
            continue
        a, b = row['start'], row['end']
        prior = previous.get(row['id'])
        if prior is None:
            live.append((a, b))
        else:
            if a < prior['start']:
                live.append((a, prior['start']))
            elif a > prior['start'] and row['reason'] == 'release_time':
                spans.append((prior['start'], a))
            if b > prior['end']:
                live.append((prior['end'], b))
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    for x, y in live:
        remaining = []
        for a, b in merged:
            if y <= a or x >= b:
                remaining.append((a, b))
            else:
                if x > a:
                    remaining.append((a, x))
                if y < b:
                    remaining.append((y, b))
        merged = remaining
    return merged


def carry_after_jump(path, state, actions, side, b, limit):
    """Bound a carry when the ball detector locks onto a stationary point outside the court.

    Only estimate an end for a directly observed moving receiver. Never
    extrapolate through the next play or player occlusion.
    """
    recent = path.window(b - 0.6, b)
    if not recent or limit - b < 0.8:
        return b
    ball = recent[-1]
    owner = ball['track_id']
    if (
        owner is None
        or path.side(ball) != side
        or path.edge(ball) < 2
        or b - ball['ts'] > 0.08
        or sum(r['track_id'] == owner for r in recent) < 5
        or recent[0]['track_id'] != owner
        or b - recent[0]['ts'] < 0.3
        or distance(recent[0], ball) < b - recent[0]['ts']
    ):
        return b
    lost = []
    for r in path.window(b + 0.001, limit):
        if r['team'] or path.edge(r) >= 0 or (lost and distance(lost[0], r) > 0.6):
            break
        lost.append(r)
    if (
        len(lost) < 6
        or distance(lost[0], ball) < 7
        or lost[0]['ts'] - b > 0.65
        or lost[-1]['ts'] - lost[0]['ts'] < 0.6
        or overlaps(b, lost[-1]['ts'], path.meta['replays'])
    ):
        return b
    end = min([lost[-1]['ts'], *[e['start_ms'] / 1000 for e in actions if b <= e['start_ms'] / 1000 <= limit]])
    rows = (
        state.filter(
            pl.col('track_id') == owner,
            pl.col('role') == 'player',
            ~pl.col('interpolated'),
            pl.col('ts').is_between(b - 0.06, end),
        )
        .sort('ts')
        .iter_rows(named=True)
    )
    last = ball
    for player in rows:
        if (
            path.side(player) != side
            or player['ts'] - last['ts'] > 0.17
            or path.edge(player) < 1
            or player['speed'] is None
            or not 1 <= player['speed'] <= 8
            or distance(last, player) > (1.25 if last is ball else 1.6)
        ):
            break
        last = player
    return last['ts'] if last['ts'] - b >= 0.5 and distance(ball, last) >= 1 else b
