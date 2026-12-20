"""Offline adjudication of crowded possessions from measured ball and player tracks."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import dist, hypot

import polars as pl

from aifootball.analytics.continuity import distance, overlaps
from aifootball.analytics.possession import BallPath
from aifootball.analytics.transitions import decisive

LAB = ['torso_l', 'torso_a', 'torso_b']


def shirt_hints(tracks, side_map):
    """Classify only unambiguous colour runs. Never change the player or track registry."""
    if tracks is None or tracks.is_empty():
        return {}
    players = tracks.filter(pl.col('role') == 'player', pl.col('team').is_in(list(side_map))).drop_nulls(LAB)
    centres = {
        side_map[team]: values for team, *values in players.group_by('team').agg(pl.col(LAB).median()).iter_rows()
    }
    if len(centres) != 2 or dist(*centres.values()) < 55:
        return {}

    def difference(centre):
        return sum((pl.col(k) - val) ** 2 for k, val in zip(LAB, centre)).sqrt()

    own = difference(centres['home'])
    other = difference(centres['away'])
    # Voting over adjacent frames suppresses colour flashes at a crossing.
    players = players.sort('track_id', 'frame_id').with_columns(
        label=(
            pl.when((own < 38) & (other - own > 32))
            .then(1)
            .when((other < 38) & (own - other > 32))
            .then(-1)
            .otherwise(0)
        )
    )
    players = players.with_columns(
        vote=pl.col('label').rolling_sum(7, center=True).over('track_id'),
        span=(pl.col('ts').shift(-3) - pl.col('ts').shift(3)).over('track_id'),
    )
    return {
        (f, k): 'home' if vote > 0 else 'away'
        for f, k, vote in players.filter(pl.col('vote').abs() >= 5, pl.col('span').is_between(0, 0.35))
        .select('frame_id', 'track_id', 'vote')
        .iter_rows()
    }


@dataclass(frozen=True)
class Touch:
    ts: float
    track: int
    side: str
    gap: float
    margin: float
    x: float
    y: float
    px: float
    py: float
    swapped: bool
    crowded: bool
    assigned: str | None

    @property
    def clear(self):
        return self.gap <= 1.25 and self.margin >= 0.35


def touches(path, state, hints):
    """Take a fresh look at both teams including players missed by the owner assignment."""
    players = defaultdict(list)
    observations = {q['frame_id']: q for q in path.rows if path.edge(q) >= 0}
    people = state.filter(
        ~pl.col('interpolated'),
        pl.col('role').is_in(['player', 'goalkeeper']),
        pl.col('frame_id').is_in(list(observations)),
        pl.col('team').is_in(list(path.side_map)),
    )
    for f, k, t, x, y in people.select('frame_id', 'track_id', 'team', 'x_m', 'y_m').iter_rows():
        q = observations[f]
        d = hypot(q['x_m'] - x, q['y_m'] - y)
        if d <= 3.2:
            nominal = path.side_map[t]
            side = hints.get((f, k), nominal)
            players[f].append((d, k, side, x, y, nominal))
    for f in sorted(players, key=lambda frame: observations[frame]['ts']):
        group = players[f]
        group.sort()
        d, k, side, x, y, nominal = group[0]
        if d > 1.65:
            continue
        rival = next((z[0] for z in group if z[2] != side), 4)
        q = observations[f]
        # A shirt swap can temporarily give both participants the same label.
        contested = any(r[0] <= 2.25 and (r[2] != side or r[5] != nominal) for r in group[1:])
        yield Touch(q['ts'], k, side, d, rival - d, q['x_m'], q['y_m'], x, y, side != nominal, contested, path.side(q))


def groups(rows, delay=0.36):
    result = []
    for q in rows:
        if result and (q.ts - result[-1].ts > delay or q.side != result[-1].side or q.track != result[-1].track):
            yield result
            result = []
        result.append(q)
    if result:
        yield result


def movement(rows):
    a, b = rows[0], rows[-1]
    return hypot(a.x - b.x, a.y - b.y), hypot(a.px - b.px, a.py - b.py)


def advanced(run):
    """The ball and the same player move together for a meaningful distance."""
    if len(run) < 6 or run[-1].ts - run[0].ts < 0.3:
        return False
    a, b = run[0], run[-1]
    dx, dy = b.x - a.x, b.y - a.y
    px, py = b.px - a.px, b.py - a.py
    ball, player = movement(run)
    return (
        ball >= 0.65
        and player >= 0.45
        and dx * px + dy * py >= 0.55 * ball * player
        and ball <= 9 * (b.ts - a.ts) + 0.8
        and sum(q.crowded for q in run) >= 3
        and sum(q.clear for q in run) >= max(5, 0.35 * len(run))
    )


def shielded(obs, side):
    own = sum(q.clear and q.side == side for q in obs)
    rival = sum(q.clear and q.side != side for q in obs)
    if rival < max(7, 2.4 * own):
        return
    for run in groups(obs):
        if run[0].side == side or not advanced(run):
            continue
        if sum(q.assigned == side for q in run) < 0.45 * len(run):
            continue
        if len(run) >= 0.4 * len(obs) and run[-1].ts - run[0].ts >= 0.45:
            return run


def hidden_take(obs, z, events):
    """One id follows both shirts. Confirm the new side with an independent outgoing track."""
    runs = list(groups(obs))
    for j, r in enumerate(runs):
        if not j or r[0].side == z['side'] or not advanced(r):
            continue
        before = runs[j - 1]
        if (
            before[0].track != r[0].track
            or before[0].side != z['side']
            or len(before) < 6
            or r[0].ts - before[-1].ts > 0.35
            or sum(q.swapped for q in r) < 0.8 * len(r)
            or r[0].ts - z['start'] < 1.6
            or z['end'] - r[0].ts < 1.6
            or z['end'] - r[0].ts > 5
        ):
            continue
        tail = [q for q in obs if q.ts >= r[0].ts]
        if any(e['start_ms'] / 1000 >= r[0].ts - 0.1 and decisive([e]) for e in events):
            continue
        if sum(q.side == z['side'] and q.clear for q in tail) > len(tail) * 0.1:
            continue
        if not any(
            t[-1].ts >= z['end'] - 0.5
            and t[0].track != r[0].track
            and t[0].side == r[0].side
            and not any(q.swapped for q in t)
            and advanced(t)
            for t in runs[j + 1 :]
        ):
            continue
        if any(
            y.ts - x.ts > 0.65 or hypot(y.x - x.x, y.y - x.y) > 1.5 + 17 * (y.ts - x.ts) for x, y in zip(tail, tail[1:])
        ):
            continue
        return tail


def tag(row, why, run):
    return dict(
        row,
        v6=why,
        edits=[*row['edits'], why],
        contest=dict(
            start=run[0].ts,
            end=run[-1].ts,
            frames=len(run),
            clear=sum(q.clear for q in run),
            crowded=sum(q.crowded for q in run),
            colour=sum(q.swapped for q in run),
            tracks=sorted({q.track for q in run}),
        ),
    )


def join(left, z, right, run):
    why = 'shirt' if sum(q.swapped for q in run) > 0.5 * len(run) else 'shield'
    item = dict(right, start=z['start'], deflections=z['sources'] + z['deflections'] + right['deflections'])
    if left:
        item.update(
            id=left['id'],
            start=left['start'],
            sources=left['sources'] + right['sources'],
            deflections=left['deflections'] + item['deflections'],
            contact_reason='',
            edits=left['edits'] + right['edits'],
        )
    return tag(item, why, run)


def same_runner(left, z, run, path, period, window, state):
    """Relink a pressured carrier across a missed ball, with no long break in their own track."""
    a, b = left['end'], z['start']
    if state is None or not 0.45 < b - a <= 4 or left['boundary'] != 'gap' or overlaps(a, b, path.meta['replays']):
        return False
    if any(x < b and y > a and y - x > 1.2 for x, y in period['stops']):
        return False
    k = run[0].track
    before = [q for q in window(a - 0.7, a) if q.clear and q.side == left['side'] and q.track == k]
    if len(before) < 6 or before[-1].ts < a - 0.15 or run[0].ts > b + 0.25:
        return False
    if hypot(run[0].x - before[-1].x, run[0].y - before[-1].y) > 3:
        return False
    missing = path.window(a, b)
    if sum(path.edge(q) < 0 for q in missing) > 1:
        return False
    if any(
        u[-1].ts - u[0].ts >= 0.3 and sum(q.clear for q in u) >= 4
        for u in groups(window(a, b))
        if u[0].side != left['side']
    ):
        return False
    runner = state.filter(pl.col('track_id') == k, ~pl.col('interpolated'), pl.col('ts').is_between(a, b)).sort('ts')
    trail = runner.select('ts', 'x_m', 'y_m').rows()
    if not trail or trail[0][0] > a + 0.3 or trail[-1][0] < b - 0.3:
        return False
    return all(
        v[0] - u[0] < 0.7 and hypot(u[1] - v[1], u[2] - v[2]) < 0.6 + 7 * (v[0] - u[0])
        for u, v in zip(trail, trail[1:])
    )


def incoming_pass(path, start, limit):
    """A first reception under pressure may follow an unassigned inbound pass."""
    flight = path.window(max(start - 1.6, limit), start)
    if (
        len(flight) < 6
        or start - flight[-1]['ts'] > 0.12
        or any(path.edge(q) < 0 or path.side(q) is not None for q in flight[:-1])
    ):
        return start
    if overlaps(flight[0]['ts'], start, path.meta['replays']):
        return start
    length = distance(flight[0], flight[-1])
    if length < 4 or length < 0.85 * sum(distance(q, r) for q, r in zip(flight, flight[1:])):
        return start
    if any(
        r['ts'] - q['ts'] > 0.55 or distance(q, r) > 1 + 22 * (r['ts'] - q['ts']) for q, r in zip(flight, flight[1:])
    ):
        return start
    return flight[0]['ts']


def adjudicate(rows, path, period, actions, observations, state=None):
    """Keep distinct rules for shielding, true changes of team and pressure during a gap."""
    times = [q.ts for q in observations]
    events = {z['id']: z for z in actions}

    def evidence(e):
        return [events[k] for k in e['actions'] if k in events]

    def window(a, b):
        return observations[bisect_left(times, a) : bisect_right(times, b)]

    blocked = path.meta['replays'] + period['stops']
    result = []
    i = 0
    while i < len(rows):
        z = rows[i]
        a, b = z['start'], z['end']
        left = result[-1] if result else None
        right = rows[i + 1] if i + 1 < len(rows) else None
        obs = window(a, b)
        i += 1
        if not obs or z.get('contact_reason') == 'keeper_conflict' or overlaps(a, b, path.meta['replays']):
            result.append(z)
            continue
        take = hidden_take(obs, z, evidence(z)) if not z['contact_reason'] else None
        if take and not overlaps(take[0].ts, b, blocked):
            t = take[0].ts
            result.append(tag(dict(z, end=t, boundary='opponent'), 'take', take))
            key = z['id'] + '-take'
            item = dict(
                id=key,
                period=z['period'],
                start=t,
                end=b,
                side=take[0].side,
                boundary=z['boundary'],
                sources=[key],
                deflections=[],
                edits=[],
                actions=[],
                contact_reason='',
                split_from=z['id'],
            )
            result.append(tag(item, 'take', take))
            continue
        if (
            right
            and z['side'] != right['side']
            and b - a <= 4
            and right['start'] - b <= 0.4
            and right['contact_reason'] in ('', 'short_contact', 'uncertain_regain')
            and not decisive(evidence(z))
            and not overlaps(a, right['start'], path.meta['replays'])
            # The stop clock is coarser than the first post-restart measurement.
            and not overlaps(min(a + 0.08, b), right['start'], period['stops'])
        ):
            run = shielded(obs, z['side'])
            if run:
                ready = left and not left.get('v6') and left['side'] == right['side'] and not left['contact_reason']
                if ready and any(
                    e['kind'] in {'shot', 'save'} and e['start_ms'] / 1000 >= left['end'] - 0.6 for e in evidence(left)
                ):
                    ready = False
                bridge = bool(ready and same_runner(left, z, run, path, period, window, state))
                attach = ready and (bridge or (a - left['end'] <= 0.45 and not overlaps(left['end'], a, blocked)))
                if attach or not right['contact_reason']:
                    item = join(result.pop() if attach else None, z, right, run)
                    if bridge:
                        item['edits'].append('same_runner')
                    if not attach and run[0].ts < a + 0.3:
                        item['start'] = incoming_pass(path, a, left['end'] if left else period['span'][0])
                        if item['start'] < a:
                            item['edits'].append('incoming')
                    result.append(item)
                    i += 1
                    continue
        result.append(z)
    return finish(result, path, period, actions, observations, window, events)


def loose_pass(left, right, path, period, window, events):
    """The marker briefly inherits the ball in a camera pan. Require a live exit."""
    a, b = left['end'], right['start']
    if (
        left['side'] != right['side']
        or not 1 <= b - a <= 4
        or left['contact_reason']
        or right['contact_reason']
        or left.get('v6')
        or right.get('v6')
        or overlaps(a, b, path.meta['replays'])
        or any(x < b and y > a and y - x > 1.2 for x, y in period['stops'])
        or any(
            e['kind'] in ('save', 'shot', 'tackle', 'pickup', 'shot_block', 'interception', 'turnover')
            and a - 0.6 <= e['start_ms'] / 1000 <= b + 0.25
            for e in events
        )
    ):
        return
    side = left['side']
    positions = path.window(a, b)
    opposing = [q for q in positions if path.side(q) not in (side, None)]
    if (
        len(positions) < 6
        or len(opposing) < 2
        or min(map(path.edge, positions)) < 0.5
        or len({q['track_id'] for q in opposing}) != 1
        or opposing[-1]['ts'] - opposing[0]['ts'] > 1.1
        or max(distance(opposing[0], q) for q in opposing) > 1.2
    ):
        return
    obs = window(a, b)
    own = [q for q in obs if q.side == side]
    if (
        not own
        or not any(q.clear for q in own)
        or sum(q.crowded for q in own) < 2
        or own[-1].ts < opposing[-1]['ts'] - 0.12
        or any(q.clear and q.side != side and q.ts > own[-1].ts for q in obs)
    ):
        return
    if any(advanced(r) for r in groups(obs) if r[0].side != side):
        return
    incoming = path.window(a - 1, a + 0.1)
    outgoing = path.window(b, b + 1.5)
    if (
        not incoming
        or not outgoing
        or min(distance(incoming[0], opposing[0]), distance(opposing[-1], outgoing[-1])) < 2
    ):
        return
    if not any(path.side(q) == side for q in outgoing):
        return
    return obs


def restart_under_pressure(rows, path, period, actions, obs):
    """Recover a missing attack only with a visible entry, dribble and delivery to the goal area."""
    direction = {e['side']: e['direction'] for e in actions}
    for run in groups(obs):
        start, end = run[0].ts, run[-1].ts
        side = run[0].side
        if side not in direction or end - start < 0.65 or sum(q.crowded and q.clear for q in run) < 7:
            continue
        if not any(x <= start and end <= y for x, y in period['stops']):
            continue
        if any(z['start'] < end + 1.5 and z['end'] > start - 1 for z in rows):
            continue

        def depth(x, attack=direction[side]):
            return x if attack == 'left' else path.meta['length'] - x

        if not 0 <= depth(run[0].x) <= 10:
            continue
        before = path.window(start - 1.25, start)
        entry = [q for q in before if 0 <= depth(q['x_m']) <= 4 and -0.3 <= path.edge(q) <= 0.65]
        if not entry or distance(entry[-1], before[-1]) < 2:
            continue
        after = path.window(end, end + 2.6)
        delivery = [q for q in after if 0 <= depth(q['x_m']) < 1.6 and abs(q['y_m'] - path.meta['width'] / 2) < 3.2]
        if not delivery:
            continue
        a, b = entry[-1]['ts'], delivery[0]['ts']
        if b - a < 2 or a < period['span'][0] or b > period['span'][1] or overlaps(a, b, path.meta['replays']):
            continue
        route = path.window(a, b)
        if any(
            v['ts'] - u['ts'] > 0.4 or distance(u, v) > 1.2 + 20 * (v['ts'] - u['ts']) for u, v in zip(route, route[1:])
        ):
            continue
        follow = [q for q in obs if end < q.ts < b]
        if (
            sum(q.track == run[0].track and q.side == side and q.clear for q in follow) < 5
            or any(q.ts > end + 0.4 and q.clear and q.side != side for q in follow)
            or not any(q.ts > b - 0.35 and q.side == side and q.track != run[0].track for q in follow)
        ):
            continue
        if any(z['start'] < b and z['end'] > a for z in rows):
            continue
        number = route[0]['period']
        key = f'{number}-entry-{route[0]["frame_id"]}'
        z = dict(
            id=key,
            period=number,
            start=a,
            end=b,
            side=side,
            boundary='gap',
            sources=[key],
            deflections=[],
            edits=[],
            actions=[],
            contact_reason='',
            inferred=True,
        )
        rows.append(tag(z, 'entry', run))


def escape(left, right, next_row, path, period, window, events):
    """Locate the onset of an uncontested run to goal after a crowded turnover."""
    a, b = right['start'], right['end']
    if (
        left['side'] == right['side']
        or left.get('v6')
        or right.get('v6')
        or a - left['end'] > 0.55
        or left['contact_reason']
        or right['contact_reason']
        or b - a > 2.7
    ):
        return
    carry = next((events[k] for k in right['actions'] if k in events and events[k]['kind'] == 'carry'), None)
    if not carry or not carry.get('start_xy') or not carry.get('end_xy'):
        return
    forward = 1 if carry['direction'] == 'right' else -1
    if forward * (carry['end_xy'][0] - carry['start_xy'][0]) < 4:
        return
    key = carry['track_id']
    here = [q for q in window(a, b) if q.side == right['side'] and q.track == key]
    if len(here) < 8 or sum(q.clear for q in here) < 5:
        return
    prev = window(max(left['start'], a - 2.7), a)
    prior = [q for q in prev if q.side == left['side'] and q.clear]
    if not prior:
        return
    earlier = [q for q in prev if q.ts > prior[-1].ts and q.track == key and q.side == right['side'] and q.crowded]
    if len(earlier) < 4 or sum(q.clear for q in earlier) < 3:
        return
    start = earlier[0].ts
    if a - start < 0.45 or start - left['start'] < 0.35:
        return
    if any(
        decisive([events[k]]) and events[k]['start_ms'] / 1000 > start - 0.15 for k in left['actions'] if k in events
    ):
        return
    until = min(b + 1.35, period['span'][1], next_row['start'] if next_row else period['span'][1])
    after = path.window(b, until)
    reach = []
    for q in after:
        x = q['x_m'] if forward < 0 else path.meta['length'] - q['x_m']
        if -0.4 <= x <= 2.5 and abs(q['y_m'] - path.meta['width'] / 2) <= 2.8:
            reach.append(q)
            if x <= 0:
                break
        if path.side(q) not in (right['side'], None):
            break
    if not reach or reach[-1]['ts'] <= b or overlaps(start, reach[-1]['ts'], period['stops'] + path.meta['replays']):
        return
    trace = path.window(start, b)
    if any(v['ts'] - u['ts'] > 0.85 or (v['x_m'] - u['x_m']) * forward < -0.4 for u, v in zip(trace, trace[1:])):
        return
    glancing = (
        prior[-1].ts - prior[0].ts < 0.3
        and start - left['start'] < 0.75
        and all(q.crowded for q in prior)
        and not overlaps(left['start'], start, period['stops'] + path.meta['replays'])
        and not any(decisive([events[k]]) for k in left['actions'] if k in events)
    )
    return start, reach[-1]['ts'], earlier + here, glancing


def finish(rows, path, period, actions, observations, window, events):
    out = []
    for j, z in enumerate(rows):
        if out:
            run = loose_pass(out[-1], z, path, period, window, actions)
            if run:
                left = out.pop()
                out.append(
                    tag(
                        dict(
                            left,
                            end=z['end'],
                            boundary=z['boundary'],
                            sources=left['sources'] + z['sources'],
                            deflections=left['deflections'] + z['deflections'],
                            edits=left['edits'] + z['edits'],
                        ),
                        'cover',
                        run,
                    )
                )
                continue
            gain = escape(out[-1], z, rows[j + 1] if j + 1 < len(rows) else None, path, period, window, events)
            if gain:
                a, b, run, glancing = gain
                if glancing:
                    prior = out.pop()
                    a = prior['start']
                    z = dict(z, deflections=prior['sources'] + prior['deflections'] + z['deflections'])
                else:
                    out[-1] = tag(dict(out[-1], end=a, boundary='opponent'), 'escape', run)
                z = tag(dict(z, start=a, end=b), 'escape', run)
        out.append(z)
    restart_under_pressure(out, path, period, actions, observations)
    return sorted(out, key=lambda r: r['start'])


def resolve(rows, samples, meta, period, side_map, actions, state, hints):
    path = BallPath(samples, meta, side_map)
    return adjudicate(rows, path, period, actions, list(touches(path, state, hints)), state)
