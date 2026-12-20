"""Offline release and reception checks after crowded-control adjudication."""

import polars as pl

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.finish_play import extend
from aifootball.analytics.possession import BallPath


def revised(row, method, **changes):
    return dict(row, **changes, v7=method, edits=[*row['edits'], method])


def bridge(left, right, middle, method):
    return dict(
        left,
        v7=method,
        end=right['end'],
        boundary=right['boundary'],
        sources=left['sources'] + right['sources'],
        deflections=left['deflections']
        + [i for r in middle for i in r['sources'] + r['deflections']]
        + right['deflections'],
        actions=left['actions'] + right['actions'],
        edits=[*left['edits'], *right['edits'], method],
    )


def touches_only(row, path, by_id):
    events = [by_id[k] for k in row['actions']]
    if len(events) != 2 or {e['kind'] for e in events} != {'recovery', 'pass'}:
        return False
    if (
        events[0]['track_id'] is None
        or len({e['track_id'] for e in events}) != 1
        or any(e['kind'] == 'pass' and e['success'] is not False for e in events)
    ):
        return False
    own = [q for q in path.window(row['start'], row['end']) if path.side(q) == row['side']]
    return 1 <= len(own) <= 4 and own[-1]['ts'] - own[0]['ts'] < 0.4


def down_line(left, right, path, actions, period):
    """The camera loses a runner, then finds the ball on the same flank."""
    a, b = left['end'], right['start']
    if (
        left['side'] != right['side']
        or not 1 <= b - a <= 4
        or left['boundary'] != 'gap'
        or left['contact_reason']
        or right['contact_reason']
        or left.get('v7')
        or right.get('v7')
        or overlaps(a, b, [*period['stops'], *path.meta['replays']])
        or any(a <= q['start_ms'] / 1000 < b for q in actions)
    ):
        return False
    points = path.window(a - 0.12, b + 0.18)
    if len(points) < 3 or points[0]['ts'] > a + 0.1 or points[-1]['ts'] < b:
        return False
    if any(path.side(q) not in (left['side'], None) or path.edge(q) < 0 for q in points):
        return False
    controlled = [q for q in points if path.side(q) == left['side']]
    if len(controlled) < 3:
        return False
    u, v = controlled[0], controlled[-1]
    return (
        u['ts'] <= a + 0.1
        and v['ts'] >= b
        and (max(q['y_m'] for q in points) < 2 or min(q['y_m'] for q in points) > path.meta['width'] - 2)
        and 3 <= distance(u, v) / (b - a) <= 8
        and any(y['ts'] - x['ts'] > 1 for x, y in zip(points, points[1:]))
    )


def reconcile(rows, path, period, actions):
    by_id = {q['id']: q for q in actions}
    result = []
    for row in rows:
        a, b = row['start'], row['end']
        if (
            result
            and not result[-1].get('v7')
            and not row['actions']
            and not row['contact_reason']
            and not result[-1]['contact_reason']
            and result[-1]['side'] != row['side']
            and a - result[-1]['end'] < 0.2
            and b - a >= 1
            and not overlaps(a, b, [*period['stops'], *path.meta['replays']])
        ):
            other = result[-1]['side']
            carries = {
                q['track_id']
                for q in actions
                if q['side'] == other
                and q['kind'] == 'carry'
                and q.get('success')
                and abs(q['start_ms'] / 1000 - a) < 0.2
                and abs(q['end_ms'] / 1000 - b) < 0.3
            }
            passes = {
                q['track_id']
                for q in actions
                if q['side'] == other and q['kind'] == 'pass' and abs(q['start_ms'] / 1000 - b) < 0.25
            }
            points = path.window(a, b)
            if any(
                k is not None and sum(q['track_id'] == k for q in points) > 0.65 * (b - a) * path.meta['fps']
                for k in carries & passes
            ):
                row = bridge(result.pop(), row, [], 'team_evidence')
        if result and down_line(result[-1], row, path, actions, period):
            row = bridge(result.pop(), row, [], 'flank_run')
        if len(result) >= 2:
            previous, mid = result[-2:]
            if (
                previous['side'] == row['side'] != mid['side']
                and not any(e['contact_reason'] or e.get('v7') for e in (previous, mid, row))
                and a - previous['end'] <= 3.2
                and mid['end'] - mid['start'] <= 2
                and row['end'] - a >= 1
                and not {by_id[k]['track_id'] for k in previous['actions']}
                & {by_id[k]['track_id'] for k in row['actions']}
                and not overlaps(previous['end'], a, [*period['stops'], *path.meta['replays']])
                and touches_only(mid, path, by_id)
            ):
                result[-2:] = [bridge(previous, row, [mid], 'isolated_touch')]
                continue
        result.append(row)
    return result


def launch(path, points):
    """Stop at the last stationary ball before release."""
    for q in reversed(points):
        recent = path.window(max(points[0]['ts'], q['ts'] - 0.5), q['ts'])
        if len(recent) >= 4 and recent[0]['ts'] <= q['ts'] - 0.30 and max(distance(q, r) for r in recent) < 0.35:
            return q
    return points[0]


class Reception:
    """Search only in the free interval before this receiver, inside one period."""

    def __init__(self, row, path, period, actions, lo, direction, state):
        self.row = row
        self.path = path
        self.period = period
        self.a = row['start']
        self.side = row['side']
        self.lo = max(lo, self.a - 6)
        self.actions = [q for q in actions if self.lo - 0.001 <= q['start_ms'] / 1000 <= self.a + 0.15]
        self.goal = 0 if direction == 'right' else path.meta['length']
        self.pts = path.window(self.lo, min(row['end'], self.a + 0.18))
        self.controlled = list(stable_control(self.pts))
        self.state = state

    def keeper(self, q):
        return abs(q['x_m'] - self.goal) < 3.5 and abs(q['y_m'] - self.path.meta['width'] / 2) < 3.5

    def clear(self, t):
        return not overlaps(t, self.a, self.path.meta['replays']) and not any(
            t + 0.1 < q['start_ms'] / 1000 < self.a and (q['kind'] in ('shot', 'turnover') or q['side'] != self.side)
            for q in self.actions
        )

    def clean(self, t):
        return not any(
            self.path.side(g[0]) != self.side and len(g) >= 4 for g in stable_control(self.path.window(t, self.a))
        )

    def with_keeper(self, ev):
        """For an unconfirmed save require the ball back at the keeper, not just missing."""
        track = ev.get('track_id')
        if track is None:
            return False
        pts = self.path.window(self.a - 0.1, min(self.row['end'], self.a + 0.18))
        if any(q['track_id'] == track and self.path.side(q) == self.side for q in pts):
            return True
        if self.state is None:
            return False
        positions = self.state.filter(
            pl.col('track_id') == track,
            ~pl.col('interpolated'),
            # A keeper outside the goal mouth may be classified as an outfielder.
            pl.col('role').is_in(['goalkeeper', 'player']),
            pl.col('ts').is_between(self.a - 0.1, self.a + 0.18),
        ).iter_rows(named=True)
        return any(
            self.path.side(q) == self.side and any(abs(p['ts'] - q['ts']) < 0.08 and distance(p, q) < 1.6 for p in pts)
            for q in positions
        )

    def revise(self):
        if self.a - self.lo < 1 or self.row.get('v7') or self.row['contact_reason'] not in ('', 'short_contact'):
            return self.row
        if len(self.pts) < 5 or self.pts[-1]['ts'] < self.a - 0.15:
            return self.row
        return self.hold() or self.event() or self.corner() or self.long_throw() or self.approach() or self.row

    def hold(self):
        path, a, side, pts = self.path, self.a, self.side, self.pts
        # A keeper may receive and release on the same track while the ball
        # itself is hidden in their hands. A short contact alone is insufficient.
        for run in self.controlled:
            t = run[0]['ts']
            if not (
                a - t >= 1.5
                and self.keeper(run[0])
                and path.side(run[0]) == side
                and run[0]['track_id'] is not None
                and len(run) >= 6
                and self.clear(t)
                and self.clean(t)
            ):
                continue
            if not any(
                r['track_id'] == run[0]['track_id']
                and r['ts'] > run[-1]['ts'] + 0.5
                and path.side(r) == side
                and distance(r, run[-1]) >= 2
                for r in pts
            ):
                continue
            reception = path.window(a, min(a + 0.4, self.row['end']))
            if sum(path.side(q) == side for q in reception) >= 5 and distance(run[-1], reception[0]) > 10:
                return revised(self.row, 'keeper_release', start=t, contact_reason='')
        if self.row['contact_reason']:
            return self.row

    def event(self):
        path, a, side, pts = self.path, self.a, self.side, self.pts
        for ev in self.actions:
            t = ev['start_ms'] / 1000
            if not (
                ev['side'] == side
                and ev['kind'] in ('save', 'recovery')
                and self.lo - 0.001 <= t <= a - 1
                and self.clear(t)
            ):
                continue
            origin = path.window(t - 0.15, t + 0.35)
            if (
                ev['kind'] == 'recovery'
                and min(map(path.edge, path.window(t, a)), default=-1) >= -0.35
                and any(self.keeper(q) and path.side(q) == side for q in origin)
                and not any(confirmed(r, path.meta['fps']) and path.side(r[0]) != side for r in self.controlled)
            ):
                return revised(self.row, 'keeper_release', start=max(self.lo, t))
            if not self.clean(t + 0.18):
                continue
            if (
                ev['kind'] == 'save'
                and a - t <= 3.6
                and self.row['end'] - a >= 2
                and (
                    ev.get('evidence') == 'held'
                    or (
                        overlaps(t, a, self.period['stops'])
                        and len([q for q in path.window(t + 0.25, a - 0.2) if path.edge(q) > 0.3]) < 5
                        and any(self.keeper(q) for q in origin)
                        and self.with_keeper(ev)
                    )
                )
            ):
                return revised(self.row, 'keeper_release', start=max(self.lo, t))
            if (
                ev['kind'] == 'recovery'
                and a - t <= 4.5
                and not any(self.keeper(q) for q in origin)
                and any(path.side(q) == side and path.edge(q) > 0.4 for q in origin)
                and overlaps(t, a, self.period['stops'])
                and any(path.side(q) == side and q['ts'] >= a for q in pts)
                and len(pts) >= 10
            ):
                return revised(self.row, 'active_run', start=max(self.lo, t))
        if any(e['kind'] == 'save' and self.lo <= e['start_ms'] / 1000 < a for e in self.actions):
            return self.row

    def corner(self):
        path, a, side, pts = self.path, self.a, self.side, self.pts
        # For a short corner the receiver sometimes stays on the same
        # track as the kicker. Look for an actual departure from rest.
        for run in self.controlled:
            if path.side(run[0]) != side or path.edge(run[0]) > 0.4 or not confirmed(run, path.meta['fps']):
                continue
            if not (
                1 < a - run[0]['ts'] and a - run[-1]['ts'] <= 1.2 and overlaps(run[0]['ts'], a, self.period['stops'])
            ):
                continue
            origin = launch(path, [q for q in run if distance(run[0], q) < 0.55])
            t = origin['ts']
            if (
                t - run[0]['ts'] >= 0.5
                and a - t >= 1
                and distance(origin, run[-1]) > 1.5
                and path.edge(run[-1]) > path.edge(origin) + 0.4
                and distance(run[-1], pts[-1]) < 2
                and path.side(pts[-1]) == side
                and self.clear(t)
                and self.clean(t)
            ):
                return revised(self.row, 'incoming_pass', start=t)
        # A corner played backwards can travel past a defender. Require
        # measurements approaching the receiver, not just the two endpoints.
        if path.side(pts[-1]) == side and path.edge(pts[-1]) > 3:
            for start, end in self.period['stops']:
                if not 1 < a - end < 3.5 or end < self.lo or not (self.clear(end) and self.clean(end)):
                    continue
                base = path.window(max(self.lo, start, end - 1.25), end)
                corner = [
                    q
                    for q in base
                    if path.edge(q) > -0.4
                    and abs(q['x_m'] - (path.meta['length'] - self.goal)) < 1.6
                    and min(q['y_m'], path.meta['width'] - q['y_m']) < 1.2
                ]
                if len(corner) < 6 or distance(corner[0], corner[-1]) > 0.55 or end - corner[-1]['ts'] > 0.6:
                    continue
                d = distance(corner[-1], pts[-1])
                arrivals = [
                    q
                    for q in pts
                    if end <= q['ts'] < a - 0.3
                    and path.side(q) in (None, side)
                    and distance(q, corner[-1]) + distance(q, pts[-1]) <= d + 1.5
                ]
                if d > 8 and any(
                    distance(q, pts[-1]) < 3
                    and distance(arrivals[0], q) > 3
                    and distance(q, arrivals[0]) < 25 * (q['ts'] - arrivals[0]['ts']) + 0.8
                    for q in arrivals[4:]
                ):
                    return revised(self.row, 'incoming_pass', start=arrivals[0]['ts'])

    def long_throw(self):
        path, a, side, pts = self.path, self.a, self.side, self.pts
        # If a long throw is lost in the pan, require several measurements
        # near the keeper and a controlled reception well up the pitch.
        distant = [q for q in pts if self.keeper(q) and path.edge(q) >= 0 and q['ts'] <= a - 1.5]
        if (
            len(distant) >= 6
            and distance(distant[0], distant[-1]) >= 1.2
            and distance(distant[-1], pts[-1]) >= 18
            and a - distant[-1]['ts'] <= 3
            and any(
                q['kind'] == 'carry' and q['side'] == side and abs(q['start_ms'] / 1000 - a) < 0.15
                for q in self.actions
            )
            and self.clean(distant[-1]['ts'])
            and self.clear(distant[-1]['ts'])
            and overlaps(distant[0]['ts'], a, self.period['stops'])
        ):
            return revised(self.row, 'keeper_release', start=distant[-1]['ts'])

    def approach(self):
        """Follow measured motion backwards from the receiver at a plausible speed."""
        path, a, side, pts = self.path, self.a, self.side, self.pts
        if path.edge(pts[-1]) < -0.45:
            return None
        pts = [q for q in pts if path.edge(q) >= -0.45]
        if len(pts) < 5 or pts[-1]['ts'] < a - 0.15:
            return None
        last = pts[-1]
        segment = [last]
        for q in reversed(pts[:-1]):
            t = q['ts']
            dt = segment[-1]['ts'] - t
            if dt > 1.5 or distance(segment[-1], q) > dt * 23 + 0.95 or path.side(q) not in (side, None):
                break
            segment.append(q)
        if len(segment) < 6:
            return None
        origin = launch(path, segment[::-1])
        t = origin['ts']
        if a - t < 1 or not self.clear(t) or not self.clean(t):
            return None
        dx = distance(origin, last)
        at_edge = path.edge(origin) < 1.6
        near_stop = overlaps(t - 0.8, a, self.period['stops'])
        on_team = [q for q in segment if path.side(q) == side and t <= q['ts'] < a - 0.3]
        flight = [
            q for q in segment if q['ts'] > t and 0.25 * dx < distance(q, origin) < 0.75 * dx and path.edge(q) > 1.5
        ]
        if (
            at_edge
            and dx >= 5
            and dx / (a - t) >= 3
            and path.edge(last) > 1.5
            and len(flight) >= 3
            and len(on_team) >= 2
            and a - t <= 3
        ):
            return revised(self.row, 'incoming_pass', start=t)
        if (
            near_stop
            and dx >= 2
            and (abs(last['x_m'] - self.goal) > 4 or dx > 4)
            and not any(self.keeper(q) for q in segment if q['ts'] >= t)
            and a - t <= 5
            and len(on_team) >= 8
            and not self.keeper(origin)
            and a - t <= self.row['end'] - a
            and all(path.edge(q) >= -0.45 for q in path.window(t, a))
            and path.edge(origin) > 0.5
            and (
                len(on_team) >= 0.2 * (a - t) * path.meta['fps']
                or any(confirmed(g, path.meta['fps']) and g[0]['ts'] >= t for g in self.controlled)
            )
        ):
            return revised(self.row, 'active_run', start=t)
        return None


def missing_play(path, period, actions, lo, hi):
    """Find sustained in-court control and a pass inside an estimated stop."""
    if hi - lo < 1.6 or not overlaps(lo, hi, period['stops']):
        return
    for run in stable_control(path.window(lo, hi)):
        side = path.side(run[0])
        a, b = run[0]['ts'], run[-1]['ts']
        if (
            not side
            or not confirmed(run, path.meta['fps'])
            or not overlaps(a, b, period['stops'])
            or min(map(path.edge, run)) < 1
        ):
            continue
        if b - a >= 1.8 and distance(run[0], run[-1]) >= 3 and distance(run[0], run[-1]) / (b - a) > 1:
            flight = path.window(b, min(b + 1, hi))
            if (
                len(flight) >= 5
                and all(path.side(q) in (None, side) and path.edge(q) > 0 for q in flight)
                and all(
                    y['ts'] - x['ts'] <= 0.5 and distance(x, y) <= 25 * (y['ts'] - x['ts']) + 0.8
                    for x, y in zip(flight, flight[1:])
                )
                and distance(flight[0], flight[-1]) > 5
                and not overlaps(a, flight[-1]['ts'], path.meta['replays'])
                and not any(
                    a <= q['start_ms'] / 1000 < flight[-1]['ts']
                    and (q['side'] != side or q['kind'] in ('shot', 'turnover'))
                    for q in actions
                )
            ):
                return a, flight[-1]['ts'], side, 'active_run'


def refine_releases(rows, samples, meta, number, period, side_map, actions, state=None):
    """Keep v6 lineage, correct boundaries and recover play inside false stops."""
    path = BallPath(samples, meta, side_map)
    directions = {e['side']: e['direction'] for e in actions}
    rows = reconcile(rows, path, period, actions)
    result = []
    for e in [*rows, None]:
        lo = result[-1]['end'] if result else period['span'][0]
        row = Reception(e, path, period, actions, lo, directions[e['side']], state).revise() if e else None
        addition = missing_play(path, period, actions, lo, row['start'] if row else period['span'][1])
        if addition:
            a, b, side, method = addition
            key = f'{number}-live-{round(1000 * a)}'
            result.append(
                dict(
                    id=key,
                    period=number,
                    side=side,
                    start=a,
                    end=b,
                    v7=method,
                    edits=[method],
                    contact_reason='',
                    inferred=True,
                    sources=[key],
                    deflections=[],
                    actions=[],
                    boundary='gap',
                )
            )
        if row:
            result.append(row)
    return extend(result, path, period, actions)
