"""Refine team sequences using measured ball paths. No protocol or reference labels."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control

if TYPE_CHECKING:
    from aifootball.analytics.tactics import Episode


@dataclass
class Segment:
    episode: 'Episode'
    sources: list[int]
    deflections: list[int]
    edits: list[str] = field(default_factory=list)
    reason: str = ''


def decisive(p):
    return any(
        e['kind'] in ('shot', 'interception', 'pickup', 'save') or (e['kind'] == 'pass' and e.get('success'))
        for e in p.evidence
    )


class BallPath:
    def __init__(self, samples, meta, side_map):
        self.rows = [x for x in samples if not x['interpolated']]
        self.times = [r['ts'] for r in self.rows]
        self.meta = meta
        self.side_map = side_map

    def window(self, a, b):
        return self.rows[bisect_left(self.times, a) : bisect_right(self.times, b)]

    def edge(self, r):
        return min(r['x_m'], self.meta['length'] - r['x_m'], r['y_m'], self.meta['width'] - r['y_m'])

    def side(self, r):
        return self.side_map.get(r['team'])

    def live(self, a, b):
        if overlaps(a, b, self.meta['replays']):
            return False
        path = self.window(a, b)
        return bool(path) and min(map(self.edge, path)) >= 0

    def approach(self, p, limit):
        # A pass may already be travelling before a receiver is identified.
        # Only follow it backwards through visible, uncontested motion.
        if any(
            e['kind'] in ('interception', 'pickup', 'turnover') and e['start_ms'] < 1000 * (p.start + 0.4)
            for e in p.evidence
        ):
            return p.start
        path = self.window(max(limit, p.start - 1.6), p.start + 0.15)
        if not path or path[-1]['ts'] < p.start - 0.1:
            return p.start
        origin = last = path[-1]
        if self.edge(origin) < 0 or self.side(origin) not in (p.side, None):
            return p.start
        for row in reversed(path[:-1]):
            dt = last['ts'] - row['ts']
            if (
                dt > 0.35
                or distance(row, last) > 25 * dt + 0.8
                or self.side(row) not in (None, p.side)
                or self.edge(row) < 0
                or overlaps(row['ts'], p.start, self.meta['replays'])
            ):
                break
            last = row
        if p.start - last['ts'] < 0.2 or distance(last, origin) < 1.5:
            return p.start
        return last['ts']

    def tail(self, p, limit):
        """Keep a pass in the team sequence until reception, loss or disappearance."""
        end = p.end
        path = self.window(end - 0.22, min(limit, end + 2.2))
        if not path or path[0]['ts'] > end + 0.12:
            return end
        origin = path[0]
        # Across cuts a new detection may start on the very last frame of a pass.
        previous = self.window(end - 0.85, origin['ts'])
        if len(previous) > 1 and distance(previous[-2], origin) > 6:
            return end
        last = origin
        if self.edge(origin) < 0 or self.side(origin) not in (p.side, None):
            return end
        for row in path[1:]:
            dt = row['ts'] - last['ts']
            if (
                dt > 0.7
                or distance(last, row) > dt * 25 + 1
                or self.edge(row) < 0
                or self.side(row) not in (None, p.side)
                or overlaps(end, row['ts'], self.meta['replays'])
            ):
                break
            if row['ts'] > end and (self.side(row) == p.side or distance(origin, row) > 1.0):
                end = row['ts']
            last = row
        return end if end - p.end >= 0.25 and distance(origin, last) >= 1 else p.end


def hidden_runs(path, pieces):
    """Controls dropped in a CV stoppage, grouped only if the ball keeps moving."""
    ends = [s.episode.end for s in pieces]
    clusters = []
    for run in stable_control(path.rows):
        if not confirmed(run, path.meta['fps']) or path.side(run[0]) is None:
            continue
        a, b = run[0]['ts'], run[-1]['ts']
        i = bisect_left(ends, a)
        if i < len(pieces) and pieces[i].episode.start <= b:
            continue
        if overlaps(a, b, path.meta['replays']) or min(map(path.edge, run)) < 0:
            continue
        side = path.side(run[0])
        if clusters:
            j, team, runs = clusters[-1]
            last = runs[-1][-1]
            if (
                j == i
                and team == side
                and a - last['ts'] <= 2.75
                and path.live(last['ts'], a)
                and not any(path.side(r) not in (None, side) for r in path.window(last['ts'], a))
            ):
                runs.append(run)
                continue
        clusters.append((i, side, [run]))
    return clusters


def restore_control(pieces, path, number, period, actions, state):
    import polars as pl

    from aifootball.analytics.tactics import Episode

    additions = []
    field = state.filter(pl.col('role') == 'player', ~pl.col('interpolated')).select('ts', 'speed')
    for i, side, runs in hidden_runs(path, pieces):
        a, b = runs[0][0]['ts'], runs[-1][-1]['ts']
        left = pieces[i - 1] if i else None
        right = pieces[i] if i < len(pieces) else None
        candidates = []
        if left and left.episode.side == side and left.episode.boundary != 'opponent':
            candidates.append((a - left.episode.end, left.episode.end, b, left))
        if right and right.episode.side == side:
            candidates.append((right.episode.start - b, a, right.episode.start, right))
        moving = max(distance(r[0], r[-1]) for r in runs)
        speed = field.filter(pl.col('ts').is_between(a, b))['speed'].median()
        if speed is None or speed < 0.8:
            continue
        if candidates:
            gap, lo, hi, neighbor = min(candidates, key=lambda x: x[0])
            traversed = path.window(lo, hi)
            if (
                not neighbor.reason
                and 0 <= gap <= 2
                and hi - lo <= 4
                and moving >= 1.2
                and (neighbor is left or neighbor.episode.end - neighbor.episode.start < 7)
                and min(map(path.edge, traversed)) >= 0.2
                and not overlaps(lo, hi, path.meta['replays'])
                and not any(path.side(r) not in (None, side) for r in traversed)
                and not any(
                    e['kind'] in ('shot', 'save', 'turnover', 'interception') and lo <= e['start_ms'] / 1000 <= hi
                    for e in actions
                )
            ):
                p = neighbor.episode
                if neighbor is left:
                    p.end = b
                    neighbor.edits.append('recovered_end')
                else:
                    p.start = a
                    neighbor.edits.append('recovered_start')
                p.controls += len(runs)
                continue
        if len(runs) < 2 or b - a < 2 or moving < 0.65:
            continue
        points = [s for r in runs for s in (r[0], r[-1])]
        if max(distance(points[0], s) for s in points) < 4 or len({s['track_id'] for s in points}) < 2:
            continue
        # Returning the ball to the centre after a goal can look like several passes.
        # Require a substantial, active neighbour before crossing an inferred pause.
        if not any(
            not n.reason and n.episode.end - n.episode.start >= 2 and 0 <= g <= 2.25 for g, _, _, n in candidates
        ):
            continue
        if not overlaps(a, b, period['stops']):
            continue
        additions.append(
            Segment(Episode(number, side, a, b, controls=len(runs), boundary='stop'), [], [], ['recovered_run'])
        )
    result = []
    for part in sorted(pieces + additions, key=lambda s: s.episode.start):
        p = part.episode
        if result and (not part.sources or not result[-1].sources) and not (part.reason or result[-1].reason):
            prior = result[-1]
            left = prior.episode
            if (
                left.side == p.side
                and 0 <= p.start - left.end <= 2.25
                and path.live(left.end, p.start)
                and not any(
                    e['kind'] in ('shot', 'interception', 'turnover', 'pickup', 'save')
                    and left.end - 0.25 <= e['start_ms'] / 1000 <= p.start + 0.25
                    for e in actions
                )
                and not any(path.side(r) not in (None, p.side) for r in path.window(left.end + 0.12, p.start - 0.12))
            ):
                prior.sources.extend(part.sources)
                prior.deflections.extend(part.deflections)
                prior.edits.extend(['resume', *part.edits])
                left.end = p.end
                left.controls += p.controls
                left.boundary = p.boundary
                left.evidence.extend(p.evidence)
                continue
        result.append(part)
    return [s for s in result if s.sources]


def combine(pieces, path, actions, stops):
    """Keep distinct actions. A short challenge may interrupt two same-side observations."""
    result = []
    for part in pieces:
        right = part.episode
        if not result:
            result.append(part)
            continue
        mid = None
        if result[-1].episode.side == right.side:
            prior = result[-1]
        elif len(result) >= 2 and result[-2].episode.side == right.side:
            prior, mid = result[-2:]
            p = mid.episode
            if p.end - p.start > 1.2 or mid.reason or decisive(p) or p.controls > 1 or p.boundary != 'opponent':
                result.append(part)
                continue
        else:
            result.append(part)
            continue
        left = prior.episode
        a, b = left.end, right.start
        obs = path.window(a, b)
        if (
            prior.reason
            or part.reason
            or b - a > 3.0
            or min(left.end - left.start, right.end - right.start) < 0.6
            or max(left.end - left.start, right.end - right.start) < 2
            or (
                not mid
                and left.boundary == 'opponent'
                and any(
                    e['kind'] == 'pass' and e.get('success') is False and e['start_ms'] >= 1000 * (a - 1)
                    for e in left.evidence
                )
            )
            or not left.controls
            or not right.controls
            or not path.live(a, b)
            or len(obs) < 5
            or min(map(path.edge, obs)) < 0.25
            or any(min(b, y) - max(a, x) > 0.6 for x, y in stops if y - x >= 3)
            or any(
                e['kind'] in ('shot', 'save', 'interception', 'pickup', 'shot_block')
                and a - 0.6 <= e['start_ms'] / 1000 <= b + 0.25
                for e in actions
            )
        ):
            result.append(part)
            continue
        if any(distance(x, y) > 2.5 or y['ts'] - x['ts'] > 0.55 for x, y in zip(obs, obs[1:])):
            result.append(part)
            continue
        opposite = [x for x in obs if path.side(x) not in (None, left.side)]
        if len(opposite) > 0.65 * path.meta['fps'] or distance(obs[0], obs[-1]) < 1.2:
            result.append(part)
            continue
        if mid:
            result.pop()
            prior.deflections.extend(mid.sources + mid.deflections)
        prior.edits.extend(['challenge' if mid else 'continued', *part.edits])
        left.end = right.end
        left.boundary = right.boundary
        left.controls += right.controls
        left.evidence.extend(right.evidence)
        prior.sources.extend(part.sources)
        prior.deflections.extend(part.deflections)
    return result


def suspect_keepers(state, period, meta, actions):
    """Field labels anchored at the goal their team attacks can be wrong."""
    import polars as pl

    tracks = state.filter(pl.col('ts').is_between(*period['span']), ~pl.col('interpolated'))
    suspects = set()
    for team in {e['team'] for e in actions}:
        right = next(e['direction'] for e in actions if e['team'] == team) == 'right'
        f = tracks.with_columns(
            depth=meta['length'] - pl.col('x_m') if right else pl.col('x_m'),
            lateral=(pl.col('y_m') - meta['width'] / 2).abs(),
        )
        roles = f.filter(pl.col('role') == 'goalkeeper', pl.col('depth') < 5)
        candidates = (
            f.filter(pl.col('team') == team, pl.col('role') == 'player')
            .group_by('track_id')
            .agg(
                pl.col('ts').min().alias('a'),
                pl.col('ts').max().alias('b'),
                pl.col('depth', 'lateral').median(),
                pl.col('depth').quantile(0.9).alias('deep'),
                pl.len(),
            )
            .filter(
                pl.col('depth') < 4, pl.col('deep') < 6.5, pl.col('lateral') < 3.5, pl.col('len') >= 1.5 * meta['fps']
            )
        )
        for r in candidates.iter_rows(named=True):
            if roles.filter(pl.col('ts').is_between(r['a'], r['b'])).is_empty():
                suspects.add(r['track_id'])
    return suspects


def keeper_conflicts(pieces, path, suspects):
    result = []
    skip_next = False
    for i, part in enumerate(pieces):
        if skip_next:
            skip_next = False
            continue
        p = part.episode
        owners = [s['track_id'] for s in path.window(p.start, p.end) if s['team']]
        if not decisive(p) and len(owners) >= 5 and all(k in suspects for k in owners):
            part.reason = 'keeper_conflict'
            if result and i + 1 < len(pieces):
                left = result[-1].episode
                right = pieces[i + 1].episode
                if (
                    not result[-1].reason
                    and left.side == right.side != p.side
                    and p.start - left.end < 0.5
                    and right.start - p.end < 0.5
                    and p.end - p.start < 3
                    and path.live(left.end, right.start)
                    and not any(e['kind'] == 'shot' for e in left.evidence)
                ):
                    left.end = right.end
                    left.evidence.extend(right.evidence)
                    left.boundary = right.boundary
                    left.controls += right.controls
                    prior = result[-1]
                    prior.edits.append('keeper_return')
                    prior.deflections.extend(part.sources + part.deflections + pieces[i + 1].deflections)
                    prior.sources.extend(pieces[i + 1].sources)
                    skip_next = True
                    continue
        result.append(part)
    return result


def refine_possessions(groups, samples, meta, number, period, side_map, actions, state):
    path = BallPath(samples, meta, side_map)
    pieces = [Segment(replace(p, evidence=list(p.evidence)), list(ids), list(drops)) for p, ids, drops in groups]
    pieces = keeper_conflicts(pieces, path, suspect_keepers(state, period, meta, actions))
    pieces = combine(pieces, path, actions, period['stops'])
    pieces = restore_control(pieces, path, number, period, actions, state)
    for i, s in enumerate(pieces):
        p = s.episode
        if s.reason:
            continue
        if p.end - p.start <= 1 and not decisive(p) and p.controls <= 1:
            s.reason = 'short_contact'
            continue
        short_unobserved = not p.controls and p.end - p.start < 2
        lower = pieces[i - 1].episode.end if i else period['span'][0]
        after_shot = any(
            e['kind'] in ('shot', 'save', 'shot_block') and p.start - 3 <= e['start_ms'] / 1000 <= p.start
            for e in actions
        )
        if not after_shot and p.start - lower > 0.4 and not overlaps(p.start - 0.5, p.start, period['stops']):
            start = path.approach(p, lower)
            if start < p.start:
                p.start = start
                s.edits.append('reception')
        limit = pieces[i + 1].episode.start if i + 1 < len(pieces) else period['span'][1]
        if p.boundary == 'opponent' and not p.evidence:
            continue
        if short_unobserved or (
            p.evidence and p.evidence[-1]['kind'] == 'carry' and p.evidence[-1].get('success') is False
        ):
            continue
        limit = min(
            [limit]
            + [
                e['start_ms'] / 1000
                for e in actions
                if e['kind'] in ('turnover', 'shot', 'save', 'recovery', 'interception')
                and p.end - 0.1 <= e['start_ms'] / 1000 <= p.end + 2.2
            ]
        )
        if limit > p.end and not any(
            e['kind'] in ('shot', 'turnover') and e['start_ms'] >= 1000 * (p.end - 1) for e in p.evidence
        ):
            end = path.tail(p, limit)
            if end > p.end:
                p.end = end
                s.edits.append('flight')
    return pieces
