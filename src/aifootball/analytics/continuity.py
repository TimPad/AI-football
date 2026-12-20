"""Second pass over possession intervals. Never change the underlying ball owners or action ledger."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from math import hypot


def overlaps(start, end, windows):
    return any(start < b and end >= a for a, b in windows)


def stable_control(samples):
    """Sustained team evidence. Interpolated positions never set either endpoint."""
    run = []
    for row in samples:
        if row['interpolated'] or not row['team']:
            continue
        if run and (row['team'] != run[-1]['team'] or row['ts'] - run[-1]['ts'] > 0.170001):
            yield run
            run = []
        run.append(row)
    if run:
        yield run


def confirmed(run, fps):
    duration = run[-1]['ts'] - run[0]['ts']
    return len(run) >= 5 and duration >= 0.299999 and len(run) >= 0.6 * (duration * fps + 1) - 1e-6


def distance(a, b):
    return hypot(a['x_m'] - b['x_m'], a['y_m'] - b['y_m'])


def join_fragments(episodes, samples, meta, period, side_map, actions=()):
    """Return original row indices alongside the joined intervals, including discarded deflections."""
    times = [b['ts'] for b in samples]

    def measured(a, b):
        return [s for s in samples[bisect_left(times, a) : bisect_right(times, b)] if not s['interpolated']]

    def edge(b):
        return min(b['x_m'], meta['length'] - b['x_m'], b['y_m'], meta['width'] - b['y_m'])

    def blocked(a, b, side):
        return overlaps(a, b, meta['replays']) or any(
            e['side'] != side
            and (
                e['kind'] in ('shot', 'interception', 'pickup', 'save', 'shot_block')
                or (e['kind'] == 'pass' and e.get('success'))
            )
            and a <= e['start_ms'] / 1000 <= b
            for e in actions
        )

    # A pause inferred from the movement of the players can also cover live
    # play. Extend one neighbouring possession only with moving, measured
    # control. Never generate an extra possession solely inside a pause.
    # The temporary extensions are evidence inside a gap only. The first
    # and last boundaries of each emitted group stay exactly as observed.
    original = episodes
    episodes = [replace(e) for e in original]
    starts = [e.start for e in episodes]
    for run in stable_control(samples):
        a, b = run[0]['ts'], run[-1]['ts']
        if not confirmed(run, meta['fps']) or distance(run[0], run[-1]) < 1.2 or min(map(edge, run)) < 0.25:
            continue
        i = bisect_left(starts, a)
        if (i and episodes[i - 1].end >= a) or (i < len(episodes) and episodes[i].start <= b):
            continue
        side = side_map[run[0]['team']]
        options = []
        if i and episodes[i - 1].side == side and episodes[i - 1].boundary != 'opponent':
            options.append((a - episodes[i - 1].end, i - 1))
        if i < len(episodes) and episodes[i].side == side:
            options.append((episodes[i].start - b, i))
        if not options:
            continue
        gap, index = min(options)
        candidate = episodes[index]
        lo, hi = (candidate.end, b) if index < i else (a, candidate.start)
        if gap > 2.25 or hi - lo > 4 or blocked(lo, hi, side):
            continue
        obs = measured(lo, hi)
        if any(edge(r) < 0 or (r['team'] and side_map[r['team']] != side) for r in obs):
            continue
        candidate.start = min(a, candidate.start)
        candidate.end = max(b, candidate.end)

    def bridge(i, j, deflection=False):
        before, after = original[i], original[j]
        left, right = episodes[i], episodes[j]
        start, end = before.end, after.start
        shortest = min(before.end - before.start, after.end - after.start)
        if (
            end - start > 6
            or before.boundary == 'period'
            or blocked(start - 0.25, end, before.side)
            or not (before.controls or after.controls)
        ):
            return False
        if end - start > 2 and (shortest < 1 or not after.controls):
            return False
        if deflection and not (before.controls and after.controls):
            return False
        recent = [e for e in before.evidence if e['start_ms'] >= 1000 * (start - 1)]
        if any(e['kind'] in ('turnover', 'shot') for e in recent):
            return False
        # A failed pass can be a contested touch, but only bridge it on
        # a short, observed ball path with no large jumps in projection.
        if any(e['kind'] == 'pass' and e.get('success') is False for e in recent):
            path = measured(start, end)
            if end - start > 1 or len(path) < 5 or any(distance(x, y) > 2.5 for x, y in zip(path, path[1:])):
                return False
        if deflection and shortest < 0.5 and not any(e['kind'] == 'pass' and e.get('success') for e in recent):
            return False
        if before.boundary == 'opponent' and not deflection and not recent and end - start < 1.5:
            # Lost control without an outgoing pass or a measured deflection.
            return False
        a, b = left.end, right.start
        if b - a > 4.8 or left.period != right.period:
            return False
        if any(e['kind'] in ('interception', 'pickup') and e['start_ms'] <= 1000 * (b + 0.25) for e in right.evidence):
            return False
        gap = measured(a - 0.2, b + 0.2)
        if not gap or any(edge(row) < 0 for row in gap) or not measured(start, end):
            return False
        inside = measured(a + 0.01, b - 0.01)
        same = []
        for run in stable_control(inside):
            if not confirmed(run, meta['fps']):
                continue
            if side_map[run[0]['team']] != left.side:
                if (
                    not deflection
                    or run[0]['ts'] < original[i + 1].start - 0.17
                    or run[-1]['ts'] > original[i + 1].end + 0.17
                ):
                    return False
            elif distance(run[0], run[-1]) >= 0.55:
                same.append(run)
        if b - a <= 1.5 and left.boundary != 'stop':
            return True
        if min(edge(gap[0]), edge(gap[-1])) < 0.45 or any(edge(row) < 0.25 for row in inside):
            return False
        # A long camera gap or a static ball at a restart is not continuing play.
        if len(inside) < 5:
            return False
        ts = [a] + [r['ts'] for r in inside] + [b]
        missing = max(y - x for x, y in zip(ts, ts[1:]))
        if missing > 2:
            return False
        for i, s in enumerate(inside):
            last = bisect_left(ts, s['ts'] + 1) - 1
            if (
                last < len(inside)
                and last - i >= meta['fps'] * 0.6
                and max(distance(s, t) for t in inside[i : last + 1]) < 0.6
            ):
                return False
        if any(y - x > 5 and min(b, y) - max(a, x) >= 1 for x, y in period['stops']):
            return False
        if left.boundary == 'stop' and not same and (missing > 1.3 or min(map(edge, inside)) < 0.5):
            return False
        return bool(same) or distance(gap[0], gap[-1]) > 2

    def deflected(e):
        if e.end - e.start > 1.05 or e.boundary != 'opponent':
            return False
        if any(v['kind'] not in ('recovery', 'carry', 'pass') or v.get('success') for v in e.evidence):
            return False
        # Control by a stationary receiver, a completed action or a change of ball
        # direction are reasons to keep even short possessions.
        observations = measured(e.start, e.end)
        if len(observations) < 4:
            return False
        travelled = distance(observations[0], observations[-1])
        if travelled < max(1.2, 4 * (e.end - e.start)):
            return False
        return travelled >= 0.8 * sum(distance(x, y) for x, y in zip(observations, observations[1:]))

    groups = []
    for i, episode in enumerate(original):
        if groups and original[groups[-1][0][-1]].side == episode.side and bridge(groups[-1][0][-1], i):
            groups[-1][0].append(i)
        elif (
            len(groups) >= 2
            and len(groups[-1][0]) == 1
            and original[i - 1].side != episode.side == original[i - 2].side
            and original[i - 2].boundary == 'opponent'
            and deflected(original[i - 1])
            and bridge(i - 2, i, True)
        ):
            groups.pop()
            groups[-1][0].append(i)
            groups[-1][1].append(i - 1)
        else:
            groups.append(([i], []))

    result = []
    for indices, dropped in groups:
        last = original[indices[-1]]
        combined = replace(
            original[indices[0]],
            end=last.end,
            boundary=last.boundary,
            controls=sum(original[i].controls for i in indices),
            evidence=[e for i in indices for e in original[i].evidence],
        )
        result.append((combined, indices, dropped))
    return result
