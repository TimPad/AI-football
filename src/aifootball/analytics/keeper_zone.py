"""Where each track actually plays, including keepers classified as outfield players."""

from collections import Counter, defaultdict
from math import hypot

import polars as pl

from aifootball.analytics.periods import in_period
from aifootball.perception.teams import defending_sides


def zone_evidence(state, spans, index, length, width, replays):
    """Count only direct, live observations. Orient each half independently."""
    evidence = []
    for period, span in enumerate(spans, 1):
        half = in_period(state, [span])
        sides = defending_sides(half)
        if not sides:
            continue
        direct = half.filter(~pl.col('interpolated') & pl.col('role').is_in(['player', 'goalkeeper']))
        for a, b in replays:
            direct = direct.filter(~pl.col('ts').is_between(a, b))
        for team, gx in zip(sides, (0.0, length), strict=True):
            depth = pl.col('x_m') if gx == 0 else length - pl.col('x_m')
            close = depth.is_between(-1.5, 6.0) & ((pl.col('y_m') - width / 2).abs() < 4)
            part = direct.filter(pl.col('team') == team)
            counts = part.group_by('track_id').agg(pl.len().alias('frames'), close.sum().alias('near'))
            for tid, total, near in counts.sort('track_id').iter_rows():
                if tid in index and index[tid]['team'] == team:
                    evidence.append(dict(period=period, team=team, track_id=tid, frames=total, near=near))
    return evidence


def locate_saves(rows, state, zones, index, length, width):
    """Return additional track evidence for existing saves, never create a second save."""
    by_half = defaultdict(dict)
    for z in zones:
        if z['frames'] >= 30:
            by_half[z['period'], z['team']][z['track_id']] = z['near'] / z['frames']
    pending = Counter(
        (r['period'], r['team'], r['start_ms'])
        for r in rows
        if r['kind'] == 'save' and not r['excluded'] and r['track_id'] is None
    )
    out = []
    for r in rows:
        if r['kind'] != 'save' or r['excluded'] or r['track_id'] is not None or r['direction'] == 'unknown':
            continue
        if pending[r['period'], r['team'], r['start_ms']] != 1:
            continue
        t = r['start_ms'] / 1000
        gx = 0.0 if r['direction'] == 'right' else length
        nearby = state.filter((pl.col('ts') - t).abs() <= 0.10).filter(
            ~pl.col('interpolated') & (pl.col('team') == r['team'])
        )
        scores = by_half[r['period'], r['team']]
        options = []
        for (tid,), sub in nearby.group_by('track_id'):
            if scores.get(tid, 0) < 0.90 or not any(a <= t < b for a, b in index[tid]['intervals']):
                continue
            x, y = sub['x_m'].median(), sub['y_m'].median()
            on_goal = hypot(x - gx, y - width / 2)
            dist = None if r['start_xy'] is None else hypot(x - r['start_xy'][0], y - r['start_xy'][1])
            if on_goal <= 6.5 and (dist is None or dist <= 2.5):
                options.append(tid)
        if len(options) != 1:
            continue
        out.append(dict(period=r['period'], team=r['team'], at_ms=r['start_ms'], track_id=options[0]))
    return out
