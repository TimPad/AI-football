"""Paired hold-out check on direct observations from the four tactical videos.

The benchmark hides complete runs between two retained samples. Original ownership
may include hysteresis through hidden frames. Reassign visible samples only, based
on independently tracked players in that frame. No reference labels are used.
"""

import argparse
from collections import Counter
from math import hypot
from pathlib import Path
from statistics import mean, median

import polars as pl
from scripts.tactical_review import WINDOWS, read, write_csv

from aifootball.analytics.ball_gaps import fill_gaps
from aifootball.analytics.continuity import distance, overlaps


def hold_out(samples, meta, period, durations=(0.2, 0.4, 0.6, 0.8)):
    """Mask disjoint dense on-court runs without selecting on prediction success."""
    blocked = [*period['stops'], *meta['replays']]
    fps = meta['fps']
    windows = []
    i = 0
    while i < len(samples) - 2:
        a = samples[i]
        # Rotate the lengths at the same clock cadence for all videos.
        duration = durations[int(a['ts'] * 2) % len(durations)]
        n = round(fps * duration)
        j = i + n
        if j >= len(samples):
            i += 1
            continue
        b = samples[j]
        if (
            abs((b['ts'] - a['ts']) * fps - n) > 0.25
            or overlaps(a['ts'], b['ts'], blocked)
            or any(not (0 <= r['x_m'] <= meta['length'] and 0 <= r['y_m'] <= meta['width']) for r in samples[i : j + 1])
        ):
            i += 1
            continue
        windows.append((a, samples[i + 1 : j], b))
        i = j + 1
        while i < len(samples) and samples[i]['ts'] < b['ts'] + 0.3:
            i += 1
    return windows


def visible_only(samples, hidden, state):
    """Derive both anchor hints locally. Drop all precomputed owners before matching."""
    direct = pl.DataFrame(
        [
            {k: r[k] for k in ('frame_id', 'ts', 'x_m', 'y_m', 'interpolated')}
            for r in samples
            if r['frame_id'] not in hidden and not r['interpolated']
        ]
    )
    if not direct.height:
        return []
    players = state.filter(
        ~pl.col('interpolated'), pl.col('role').is_in(['player', 'goalkeeper']), pl.col('team').is_not_null()
    ).select('frame_id', 'team', 'track_id', pl.col('x_m').alias('x'), pl.col('y_m').alias('y'))
    hints = (
        direct.join(players, on='frame_id')
        .with_columns(dist=(pl.col('x') - pl.col('x_m')) ** 2 + (pl.col('y') - pl.col('y_m')) ** 2)
        .filter(pl.col('dist') <= 1.5**2)
        .sort(['frame_id', 'dist', 'track_id'])
        .unique('frame_id', keep='first')
    )
    return direct.join(hints.select('frame_id', 'track_id', 'team'), on='frame_id', how='left').sort('ts').to_dicts()


def evaluate(samples, state, meta, period, side_map, *, prolonged=False):
    samples = [r for r in samples if not r['interpolated']]
    windows = hold_out(samples, meta, period, (1.6, 1.8, 2.0)) if prolonged else hold_out(samples, meta, period)
    hidden = {r['frame_id'] for _, interior, _ in windows for r in interior}
    visible = visible_only(samples, hidden, state)
    reconstructed = fill_gaps(visible, state, meta, period, side_map)
    estimates = {r['frame_id']: r for r in reconstructed}
    for a, interior, b in windows:
        for actual in interior:
            estimated = estimates.get(actual['frame_id'])
            # Use only the anchor timing and frame grid, just as in fill_gaps.
            t = (actual['frame_id'] - a['frame_id']) / (b['frame_id'] - a['frame_id'])
            linear = hypot(*[actual[k] - ((1 - t) * a[k] + t * b[k]) for k in ('x_m', 'y_m')])
            yield dict(
                start=a['ts'],
                delta=b['ts'] - a['ts'],
                moving=distance(a, b) >= 1,
                linear=linear,
                error=distance(actual, estimated) if estimated else None,
                method=estimated['method'] if estimated else '',
            )


def metrics(name, rows, group='all'):
    valid = [r for r in rows if r['error'] is not None]
    counts = Counter(r['method'] for r in valid)

    def statistic(key, fn=mean):
        return round(fn(r[key] for r in valid), 5) if valid else ''

    return dict(
        match=name,
        group=group,
        windows=len({r['start'] for r in rows}),
        restored_windows=len({r['start'] for r in valid}),
        hidden=len(rows),
        restored=len(valid),
        coverage=round(len(valid) / len(rows), 5) if rows else '',
        linear_mean_m=statistic('linear'),
        model_mean_m=statistic('error'),
        linear_median_m=statistic('linear', median),
        model_median_m=statistic('error', median),
        carrier=counts['carrier'],
        long_carrier=counts['long_carrier'],
        motion=counts['motion'],
        linear=counts['linear'],
    )


def process(cache, artifacts, dest):
    table = []
    total = []
    prolonged = []
    for name in WINDOWS:
        meta = read(cache / name / 'input.json')
        side_map = read(artifacts / f'{name}-frozen.json')['side_map']
        state = pl.read_parquet(artifacts / name / 'artifacts/state.parquet')
        control = pl.read_parquet(cache / name / 'control.parquet').sort('ts')
        rows = []
        for i, period in enumerate(meta['periods'], 1):
            samples = control.filter(pl.col('period') == i).to_dicts()
            rows.extend(evaluate(samples, state, meta, period, side_map))
            prolonged.extend(
                dict(r, start=(name, r['start']))
                for r in evaluate(samples, state, meta, period, side_map, prolonged=True)
            )
        table.append(metrics(name, rows))
        total.extend(dict(r, start=(name, r['start'])) for r in rows)
    table.append(metrics('all', total))
    table.append(metrics('all', [r for r in total if r['moving']], 'moving'))
    table.append(metrics('all', [r for r in total if r['delta'] > 0.5], 'longer'))
    table.append(metrics('all', prolonged, 'prolonged'))
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_csv(dest, table)
    for row in table:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--artifacts', type=Path, default=Path('data/evals/auto-ledger-v9'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v5/gap_validation.csv'))
    args = parser.parse_args()
    process(args.cache, args.artifacts, args.out)
