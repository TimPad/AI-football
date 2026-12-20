"""Compare v9 and v10 on the four games and score video timings after inference."""

import argparse
from math import isfinite
from pathlib import Path

from scripts.contest_edges import report
from scripts.live_review import process
from scripts.possession_diagnosis import read_csv
from scripts.possession_viewer import write_edge_viewer
from scripts.tactical_review import write_csv


def score_partials(baseline, dest):
    """Report uncertainty when a hidden final touch straddles the 0.5 s tolerance."""
    previous = {r['case_id']: r for r in read_csv(baseline / 'verified.csv') if r['extent'] == 'partial'}
    current = {r['case_id']: r for r in read_csv(dest / 'verified.csv')}
    timings = read_csv(dest / 'partial_times.csv')
    if not previous or len(timings) != len(previous) or {r['case_id'] for r in timings} != previous.keys():
        raise ValueError('Missing or repeated timing for a previous partial possession')
    results = []
    for row in timings:
        key = row['case_id']
        old = previous[key]
        new = current.get(key)
        if (
            not new
            or row['side'] != old['side']
            or new['side'] != old['side']
            or any(old[f] != new[f'before_{f}'] for f in ('start', 'end'))
        ):
            raise ValueError(f'Original interval changed for {key}')
        a, b, c = (float(row[f]) for f in ('live_start', 'live_end', 'latest_end'))
        if not 0 <= a < b <= c or not isfinite(c):
            raise ValueError(f'Invalid video timing for {key}')
        result = dict(row, team=old['team'])
        for version, r in [('v9', old), ('v10', new)]:
            start, end = float(r['start']), float(r['end'])
            closest = max(abs(start - a), b - end, end - c)
            farthest = max(abs(start - a), abs(end - b), abs(end - c))
            result.update(
                {
                    f'{version}_start': start,
                    f'{version}_end': end,
                    f'{version}_end_min_error': round(max(0, b - end, end - c), 4),
                    f'{version}_end_max_error': round(max(abs(end - b), abs(end - c)), 4),
                    f'{version}_within_half': 'yes' if farthest <= 0.5 else 'no' if closest > 0.5 else 'uncertain',
                }
            )
        results.append(result)
    write_csv(dest / 'partial_scores.csv', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v9'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v10'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, contests=True)
    print('edges', report(args.baseline, args.cache, args.out)[0])
    write_edge_viewer(args.out, args.cache, read_csv(args.out / 'edges.csv'), v9=True, v10=True)
    if (args.out / 'partial_times.csv').exists() and (args.out / 'video_checks.csv').exists():
        score_partials(args.baseline, args.out)


if __name__ == '__main__':
    main()
