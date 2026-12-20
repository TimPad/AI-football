"""Reproduce the v10 baseline and score v11 on frozen labels and newly timed video intervals."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.contest_edges import report
from scripts.live_review import process
from scripts.possession_diagnosis import read_csv
from scripts.possession_viewer import write_edge_viewer
from scripts.tactical_review import write_csv


def score_timings(verified):
    """Use only the same surviving intervals for the paired error statistics."""
    timings = []
    for r in verified:
        if r['after'] in ('contact', 'FN') or r['verdict'] != 'real':
            continue
        if not (r.get('live_start') and r.get('live_end')):
            if r['extent'] in ('ok', 'partial') or r.get('live_start') or r.get('live_end'):
                raise ValueError(f'Missing times for {r["case_id"]}')
            continue
        a, b = float(r['live_start']), float(r['live_end'])
        if not 0 <= a < b or not isfinite(b):
            raise ValueError(f'Invalid video times for {r["case_id"]}')
        row = {k: r[k] for k in ('match', 'case_id', 'side', 'team', 'methods', 'live_start', 'live_end')}
        for version, prefix in [('v10', 'before_'), ('v11', '')]:
            start, end = r[prefix + 'start'], r[prefix + 'end']
            if bool(start) != bool(end):
                raise ValueError(f'Partial prediction for {r["case_id"]}')
            if (version == 'v11' or start) and (
                not start or not 0 <= float(start) < float(end) or not isfinite(float(end))
            ):
                raise ValueError(f'Invalid prediction for {r["case_id"]}')
            row[f'{version}_start'] = start
            row[f'{version}_end'] = end
            row[f'{version}_start_error'] = round(abs(float(start) - a), 6) if start else ''
            row[f'{version}_end_error'] = round(abs(float(end) - b), 6) if end else ''
            row[f'{version}_within_half'] = (
                int(max(row[f'{version}_start_error'], row[f'{version}_end_error']) <= 0.5) if start else ''
            )
        if (row['v11_within_half'] == 1) != (r['extent'] == 'ok'):
            raise ValueError(f'Check timing verdict for {r["case_id"]}')
        timings.append(row)
    paired = [r for r in timings if r['v10_start']]
    summary = []
    for version in ('v10', 'v11'):
        if not paired:
            break
        summary.append(
            dict(
                version=version,
                paired=len(paired),
                within_half=sum(r[f'{version}_within_half'] for r in paired),
                start_mae=round(mean(r[f'{version}_start_error'] for r in paired), 4),
                end_mae=round(mean(r[f'{version}_end_error'] for r in paired), 4),
            )
        )
    return timings, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v10'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v11'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, boundaries=True)
    print('edges', report(args.baseline, args.cache, args.out, v11=True)[0])
    write_edge_viewer(args.out, args.cache, read_csv(args.out / 'edges.csv'), v10=True, v11=True)
    if (args.out / 'video_checks.csv').exists():
        timings, summary = score_timings(read_csv(args.out / 'verified.csv'))
        if timings:
            write_csv(args.out / 'timings.csv', timings)
        if summary:
            write_csv(args.out / 'timing_summary.csv', summary)
        print('timings', summary)


if __name__ == '__main__':
    main()
