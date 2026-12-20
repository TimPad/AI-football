"""Run the v8/v9 comparison for both teams and rescore previously timed video windows."""

import argparse
from pathlib import Path

from scripts.camera_edges import report
from scripts.camera_validation import validate
from scripts.live_review import process
from scripts.possession_diagnosis import read_csv
from scripts.possession_viewer import write_edge_viewer
from scripts.tactical_review import WINDOWS, write_csv


def summarize(dest):
    rows = []
    for match in WINDOWS:
        flights = read_csv(dest / match / 'flights.csv')
        for side in ('home', 'away'):
            selected = [x for x in flights if x['side'] == side]
            measured = [x for x in selected if x['estimated'] == '0']
            rows.append(
                dict(
                    match=match,
                    side=side,
                    flights=len({x['id'] for x in selected}),
                    measured=len(measured),
                    missing_in_control=sum(x['control_frame'] == '0' for x in measured),
                    estimated=len(selected) - len(measured),
                    gaps=sum(a['estimated'] == '0' and b['estimated'] == '1' for a, b in zip(selected, selected[1:])),
                )
            )
    write_csv(dest / 'trajectories.csv', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v8'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v9'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, camera=True)
    summarize(args.out)
    print('interpolation', validate(args.out)[-1])
    if any(args.out.glob('*-gaps.csv')):
        print('edges', report(args.baseline, args.cache, args.out)[0])
        write_edge_viewer(args.out, args.cache, read_csv(args.out / 'edges.csv'), v9=True)


if __name__ == '__main__':
    main()
