"""Paired v7/v8 evaluation and independent timing audit of the selected video windows."""

import argparse
from pathlib import Path

from scripts.live_review import process
from scripts.possession_diagnosis import read_csv
from scripts.possession_edges import report
from scripts.possession_viewer import write_edge_viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v7'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v8'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, restarts=True)
    if any(args.out.glob('*-edges.csv')):
        print('edges', report(args.baseline, args.cache, args.out)[0])
        write_edge_viewer(args.out, args.cache, read_csv(args.out / 'edges.csv'))


if __name__ == '__main__':
    main()
