"""Reproduce the v6 baseline and validate v7 on the same recordings."""

import argparse
from pathlib import Path

from scripts.live_review import process
from scripts.missed_review import report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v6'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v7'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, releases=True)
    if any(args.out.glob('*-fn.csv')):
        report(args.baseline, args.cache, args.out)
