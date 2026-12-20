"""Paired v5/v6 comparison on the same tracks, events and reference intervals."""

import argparse
from pathlib import Path

from scripts.live_review import process


def contested(cases, current):
    """Focus playback on the challenge, retaining the full episode for scoring."""
    index = {r['id']: r for r in current}
    for case in cases:
        row = index.get(case['case_id'].removeprefix(case['match'] + '-'), {})
        evidence = row.get('contest', {})
        a, b = case['focus_start'], case['focus_end']
        if case['method'] == 'take':
            a, b = (
                sorted((case['end'], case['before_end'])) if case['before_end'] != '' else (case['start'], case['end'])
            )
        elif case['method'] == 'escape':
            a, b = case['start'], case['end']
        elif b <= a or (case['method'] in ('shield', 'shirt') and len(case['old_ids'].split()) == 2):
            a = case['start']
            b = case['before_start'] or case['end']
        yield dict(
            case,
            focus_start=a,
            focus_end=b,
            split_from=row.get('split_from', ''),
            evidence_start=evidence.get('start', ''),
            evidence_end=evidence.get('end', ''),
            observations=evidence.get('frames', 0),
            clear=evidence.get('clear', 0),
            crowded=evidence.get('crowded', 0),
            colour=evidence.get('colour', 0),
            tracks=' '.join(map(str, evidence.get('tracks', []))),
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v5'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v6'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, crowded=True)
