"""Convert automatic defence + keeper detector runs to an optional processor input.

Run before packaging, using a private copy of the exact source artifacts.
Automatic predictions only. Never read video verdicts or identity bindings.
"""

import argparse
import csv
import json
from pathlib import Path

from aifootball.analytics.action_evidence import FILE, fingerprint


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def convert(defence, keepers, match, team, spans):
    periods = [[] for _ in spans]

    def emit(row, kind, knock=None, track=None):
        side = team if row['side'] == 'hse' else ('B' if team == 'A' else 'A')
        if row['side'] not in ('hse', 'opponent') or row.get('team', side) != side:
            raise ValueError('Different team mapping')
        idx = int(row['half'].removeprefix('h')) - 1
        if not 0 <= idx < len(spans):
            raise ValueError('Different periods')
        ms = round(float(row['time']) * 1000)
        periods[idx].append(
            dict(kind=kind, team=side, ms=round(float(knock) * 1000) if knock else ms, control_ms=ms, track=track)
        )

    # Only use a personal track from a winning challenge with its own contact evidence.
    # A subsequent control_track_hint can belong to a different player.
    sources = {'v15': 'v15/new.tsv', 'v18': 'v18/features.tsv', 'v22_team': 'v22/features.tsv'}
    features = {
        (src, r['id']): r
        for src, path in sources.items()
        for r in records(defence / 'special' / path)
        if r['match'] == match
    }
    # The joint-pressure detector stores match/period in a separate decision table.
    paired = {
        r['id']: r
        for r in records(defence / 'special/v17/decisions.tsv')
        if r['match'] == match and r['status'] == 'new'
    }
    for hit in records(defence / 'special/v17/features.tsv'):
        if hit['id'] in paired:
            features['v17', hit['id']] = hit | paired[hit['id']]
    actions = [r for r in records(defence / 'final-defense.tsv') if r['match'] == match]
    if not actions:
        raise ValueError('No defence run for this match')
    for row in actions:
        kind = {'intercept': 'interception', 'tackle': 'tackle', 'pickup': 'pickup'}[row['action']]
        detail = features.get((row['origin'], row['special_id'])) if kind == 'tackle' else None
        if detail and (
            detail['team'] != row['team']
            or detail['half'] != row['half']
            or float(detail['time']) != float(row['time'])
        ):
            raise ValueError('Conflicting touch and control')
        emit(row, kind, detail.get('knock') if detail else None, int(float(detail['track'])) if detail else None)
    scans = {(r['half'], r['side']) for r in records(keepers / 'scan_line.tsv') if r['match'] == match}
    if scans != {(f'h{i + 1}', s) for i in range(len(spans)) for s in ('hse', 'opponent')}:
        raise ValueError('Incomplete keeper scan')
    for row in records(keepers / 'predictions_line.tsv'):
        if row['match'] == match and row['after'] == 'True':
            emit(row, 'save')
    return [sorted(p, key=lambda r: r['ms']) for p in periods]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('artifacts', 'video', 'defence', 'keepers'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--match', required=True)
    parser.add_argument('--team', choices=['A', 'B'], required=True)
    parser.add_argument('--spans', type=json.loads, required=True)
    args = parser.parse_args()
    periods = convert(args.defence, args.keepers, args.match, args.team, args.spans)
    data = dict(
        version='defense-lineblock-1', source=fingerprint(args.artifacts, args.video, args.spans), periods=periods
    )
    with (args.artifacts / FILE).open('x') as out:
        json.dump(data, out, allow_nan=False)


if __name__ == '__main__':
    main()
