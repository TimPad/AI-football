"""Re-score the 91 selected v7 misses against independently timed video edges.

The original audit and this diagnostic have different reference windows and
different assignment pools. Neither the video edges nor these scores feed the
detector. Both-edge counts use all complete windows as their denominator;
MAE uses the very same video windows matched by both versions.
"""

import csv
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.possession_diagnosis import read_csv
from scripts.tactical_review import TEAMS, WINDOWS, labels, pair, read, similarity, write_csv

FIELDS = 'match reference side ref_start ref_end live_start live_end kind note'.split()
KINDS = {'kick_in', 'corner', 'keeper', 'kickoff', 'free_kick', 'open', 'unclear'}
IOU = 0.40


def _key(row):
    return row['match'], row['reference']


def _identity(row):
    return row['side'], float(row['ref_start']), float(row['ref_end'])


def _cases(baseline, cache, dest):
    cases = {}
    for row in read_csv(baseline / 'diagnosis.csv'):
        if row['status'] != 'FN' or row['cause'] not in {'boundary', 'restart'}:
            continue
        key = _key(row)
        if key in cases or key[0] not in TEAMS or row['team'] != TEAMS[key[0]][row['side'] == 'away']:
            raise ValueError(f'Invalid v7 diagnosis: {key}')
        cases[key] = row
    if len(cases) != 91:
        raise ValueError(f'Expected 91 v7 misses, got {len(cases)}')

    fixed = {}
    for audit in read_csv(dest / 'audit.csv'):
        key = _key(audit)
        if audit['kind'] != 'possession' or key not in cases:
            continue
        if key in fixed or audit['status'] not in {'FN', 'TP'} or _identity(audit) != _identity(cases[key]):
            raise ValueError(f'Invalid v8 audit: {key}')
        fixed[key] = int(audit['status'] == 'TP')
    if fixed.keys() != cases.keys():
        raise ValueError(f'Missing audit: {cases.keys() - fixed.keys()}')

    reviewed = {}
    for match, periods in WINDOWS.items():
        refs = {str(r['id']): r for r in labels(cache / f'{match}.csv') if r['quality'] == 'ok'}
        path = dest / f'{match}-edges.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != FIELDS:
                raise ValueError(f'Unexpected header: {path}')
            for row in rows:
                key = _key(row)
                ref = refs.get(key[1])
                if (
                    key[0] != match
                    or key not in cases
                    or key in reviewed
                    or not ref
                    or None in row
                    or None in row.values()
                ):
                    raise ValueError(f'Invalid or repeated edge: {path} {key}')
                original = (ref['side'], ref['start'], ref['end'])
                if _identity(row) != original or _identity(cases[key]) != original:
                    raise ValueError(f'Reference mismatch: {key}')
                start, end = [float(row[k]) if row[k] else None for k in ('live_start', 'live_end')]
                complete = start is not None and end is not None
                times = [ref['start'], ref['end'], *[t for t in (start, end) if t is not None]]
                if (
                    row['kind'] not in KINDS
                    or not row['note'].strip()
                    or (complete and start >= end)
                    or not any(all(a <= t <= b for t in times) for a, b in periods)
                ):
                    raise ValueError(f'Invalid video timing or review: {key}')
                reviewed[key] = dict(
                    row, team=cases[key]['team'], cause=cases[key]['cause'], complete=int(complete), fixed=fixed[key]
                )
    if cases.keys() != reviewed.keys():
        raise ValueError(f'Missing video timings: {cases.keys() - reviewed.keys()}')
    return [reviewed[key] for key in cases]


def _interval(row, prefix=''):
    # Episodes are recorded to microseconds. Integer timestamps keep exactly
    # 40% overlap on the inclusive side of the threshold after subtraction.
    return dict(
        side=row['side'], start=round(float(row[prefix + 'start']) * 1e6), end=round(float(row[prefix + 'end']) * 1e6)
    )


def _assign(rows, episodes, version):
    if len({e['id'] for e in episodes}) != len(episodes) or any(
        e['side'] not in ('home', 'away') or not e['id'] or not 0 <= e['start'] < e['end'] or not isfinite(e['end'])
        for e in episodes
    ):
        raise ValueError(f'Invalid or duplicate episode in {version}')
    for row in rows:
        row.update({f'{version}_{k}': None for k in ('id', 'start', 'end', 'iou')})
    for side in ('home', 'away'):
        selected = sorted(
            (r for r in rows if r['complete'] and r['side'] == side), key=lambda r: float(r['live_start'])
        )
        candidates = sorted((e for e in episodes if e['side'] == side), key=lambda e: e['start'])
        refs = [_interval(r, 'live_') for r in selected]
        pred = [_interval(e) for e in candidates]
        for i, j in pair(refs, pred, 'possession', iou=IOU).items():
            row = selected[i]
            row.update({f'{version}_{k}': candidates[j][k] for k in ('id', 'start', 'end')})
            row[f'{version}_iou'] = round(similarity(refs[i], pred[j], 'possession', IOU, 0), 6)


def _summary(rows, kind, versions=('v7', 'v8')):
    complete = [r for r in rows if r['complete']]
    common = [r for r in complete if all(r[f'{version}_id'] for version in versions)]
    out = dict(kind=kind, n=len(rows), complete=len(complete), common=len(common), fixed=sum(r['fixed'] for r in rows))
    for version in versions:
        matched = [r for r in complete if r[f'{version}_id']]
        out[f'{version}_matched'] = len(matched)
        out[f'{version}_coverage'] = round(len(matched) / len(complete), 6) if complete else None

        def error(r, edge):
            return round(abs(r[f'{version}_{edge}'] - float(r[f'live_{edge}'])), 6)

        for tag, tolerance in [('1', 1), ('05', 0.5)]:
            out[f'{version}_within_{tag}'] = sum(max(error(r, 'start'), error(r, 'end')) <= tolerance for r in matched)
        for edge in ('start', 'end'):
            out[f'{version}_{edge}_mae'] = round(mean(error(r, edge) for r in common), 6) if common else None
    return out


def report(baseline: Path, cache: Path, dest: Path):
    rows = _cases(baseline, cache, dest)
    for match in WINDOWS:
        subset = [r for r in rows if r['match'] == match]
        for version, source in [('v7', baseline), ('v8', dest)]:
            _assign(subset, read(source / match / 'episodes.json'), version)
    summary = [_summary(rows, 'all')]
    for kind in sorted({r['kind'] for r in rows}):
        summary.append(_summary([r for r in rows if r['kind'] == kind], kind))
    write_csv(dest / 'edges.csv', rows)
    write_csv(dest / 'edge_summary.csv', summary)
    return summary
