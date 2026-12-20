"""Audit unmatched v2 possessions and attach optional, independently recorded video decisions.

Intervals use source seconds [start, end). Overlaps are strictly positive. IoU is
for the best same-side candidate without a threshold or one-to-one assignment.
The denominator of direct_share is all distinct frames with detections in the
window, including frames absent from the ball trajectory. A missing denominator
is reported as blank. own_runs counts confirmed control within the window before
any stop/replay filtering. None of these diagnostics assigns a video verdict.
"""

import argparse
import csv
import random
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import polars as pl

from aifootball.analytics.continuity import confirmed, stable_control

if __package__:
    from scripts.tactical_review import TEAMS, WINDOWS, labels, read, write_csv
else:
    from tactical_review import TEAMS, WINDOWS, labels, read, write_csv

CAUSES = {'fragment', 'boundary', 'wrong_side', 'duel', 'dead_ball', 'unlabelled', 'missing', 'unsure'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def cases_for_match(audit, match):
    cases = []
    for row in audit:
        status = row['status']
        if row['match'] != match or row['kind'] != 'possession' or status not in ('FN', 'FP'):
            continue
        prefix, key = ('ref', 'reference') if status == 'FN' else ('pred', 'predicted')
        side = row['side']
        start, end = row[f'{prefix}_start'], row[f'{prefix}_end']
        if side not in ('home', 'away') or not row[key] or not 0 <= float(start) < float(end):
            raise ValueError(f'Invalid possession: {row}')
        cases.append(
            dict(
                match=match,
                case_id=f'{match}-{status}-{row[key]}',
                side=side,
                team=TEAMS[match][side == 'away'],
                status=status,
                start=start,
                end=end,
            )
        )
    if len({r['case_id'] for r in cases}) != len(cases):
        raise ValueError(f'Duplicate case_id in {match}')
    return cases


def sample_rows(cases, match):
    """Draw from the original audit order, sorting only after the seeded draws."""
    sample = []
    for side in ('home', 'away'):
        for status, n in [('FN', 10), ('FP', 14)]:
            pool = [r for r in cases if r['side'] == side and r['status'] == status]
            sample.extend(random.Random(f'v3-{match}-{side}-{status}').sample(pool, n))
    return sorted(sample, key=lambda r: float(r['start']))


def reviews(out, match, sample):
    path = out / f'{match}-sample.csv'
    if path.exists():
        if read_csv(path) != sample:
            raise ValueError(f'Stale or modified sample: {path}')
    else:
        write_csv(path, sample)
    path = out / f'{match}-video.csv'
    if not path.exists():
        return {}
    answers = {}
    for row in read_csv(path):
        key = row['case_id']
        if (
            key in answers
            or row['verdict'] not in ('real', 'false', 'unsure')
            or row['cause'] not in CAUSES
            or not (row['note'] or '').strip()
            or None in row
        ):
            raise ValueError(f'Invalid or repeated review: {path} {key}')
        answers[key] = row
    mismatch = set(answers) ^ {r['case_id'] for r in sample}
    if mismatch:
        raise ValueError(f'Unexpected or missing reviews: {path} {sorted(mismatch)}')
    return answers


def overlaps(case, candidates):
    start, end = float(case['start']), float(case['end'])
    same = other = 0
    best = 0.0
    for row in candidates:
        seconds = min(end, row['end']) - max(start, row['start'])
        if seconds <= 0:
            continue
        if row['side'] != case['side']:
            other += 1
            continue
        same += 1
        best = max(best, seconds / (max(end, row['end']) - min(start, row['start'])))
    return dict(same_overlaps=same, other_overlaps=other, best_iou=best)


def stop_share(start, end, stops):
    """Fraction of the interval covered by the union of sorted automatic stops."""
    cursor, covered = start, 0.0
    for left, right in stops:
        if left >= end:
            break
        covered += max(0, min(end, right) - max(cursor, left))
        cursor = max(cursor, right)
    return covered / (end - start)


def diagnose_match(match, cases, cache, baseline, ledger):
    refs = [row for row in labels(cache / f'{match}.csv') if row['quality'] == 'ok']
    predicted = read(baseline / match / 'episodes.json')
    meta = read(cache / match / 'input.json')
    frozen = read(ledger / f'{match}-frozen.json')
    if meta['source_sha256'] != frozen['video']['sha256'] or [p['span'] for p in meta['periods']] != WINDOWS[match]:
        raise ValueError(f'Mismatched control data for {match}')
    stops = sorted(stop for period in meta['periods'] for stop in period['stops'])
    frames = pl.read_parquet(ledger / match / 'artifacts/detections.parquet', columns=['frame_id', 'ts'])
    frame_times = frames.unique('frame_id')['ts'].sort().to_list()
    control = pl.read_parquet(cache / match / 'control.parquet', columns=['ts', 'team', 'interpolated'])
    measured = control.filter(~pl.col('interpolated')).sort('ts')
    times, samples = measured['ts'].to_list(), measured.to_dicts()
    for case in sorted(cases, key=lambda r: float(r['start'])):
        start, end = float(case['start']), float(case['end'])
        if not any(a <= start < end <= b for a, b in WINDOWS[match]):
            raise ValueError(f'Outside a single reviewed period: {case["case_id"]}')
        frame_count = bisect_left(frame_times, end) - bisect_left(frame_times, start)
        direct = samples[bisect_left(times, start) : bisect_left(times, end)]
        if len(direct) > frame_count:
            raise ValueError(f'Inconsistent frame counts: {case["case_id"]}')
        own_runs = sum(
            confirmed(run, meta['fps']) and frozen['side_map'][run[0]['team']] == case['side']
            for run in stable_control(direct)
        )
        # Two unmatched intervals may describe different parts of the same play.
        related = [
            other['case_id']
            for other in cases
            if other['status'] != case['status']
            and other['side'] == case['side']
            and min(end, float(other['end'])) > max(start, float(other['start']))
        ]
        yield dict(
            **case,
            related_cases=' '.join(related),
            **overlaps(case, predicted if case['status'] == 'FN' else refs),
            stop_share=stop_share(start, end, stops),
            frame_count=frame_count,
            direct_frames=len(direct),
            direct_share=len(direct) / frame_count if frame_count else None,
            own_runs=own_runs,
        )


def process(cache, baseline, out, ledger=Path('data/evals/auto-ledger-v9')):
    audit = read_csv(baseline / 'audit.csv')
    unknown = {r['match'] for r in audit if r['kind'] == 'possession' and r['status'] in ('FN', 'FP')} - WINDOWS.keys()
    if unknown:
        raise ValueError(f'Unknown matches in audit: {sorted(unknown)}')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for match in WINDOWS:
        cases = cases_for_match(audit, match)
        sample = sample_rows(cases, match)
        answers = reviews(out, match, sample)
        selected = {r['case_id'] for r in sample}
        for row in diagnose_match(match, cases, cache, baseline, ledger):
            key = row['case_id']
            review = answers.get(key, {})
            row['sampled'] = int(key in selected)
            rows.append({**row, **{k: review.get(k, '') for k in ('verdict', 'cause', 'note')}})
    path = out / 'diagnosis.csv'
    write_csv(path, rows)
    print(path, Counter(r['status'] for r in rows), 'sampled', sum(r['sampled'] for r in rows))
    print('video', Counter((r['status'], r['verdict']) for r in rows if r['verdict']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v2'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v3'))
    parser.add_argument('--ledger', type=Path, default=Path('data/evals/auto-ledger-v9'))
    args = parser.parse_args()
    process(args.cache, args.baseline, args.out, args.ledger)
