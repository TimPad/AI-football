"""Review all unmatched v6 possessions, preserving the original reference ids."""

import argparse
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from scripts.possession_diagnosis import read_csv, stop_share
from scripts.possession_viewer import write_miss_viewer
from scripts.tactical_review import TEAMS, WINDOWS, read, write_csv

CAUSES = {
    'label': 'Ошибка исходной разметки',
    'uncertain': 'Спорный эпизод',
    'pause': 'Игра во время автопаузы',
    'restart': 'Пропущен ввод мяча',
    'missing': 'Потерян мяч или трек игрока',
    'duel': 'Короткий контроль в борьбе',
    'wrong_side': 'Перепутаны команды',
    'split': 'Владение раздроблено',
    'merged': 'Склеены разные владения',
    'boundary': 'Не совпадают границы',
    'save': 'Сейв или выкат вратаря',
}


def _references(rows, source):
    """Keep the original video id as the key. Even team changes must fail validation."""
    index = {}
    for row in rows:
        key = row['match'], row['reference']
        if not all(key) or key in index:
            raise ValueError(f'{source}: invalid or repeated reference {key}')
        index[key] = row
    return index


def _audit(rows):
    # Other kinds reuse the same ids. Uncertain references can cover several predictions.
    index = _references((r for r in rows if r['kind'] == 'possession' and r['status'] in ('TP', 'FN')), 'audit')
    assigned = set()
    for row in index.values():
        if row['status'] != 'TP':
            continue
        key = row['match'], row['predicted']
        if not key[1] or key in assigned or not float(row['pred_start']) < float(row['pred_end']):
            raise ValueError(f'Invalid or repeated prediction for {key}')
        assigned.add(key)
    return index


def _check_boundaries(key, expected, other):
    if expected['side'] != other['side'] or any(
        float(expected[field]) != float(other[field]) for field in ('ref_start', 'ref_end')
    ):
        raise ValueError(f'Stale team or reference interval for {key}')


def diagnose(queue, checks, baseline, current):
    """Link the complete FN cohort to the paired audit without rescoring any labels."""
    before = _audit(baseline)
    after = _audit(current)
    cohort = _references(queue, 'queue')
    answers = _references(checks, 'video')
    expected = {key for key, row in before.items() if row['status'] == 'FN'}
    if not expected or expected != cohort.keys() or expected != answers.keys():
        raise ValueError(f'Incomplete or stale queue/reviews: {expected ^ cohort.keys()} / {expected ^ answers.keys()}')
    if before.keys() != after.keys():
        raise ValueError(f'Changed audit references: {before.keys() ^ after.keys()}')
    for key, old in before.items():
        _check_boundaries(key, old, after[key])
    diagnosis = []
    for key, row in cohort.items():
        answer, event = answers[key], after[key]
        for item in (row, answer):
            _check_boundaries(key, before[key], item)
        if row['side'] not in ('home', 'away') or row['team'] != TEAMS[row['match']][row['side'] == 'away']:
            raise ValueError(f'Stale team name for {key}')
        cause, verdict = answer['cause'], answer['verdict']
        if (
            cause not in CAUSES
            or verdict != {'label': 'false', 'uncertain': 'unsure'}.get(cause, 'real')
            or not (answer['note'] or '').strip()
        ):
            raise ValueError(f'Invalid video check for {key}')
        fixed = event['status'] == 'TP'
        if event['change'] != ('fixed' if fixed else '') or fixed != bool(event['predicted']):
            raise ValueError(f'Inconsistent change for {key}')
        diagnosis.append(
            dict(
                row,
                verdict=verdict,
                cause=cause,
                note=answer['note'],
                **{k: event[k] for k in ('status', 'change', 'predicted', 'pred_start', 'pred_end', 'score')},
            )
        )
    return diagnosis


def summarize(diagnosis):
    totals = Counter((row['cause'], row['status']) for row in diagnosis)
    for cause, name in CAUSES.items():
        fixed, remaining = totals[cause, 'TP'], totals[cause, 'FN']
        if fixed + remaining:
            yield dict(cause=cause, name=name, total=fixed + remaining, fixed=fixed, remaining=remaining)


def attach_changes(diagnosis, reviews):
    """Join corrections by prediction id without replacing the initial video judgement."""
    fixed = {(r['match'], r['predicted']): r for r in diagnosis if r['change'] == 'fixed'}
    cases = [r for r in reviews if r['change'] == 'fixed']
    if len(cases) != len(fixed):
        raise ValueError('Missing or repeated video review for a recovered possession')
    for r in cases:
        key = r['match'], r['case_id'].removeprefix(r['match'] + '-')
        original = fixed.pop(key, None)
        if (
            original is None
            or original['side'] != r['side']
            or any(float(original['pred_' + k]) != float(r[k]) for k in ('start', 'end'))
        ):
            raise ValueError(f'Stale video correction for {key}')
        original.update(method=r['method'], change_verdict=r['verdict'], extent=r['extent'], change_note=r['note'])
    for row in diagnosis:
        if not row['change']:
            row.update(method='', change_verdict='', extent='', change_note='')


def report(baseline, cache, out):
    queue_path = out / 'queue.csv'
    queue = read_csv(queue_path) if queue_path.is_file() else list(missed(baseline, cache))
    checks = []
    for match in WINDOWS:
        path = out / f'{match}-fn.csv'
        if not path.exists() and not any(row['match'] == match for row in queue):
            continue
        rows = read_csv(path)
        if any(row['match'] != match for row in rows):
            raise ValueError(f'Mismatched video reviews in {path}')
        checks.extend(rows)
    diagnosis = diagnose(queue, checks, read_csv(baseline / 'audit.csv'), read_csv(out / 'audit.csv'))
    if (out / 'verified.csv').is_file():
        attach_changes(diagnosis, read_csv(out / 'verified.csv'))
    if not queue_path.is_file():
        write_csv(queue_path, queue)
    write_csv(out / 'diagnosis.csv', diagnosis)
    write_csv(out / 'causes.csv', list(summarize(diagnosis)))
    write_miss_viewer(out, cache, diagnosis, CAUSES)
    print(Counter(row['status'] for row in diagnosis))


def missed(baseline, cache):
    audit = read_csv(baseline / 'audit.csv')
    for name in WINDOWS:
        meta = read(cache / name / 'input.json')
        stops = sorted(t for period in meta['periods'] for t in period['stops'])
        samples = pl.read_parquet(cache / name / 'control.parquet').filter(~pl.col('interpolated')).sort('ts')
        episodes = read(baseline / name / 'episodes.json')
        contacts = read(baseline / name / 'contacts.json')
        for r in sorted(
            (q for q in audit if q['match'] == name and q['kind'] == 'possession' and q['status'] == 'FN'),
            key=lambda q: float(q['ref_start']),
        ):
            a, b = float(r['ref_start']), float(r['ref_end'])
            points = samples.filter((pl.col('ts') >= a) & (pl.col('ts') < b))['ts'].to_list()
            times = [a, *points, b]

            def intervals(rows, start=a, end=b):
                return ' '.join(
                    f'{e["side"][0]}{e["start"]:.1f}-{e["end"]:.1f}'
                    for e in rows
                    if e['start'] < end and e['end'] > start
                )

            yield dict(
                match=name,
                reference=r['reference'],
                side=r['side'],
                ref_start=a,
                ref_end=b,
                team=TEAMS[name][r['side'] == 'away'],
                stop=round(stop_share(a, b, stops), 3),
                replay=round(stop_share(a, b, meta['replays']), 3),
                direct=len(points),
                max_gap=round(max(y - x for x, y in zip(times, times[1:])), 3),
                v6=intervals(episodes),
                contacts=intervals(contacts),
            )


def sheets(queue, folder, manifest):
    def extract(r):
        dest = folder / r['match']
        dest.mkdir(exist_ok=True, parents=True)
        a, b = float(r['ref_start']), float(r['ref_end'])
        n = 8 if b - a <= 10 else 12
        start = max(0, a - 1.25)
        fps = n / (b + 1.25 - start)
        subprocess.run(
            [
                'ffmpeg',
                '-hide_banner',
                '-loglevel',
                'error',
                '-y',
                '-threads',
                '2',
                '-ss',
                str(start),
                '-i',
                manifest[r['match']]['video'],
                '-filter_threads',
                '1',
                '-vf',
                f'fps={fps},scale=296:166,tile=4x{n // 4}',
                '-frames:v',
                '1',
                '-q:v',
                '3',
                str(dest / f'{r["reference"]}.jpg'),
            ],
            check=True,
        )

    by_match = [[r for r in queue if r['match'] == m] for m in WINDOWS]
    ordered = [rows[i] for i in range(max(map(len, by_match))) for rows in by_match if i < len(rows)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(extract, ordered))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v6'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v7'))
    parser.add_argument('--sheets', type=Path)
    parser.add_argument(
        '--report', action='store_true', help='Validate video checks against both audits and publish misses.html'
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.out.resolve() in (args.baseline.resolve(), args.cache.resolve()):
        parser.error('Use a separate output directory for the new review')
    if args.report:
        report(args.baseline, args.cache, args.out)
    else:
        queue = list(missed(args.baseline, args.cache))
        write_csv(args.out / 'queue.csv', queue)
        print(Counter(r['match'] for r in queue), flush=True)
    if args.sheets:
        sheets(read_csv(args.out / 'queue.csv'), args.sheets, read(Path('data/evals/defense-v52/manifest.json')))
