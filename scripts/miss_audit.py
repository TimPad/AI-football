"""Recheck the frozen v11 misses against local video without modifying any original pair."""

import argparse
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path

from scripts.missed_review import CAUSES, _check_boundaries, _references, missed, sheets
from scripts.possession_diagnosis import read_csv, stop_share
from scripts.possession_edges import IOU, _assign, _interval
from scripts.possession_viewer import write_miss_viewer
from scripts.tactical_review import TEAMS, WINDOWS, evaluate, labels, read, similarity, write_csv

FIELDS = 'match reference side ref_start ref_end verdict cause live_start live_end note label_issue'.split()
LABEL_ACTIONS = {
    'no_control': 'Проверить команду и снять неподтверждённое владение',
    'split': 'Разделить метку на несколько владений',
    'duplicate': 'Объединить с соседней отметкой',
    'dead': 'Исключить остановку игры',
}
OUTCOMES = {
    'accurate': 'Обе границы в пределах 0,5 с',
    'offset': 'Есть пара, граница смещена',
    'absent': 'Нет интервала команды',
    'partial': 'Недостаточное пересечение',
    'occupied': 'Пара уже занята',
    'untimed': 'Не определены обе границы',
    'label': 'Нужна правка разметки',
    'uncertain': 'Контроль спорный',
}


def reproduce(audit, refs, episodes, match):
    """Check all original labels and predictions including review-only predictions."""

    def identity(r):
        return tuple(
            str(r[k]) if r[k] is not None else ''
            for k in ('side', 'status', 'reference', 'predicted', 'ref_start', 'ref_end', 'pred_start', 'pred_end')
        )

    saved = [r for r in audit if r['match'] == match and r['kind'] == 'possession']
    recalculated = [r for side in ('home', 'away') for r in evaluate(refs, episodes, side, 'possession', iou=IOU)[1]]
    if not saved or Counter(map(identity, saved)) != Counter(map(identity, recalculated)):
        raise ValueError(f'Cannot reproduce v11 assignments for {match}')
    indexed = {r['predicted']: r['status'] for r in saved if r['predicted']}
    if len(indexed) != len(episodes):
        raise ValueError('Duplicate or missing prediction')
    return indexed


def validate(queue, checks):
    expected = _references(queue, 'v11')
    actual = _references(checks, 'video')
    if not expected or actual.keys() != expected.keys():
        raise ValueError(f'Incomplete or stale review: {actual.keys() ^ expected.keys()}')
    rows = []
    for key, original in expected.items():
        check = actual[key]
        if set(check) != set(FIELDS) or None in check.values():
            raise ValueError(f'Invalid columns for {key}')
        _check_boundaries(key, original, check)
        cause = check['cause']
        if (
            cause not in CAUSES
            or check['verdict'] != {'label': 'false', 'uncertain': 'unsure'}.get(cause, 'real')
            or not check['note'].strip()
            or (check['label_issue'] not in LABEL_ACTIONS if cause == 'label' else bool(check['label_issue']))
        ):
            raise ValueError(f'Invalid verdict for {key}')
        a, b = float(original['ref_start']), float(original['ref_end'])
        live = [float(check[k]) for k in ('live_start', 'live_end') if check[k] != '']
        if (
            not a < b
            or (live and check['verdict'] != 'real')
            or (len(live) == 2 and not live[0] < live[1])
            or not any(
                all(isfinite(t) and left <= t <= right for t in (a, b, *live)) for left, right in WINDOWS[key[0]]
            )
        ):
            raise ValueError(f'Invalid video timing for {key}')
        rows.append(
            dict(
                original,
                **{k: check[k] for k in FIELDS[5:]},
                complete=int(len(live) == 2),
                suggested_action=LABEL_ACTIONS.get(check['label_issue'], ''),
                focus_start=min([a, *live]),
                focus_end=max([b, *live]),
            )
        )
    return rows


def diagnose(rows, episodes, statuses, stops):
    """Match only unassigned episodes. A borderline temporal match is not proof of precise edges."""
    if (
        len({r['match'] for r in rows}) != 1
        or len(episodes) != len(statuses)
        or any(statuses.get(e['id']) not in ('TP', 'FP', 'review') for e in episodes)
    ):
        raise ValueError('Expected a single match with known prediction statuses')
    timed = sorted((float(r['live_start']), float(r['live_end'])) for r in rows if r['complete'])
    if any(u > v for (_, u), (v, _) in zip(timed, timed[1:])):
        raise ValueError('Overlapping verified video intervals')
    free = [e for e in episodes if statuses[e['id']] != 'TP']
    _assign(rows, free, 'v11')
    by_id = {e['id']: _interval(e) for e in episodes}
    for r in rows:
        r.update(
            original_status='',
            start_error='',
            end_error='',
            live_pause='',
            best_id='',
            best_iou='',
            best_status='',
            sensitive='',
        )
        if not r['complete']:
            r['status'] = r['cause'] if r['verdict'] != 'real' else 'untimed'
            continue
        a, b = float(r['live_start']), float(r['live_end'])
        r['live_pause'] = round(stop_share(a, b, stops), 4)
        ref = _interval(r, 'live_')
        scores = [
            (similarity(ref, candidate, 'possession', 0, 0), key)
            for key, candidate in by_id.items()
            if candidate['side'] == r['side']
        ]
        best, key = max(scores, default=(0, ''))
        if best > 0:
            r.update(best_id=key, best_iou=round(best, 6), best_status=statuses[key])
            # Keep the pairing frozen. Does the same candidate cross the
            # 40% threshold if either manual edge moves by one tenth?
            candidate = by_id[r['v11_id'] or key]
            variants = [
                dict(ref, start=ref['start'] + da, end=ref['end'] + db)
                for da, db in product((-100_000, 0, 100_000), repeat=2)
            ]
            passes = {bool(similarity(x, candidate, 'possession', IOU, 0)) for x in variants if x['start'] < x['end']}
            r['sensitive'] = int(len(passes) > 1)
        if r['v11_id']:
            r.update(
                original_status=statuses[r['v11_id']],
                start_error=round(abs(a - r['v11_start']), 6),
                end_error=round(abs(b - r['v11_end']), 6),
            )
            r['status'] = 'accurate' if max(r['start_error'], r['end_error']) <= 0.5 else 'offset'
        elif best >= IOU:
            r['status'] = 'occupied'
        else:
            r['status'] = 'partial' if best > 0 else 'absent'
    return rows


def counts(rows):
    tally = Counter(r['status'] for r in rows)
    return dict(
        total=len(rows),
        real=sum(r['verdict'] == 'real' for r in rows),
        complete=sum(r['complete'] for r in rows),
        **{k: tally[k] for k in OUTCOMES},
        matched=tally['accurate'] + tally['offset'],
        unmatched=tally['absent'] + tally['partial'] + tally['occupied'],
        from_fp=sum(r['original_status'] == 'FP' for r in rows),
        from_review=sum(r['original_status'] == 'review' for r in rows),
    )


def report(baseline, cache, dest, *, prepare=False, frames=None):
    if any(
        folder.resolve().is_relative_to(dest.resolve()) or dest.resolve().is_relative_to(folder.resolve())
        for folder in (baseline, cache)
    ):
        raise ValueError('Separate the audit from the original data')
    dest.mkdir(exist_ok=True, parents=True)
    queue = list(missed(baseline, cache))
    for row in queue:
        row['v11'] = row.pop('v6')
    original = read_csv(baseline / 'audit.csv')
    predictions = {}
    for match in WINDOWS:
        episodes = read(baseline / match / 'episodes.json')
        predictions[match] = (episodes, reproduce(original, labels(cache / f'{match}.csv'), episodes, match))
    if prepare:
        write_csv(dest / 'queue.csv', queue)
        if frames:
            sheets(queue, frames, read(Path('data/evals/defense-v52/manifest.json')))
        return
    checks = []
    for match in WINDOWS:
        answers = read_csv(dest / f'{match}-review.csv')
        if any(row['match'] != match for row in answers):
            raise ValueError(f'Wrong review file for {match}')
        checks.extend(answers)
    rows = validate(queue, checks)
    summary = []
    for match, (episodes, statuses) in predictions.items():
        stops = sorted(t for period in read(cache / match / 'input.json')['periods'] for t in period['stops'])
        part = [r for r in rows if r['match'] == match]
        diagnose(part, episodes, statuses, stops)
        for side, team in zip(('home', 'away'), TEAMS[match]):
            summary.append(dict(match=match, side=side, team=team, **counts([r for r in part if r['side'] == side])))
    summary.append(dict(match='all', side='', team='Всего', **counts(rows)))
    causes = [dict(cause=k, name=name, **counts([r for r in rows if r['cause'] == k])) for k, name in CAUSES.items()]
    write_csv(dest / 'queue.csv', queue)
    write_csv(dest / 'summary.csv', summary)
    write_csv(dest / 'causes.csv', causes)
    write_csv(dest / 'diagnosis.csv', rows)
    write_csv(dest / 'label_fixes.csv', [r for r in rows if r['label_issue']], fields=rows[0].keys())
    write_csv(dest / 'timed_matches.csv', [r for r in rows if r['v11_id']], fields=rows[0].keys())
    write_csv(
        dest / 'unmatched.csv',
        [r for r in rows if r['status'] in ('absent', 'partial', 'occupied')],
        fields=rows[0].keys(),
    )
    write_csv(dest / 'to_review.csv', [r for r in rows if not r['complete']], fields=rows[0].keys())
    fixes = {f'label_{k}': v for k, v in LABEL_ACTIONS.items()}
    cards = [dict(r, cause='label_' + r['label_issue']) if r['label_issue'] else r for r in rows]
    write_miss_viewer(dest, cache, cards, CAUSES | fixes, outcomes=OUTCOMES)
    print(summary[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v11'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v11-audit'))
    parser.add_argument('--prepare', action='store_true', help='Write the original v11 queue before reviewing it')
    parser.add_argument('--sheets', type=Path, help='Prepare local video contact sheets in this folder')
    args = parser.parse_args()
    report(args.baseline, args.cache, args.out, prepare=args.prepare or args.sheets is not None, frames=args.sheets)


if __name__ == '__main__':
    main()
