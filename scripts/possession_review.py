"""Run v3 for both teams and attribute changes against the frozen second pass."""

import argparse
from collections import Counter
from pathlib import Path

from scripts import possession_diagnosis
from scripts.possession_diagnosis import read_csv
from scripts.possession_viewer import write_viewer
from scripts.tactical_delta import comparison, compute_support, fragmentation
from scripts.tactical_review import TEAMS, WINDOWS, labels, read, run, write_csv

KEYS = ('match', 'case_id', 'side', 'team', 'start', 'end')
MERGES = {'challenge', 'continued', 'keeper_return', 'resume'}


def lineage(name, old, updated, before, details):
    """Trace every v2 row, including opposite-team deflections within a join."""
    status = {
        r['predicted']: r['status']
        for r in before
        if r['match'] == name and r['kind'] == 'possession' and r['predicted']
    }
    remaining = {r['id']: r for r in old}
    index = {r['predicted']: r for r in details if r['predicted']}
    if status.keys() != remaining.keys():
        raise ValueError(f'Inconsistent baseline audit for {name}')
    for row in updated:
        new = index.get(row['id'], {})
        current = 'contact' if row['contact_reason'] else new['status']
        # v2 can already contain several v1 fragments. Only v2 keys count.
        parents = [k for k in row['sources'] if k in remaining]
        absorbed = [k for k in row['deflections'] if k in remaining]
        inherited = min((k for k in parents if status[k] == 'FP'), default=None) if current == 'FP' else None
        if not parents or (current == 'FP' and (not inherited) != (new['change'] == 'extra')):
            raise ValueError(f'Unmatched parent for {name} {row["id"]}')
        for k in parents + absorbed:
            prev = remaining.pop(k)
            removed = status[k] == 'FP' and k != inherited
            yield dict(
                match=name,
                old_id=k,
                old_side=prev['side'],
                old_start=prev['start'],
                old_end=prev['end'],
                old_status=status[k],
                new_id=row['id'],
                new_side=row['side'],
                new_start=row['start'],
                new_end=row['end'],
                new_status=current,
                fp_removed=int(removed),
                deflection=int(k in absorbed),
                reason=row['contact_reason'] or ' '.join(row['edits']),
            )
    if remaining:
        raise ValueError(f'Missing parents in {name}: {list(remaining)}')


def review_cases(name, episodes, history, details):
    by_id = {r['predicted']: r for r in details if r['predicted']}
    removed = {r['new_id'] for r in history if r['fp_removed']}
    for row in episodes:
        entry = by_id.get(row['id'], {})
        category = entry.get('change')
        if row['contact_reason']:
            category = 'contact'
        elif not category and MERGES.intersection(row['edits']):
            category = 'merge'
        elif not category and row['id'] in removed:
            category = 'reclassified'
        if category:
            yield dict(
                match=name,
                case_id=f'{name}-{row["id"]}',
                side=row['side'],
                team=TEAMS[name][row['side'] == 'away'],
                start=row['start'],
                end=row['end'],
                category=category,
                cause=row['contact_reason'],
                edits=' '.join(row['edits']),
            )
    for entry in details:
        if entry['change'] == 'lost':
            yield dict(
                match=name,
                case_id=f'{name}-lost-{entry["reference"]}',
                side=entry['side'],
                team=TEAMS[name][entry['side'] == 'away'],
                start=entry['ref_start'],
                end=entry['ref_end'],
                category='lost',
                cause='',
                edits='',
            )


def checked(queue, path):
    """Only reuse video decisions for the exact team, interval and type reviewed."""
    decisions = read_csv(path)
    index = {r['case_id']: r for r in decisions}
    if len(index) != len(decisions) or set(index) != {r['case_id'] for r in queue}:
        raise ValueError(f'Incomplete or stale review in {path}')
    for r in queue:
        answer = index[r['case_id']]
        if (
            any(str(r[k]) != answer[k] for k in r)
            or answer['verdict'] not in {'real', 'false', 'unsure'}
            or not answer['note'].strip()
            or answer['extent'] not in {'ok', 'wrong', 'partial', 'unsure', ''}
        ):
            raise ValueError(f'Stale or invalid review for {r["case_id"]}')
    return decisions


def compare_times(decisions, history, details):
    def stamp(t):
        minutes, seconds = divmod(round(t, 2), 60)
        return f'{int(minutes):02d}:{seconds:05.2f}'.replace('.', ',')

    def label(r, start, end):
        return f'{stamp(r[start])}–{stamp(r[end])}'

    history = sorted(history, key=lambda x: x['old_start'])
    for row in decisions:
        key = row['case_id']
        old = [
            TEAMS[r['match']][r['old_side'] == 'away'] + ' ' + label(r, 'old_start', 'old_end')
            for r in history
            if f'{r["match"]}-{r["new_id"]}' == key
        ]
        reference = next(
            (
                label(r, 'ref_start', 'ref_end')
                for r in details
                if r['status'] == 'TP' and f'{r["match"]}-{r["predicted"]}' == key
            ),
            '',
        )
        yield dict(row, previous=' · '.join(old), reference=reference)


def process(data, cache, baseline, dest):
    for base in (cache, baseline):
        if (
            base.resolve() == dest.resolve()
            or base.resolve() in dest.resolve().parents
            or dest.resolve() in base.resolve().parents
        ):
            raise ValueError('Store this run separately from the original labels and v2')
    possession_diagnosis.process(cache, baseline, dest, data / 'auto-ledger-v9')
    before = read_csv(baseline / 'audit.csv')
    reports = {
        file: []
        for file in (
            'summary',
            'strict',
            'with_contacts',
            'fragmentation',
            'fragmentation_with_contacts',
            'audit',
            'lineage',
            'to_verify',
            'keeper',
        )
    }
    for name in WINDOWS:
        old = read(baseline / name / 'episodes.json')
        refs = labels(cache / f'{name}.csv')
        new = run(data, dest, name, cache=cache, rebuild=True)
        contacts = read(dest / name / 'contacts.json')
        all_rows = sorted(new + contacts, key=lambda r: r['start'])
        if any(a['end'] > b['start'] for a, b in zip(all_rows, all_rows[1:])) or any(
            r['start'] >= r['end'] for r in all_rows
        ):
            raise ValueError(f'Overlapping or empty intervals in {name}')
        support = compute_support(data, cache, dest, name, new)
        previous = read(baseline / name / 'support.json')
        details = []
        for side in ('home', 'away'):
            params = name, side, 'possession', refs, old
            result, events = comparison(*params, new)
            details.extend(events)
            reports['summary'].append(result)
            reports['strict'].append(comparison(*params, new, iou=0.5)[0])
            reports['with_contacts'].append(comparison(*params, all_rows)[0])
            reports['fragmentation'].append(fragmentation(name, side, refs, old, new))
            reports['fragmentation_with_contacts'].append(fragmentation(name, side, refs, old, all_rows))
            reports['keeper'].append(comparison(name, side, 'keeper', refs, previous, support)[0])
        reports['audit'].extend(details)
        history = list(lineage(name, old, all_rows, before, details))
        reports['lineage'].extend(history)
        reports['to_verify'].extend(review_cases(name, all_rows, history, details))
    if sum(r['fp_removed'] for r in reports['lineage']) != sum(r['fp_removed'] for r in reports['summary']):
        raise ValueError('The interval lineage disagrees with the paired evaluation')
    for file, rows in reports.items():
        write_csv(dest / f'{file}.csv', rows)
    for file in ('summary', 'strict', 'with_contacts', 'keeper'):
        print(
            file,
            dict(sum((Counter({k: v for k, v in r.items() if isinstance(v, int)}) for r in reports[file]), Counter())),
        )
    checks = dest / 'video_checks.csv'
    if checks.exists():
        decisions = checked(reports['to_verify'], checks)
        diagnostic = [
            dict(
                **{k: r[k] for k in KEYS},
                category=r['status'],
                previous='',
                reference='',
                cause=r['cause'],
                edits='',
                verdict=r['verdict'],
                extent='',
                note=r['note'],
            )
            for r in read_csv(dest / 'diagnosis.csv')
            if r['verdict']
        ]
        combined = diagnostic + list(compare_times(decisions, reports['lineage'], reports['audit']))
        write_csv(dest / 'verified.csv', combined)
        write_viewer(dest, cache)
        print('Video checks', len(diagnostic), Counter((r['category'], r['verdict']) for r in decisions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v2'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v3'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out)
