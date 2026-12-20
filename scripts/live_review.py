"""Paired v3/v4 comparison using the four frozen videos, controls and annotations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.possession_diagnosis import read_csv
from scripts.possession_review import checked, compare_times
from scripts.possession_viewer import write_viewer
from scripts.tactical_delta import comparison, compute_support, fragmentation
from scripts.tactical_review import TEAMS, WINDOWS, labels, read, run, write_csv

from aifootball.analytics.live_play import revised_stops


def timeline(meta, old, new):
    for number, period in enumerate(meta['periods'], 1):
        after = revised_stops(period['stops'], old, [e for e in new if e['period'] == number])
        yield dict(period=number, span=period['span'], before=period['stops'], after=after)


def queue(name, old, current, details, previous, version='v4'):
    before = {e['id']: e for e in old}
    status = {
        r['predicted']: r['status']
        for r in previous
        if r['match'] == name and r['predicted'] and r['kind'] == 'possession'
    }
    if before.keys() != status.keys():
        raise ValueError(f'Baseline audit mismatch for {name}')
    by_id = {r['predicted']: r for r in details if r['predicted']}
    for row in current:
        key = row['id']
        event = by_id.get(key, {})
        change = event.get('change', '')
        if not (row.get(version) or change):
            continue
        parent = before.get(key, {})
        yield dict(
            match=name,
            case_id=f'{name}-{key}',
            side=row['side'],
            team=TEAMS[name][row['side'] == 'away'],
            start=row['start'],
            end=row['end'],
            before_start=parent.get('start', ''),
            before_end=parent.get('end', ''),
            before=status.get(key, ''),
            after=event.get('status', 'contact'),
            change=change,
            method=row.get(version, ''),
            reason=row.get('reason', '') if version == 'v4' else row.get(version, ''),
            category=change or ('contact' if row['contact_reason'] else 'boundary' if parent else 'new'),
        )
    for row in details:
        if row['change'] == 'lost':
            yield dict(
                match=name,
                case_id=f'{name}-lost-{row["reference"]}',
                side=row['side'],
                team=TEAMS[name][row['side'] == 'away'],
                start=row['ref_start'],
                end=row['ref_end'],
                before_start='',
                before_end='',
                before='TP',
                after='FN',
                change='lost',
                method='',
                reason='',
                category='lost',
            )


def extra_overlaps(verified, cache):
    """Report the best temporal overlap without changing the paired assignment."""
    annotations = {name: labels(cache / f'{name}.csv') for name in WINDOWS}
    for row in verified:
        if row['change'] != 'extra':
            continue
        a, b = float(row['start']), float(row['end'])
        best, score = {}, 0
        for ref in annotations[row['match']]:
            if ref['quality'] != 'ok' or ref['side'] != row['side']:
                continue
            intersection = min(b, ref['end']) - max(a, ref['start'])
            ratio = intersection / (max(b, ref['end']) - min(a, ref['start']))
            if ratio > score:
                best, score = ref, ratio
        yield dict(
            row,
            best_ref=best.get('id', ''),
            ref_start=best.get('start', ''),
            ref_end=best.get('end', ''),
            best_iou=round(score, 4),
        )


def process(
    data,
    cache,
    baseline,
    dest,
    *,
    duels=False,
    crowded=False,
    releases=False,
    restarts=False,
    camera=False,
    contests=False,
    boundaries=False,
):
    contests = contests or boundaries
    camera = camera or contests
    restarts = restarts or camera
    releases = releases or restarts
    crowded = crowded or releases
    duels = duels or crowded
    version = next(
        v
        for enabled, v in (
            (boundaries, 'v11'),
            (contests, 'v10'),
            (camera, 'v9'),
            (restarts, 'v8'),
            (releases, 'v7'),
            (crowded, 'v6'),
            (True, 'v5'),
        )
        if enabled
    )
    if duels:
        from scripts.transition_review import calculate, focus, lineage
    for path in (cache, baseline):
        if dest.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(dest.resolve()):
            raise ValueError('Keep previous runs and video references separate')
    previous = read_csv(baseline / 'audit.csv')
    reports = {
        k: []
        for k in (
            'summary',
            'strict',
            'fragmentation',
            'audit',
            'keeper',
            'including_uncertain',
            'with_contacts',
            'to_verify',
        )
    }
    history = []
    for name in WINDOWS:
        with TemporaryDirectory() as temp:
            old = run(
                data,
                Path(temp),
                name,
                cache=cache,
                rebuild=True,
                live=duels,
                duels=crowded,
                crowded=releases,
                releases=restarts,
                restarts=camera,
                camera=contests,
                contests=boundaries,
            )
            prior_contacts = read(Path(temp) / name / 'contacts.json')
            if old != read(baseline / name / 'episodes.json') or prior_contacts != read(
                baseline / name / 'contacts.json'
            ):
                raise ValueError(f'Cannot reproduce baseline for {name}')
        if boundaries:
            new = run(data, dest, name, cache=cache, boundaries=True)
        elif contests:
            new = run(data, dest, name, cache=cache, contests=True)
        elif camera:
            new = run(data, dest, name, cache=cache, camera=True)
        elif restarts:
            new = run(data, dest, name, cache=cache, restarts=True)
        elif releases:
            new = run(data, dest, name, cache=cache, releases=True)
        elif crowded:
            with TemporaryDirectory() as temp:
                plain = run(data, Path(temp), name, cache=cache, crowded=True, use_colour=False)
            new = run(data, dest, name, cache=cache, crowded=True)
        elif duels:
            new, no_gaps, legacy = calculate(data, cache, dest, name, reports)
        else:
            new = run(data, dest, name, cache=cache, live=True)
        contacts = read(dest / name / 'contacts.json')
        current = sorted(new + contacts, key=lambda r: r['start'])
        if (
            len({e['id'] for e in current}) != len(current)
            or any(r['start'] >= r['end'] for r in current)
            or any(a['end'] > b['start'] for a, b in zip(current, current[1:]))
        ):
            raise ValueError(f'Invalid timeline for {name}')
        if not {e['id'] for e in old + prior_contacts}.issubset(
            {k for e in current for k in e['sources'] + e['deflections']}
        ):
            raise ValueError(f'Lost episode or contact lineage for {name}')
        if not duels:
            stops = list(timeline(read(cache / name / 'input.json'), old, new))
            (dest / name / 'pauses.json').write_text(json.dumps(stops, indent=2, allow_nan=False))
            history.extend(
                dict(match=name, new_id=r['id'], old_start=r['start'], old_end=r['end'], old_side=r['side'])
                for r in old
            )
        support = compute_support(data, cache, dest, name, new)
        old_support = read(baseline / name / 'support.json')
        refs = labels(cache / f'{name}.csv')
        details = []
        expanded = [e for e in current if e['contact_reason'] in ('', 'uncertain_regain')]
        for side in ('home', 'away'):
            params = name, side, 'possession', refs, old
            summary, events = comparison(*params, new)
            details.extend(events)
            reports['summary'].append(summary)
            if crowded and not releases:
                reports.setdefault('without_colour', []).append(comparison(*params, plain)[0])
            elif duels and not crowded:
                reports.setdefault('without_gaps', []).append(comparison(*params, no_gaps)[0])
                reports.setdefault('legacy_gaps', []).append(comparison(*params, legacy)[0])
            strict, strict_events = comparison(*params, new, iou=0.5)
            reports['strict'].append(strict)
            if crowded:
                reports.setdefault('strict_audit', []).extend(strict_events)
            reports['including_uncertain'].append(comparison(*params, expanded)[0])
            reports['with_contacts'].append(comparison(*params, current)[0])
            reports['fragmentation'].append(fragmentation(name, side, refs, old, new))
            reports['keeper'].append(comparison(name, side, 'keeper', refs, old_support, support)[0])
        reports['audit'].extend(details)
        if duels:
            parents = list(lineage(name, old + prior_contacts, current, details, previous))
            history.extend(parents)
            reports.setdefault('lineage', []).extend(parents)
            changes = queue(
                name,
                old,
                current,
                details,
                previous,
                version,
            )
            cases = focus(changes, parents)
            if boundaries:
                original_edits = {row['id']: len(row['edits']) for row in old + prior_contacts}
                methods = {f'{name}-{r["id"]}': ' '.join(r['edits'][original_edits.get(r['id'], 0) :]) for r in current}
                cases = [dict(c, methods=methods.get(c['case_id'], '')) for c in cases]
            if crowded and not releases:
                from scripts.control_review import contested

                cases = contested(cases, current)
            reports['to_verify'].extend(cases)
        else:
            reports['to_verify'].extend(queue(name, old, current, details, previous))
    if duels and sum(e['fp_removed'] for e in history) != sum(e['fp_removed'] for e in reports['summary']):
        raise ValueError('FP attribution differs from paired evaluation')
    for file, rows in reports.items():
        write_csv(dest / f'{file}.csv', rows)
        if file not in ('audit', 'strict_audit', 'to_verify', 'lineage'):
            counts = Counter()
            for row in rows:
                counts.update({k: v for k, v in row.items() if isinstance(v, int)})
            print(file, dict(counts))
    checks = dest / 'video_checks.csv'
    if checks.exists():
        decisions = checked(reports['to_verify'], checks)
        verified = [
            dict(row, cause=row['method'], edits=row['reason'])
            for row in compare_times(decisions, history, reports['audit'])
        ]
        write_csv(dest / 'verified.csv', verified)
        extra = list(extra_overlaps(verified, cache))
        if len(extra) != sum(row['fp_added'] for row in reports['summary']):
            raise ValueError('Missing video check for an incremental false positive')
        write_csv(dest / 'extra.csv', extra, fields=[*verified[0], 'best_ref', 'ref_start', 'ref_end', 'best_iou'])
        additional = []
        gap_file = dest / 'gap_checks.csv'
        if duels and not crowded and gap_file.exists():
            additional = checked(reports.get('new_gaps', []), gap_file)
        write_viewer(
            dest,
            cache,
            live=True,
            duels=duels,
            additional=additional,
            previous=baseline if crowded else None,
            v7=releases,
            v8=restarts,
            v9=camera,
            v10=contests,
            v11=boundaries,
        )
        print('Video checks', len(verified), Counter((r['category'], r['extent']) for r in verified))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v3'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v4'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out)
