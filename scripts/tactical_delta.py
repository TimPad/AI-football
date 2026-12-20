"""Paired, immutable-reference comparison of the two tactical pipelines."""

import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl
from scripts.tactical_report import read_csv, write_viewer
from scripts.tactical_review import TEAMS, WINDOWS, evaluate, labels, read, run, write_csv

from aifootball.analytics.fifth_player import support_events


def comparison(match, side, kind, refs, old, new, iou=0.4, tolerance=3):
    previous, base = evaluate(refs, old, side, kind, iou, tolerance)
    current, updated = evaluate(refs, new, side, kind, iou, tolerance)
    prev_tp, now_tp = ({r['reference'] for r in results if r['status'] == 'TP'} for results in (base, updated))
    index = {r['predicted']: r for r in base if r['predicted']}
    sources = {r['id']: r.get('sources', [r['id']]) for r in new}
    old_false = {key for key, v in index.items() if v['status'] == 'FP'}
    added = set()
    inherited = set()
    for r in updated:
        if r['status'] != 'FP':
            continue
        choices = old_false.intersection(sources[r['predicted']]) - inherited
        if choices:
            inherited.add(min(choices))
        else:
            added.add(r['predicted'])
    result = dict(
        match=match,
        team=TEAMS[match][side == 'away'],
        side=side,
        kind=kind,
        before=previous['detected'],
        after=current['detected'],
        video=current['video'],
        tp_before=previous['tp'],
        tp_after=current['tp'],
        fn_before=previous['fn'],
        fn_after=current['fn'],
        fixed=len(now_tp - prev_tp),
        lost=len(prev_tp - now_tp),
        fp_before=previous['fp'],
        fp_after=current['fp'],
        fp_added=len(added),
        fp_removed=len(old_false - inherited),
        review_before=previous['review'],
        review_after=current['review'],
    )
    details = []
    for r in updated:
        change = ''
        if r['status'] == 'TP' and r['reference'] not in prev_tp:
            change = 'fixed'
        if r['status'] == 'FN' and r['reference'] in prev_tp:
            change = 'lost'
        if r['status'] == 'FP' and r['predicted'] in added:
            change = 'extra'
        details.append(dict(match=match, change=change, **r))
    return result, details


def fragmentation(match, side, refs, old, new):
    """Assign each piece to at most one confident possession before counting splits."""
    refs = [r for r in refs if r['quality'] == 'ok' and r['side'] == side]

    def counts(episodes):
        pieces = Counter()
        for e in episodes:
            if e['side'] != side or not refs:
                continue
            overlap, key = max((min(e['end'], r['end']) - max(e['start'], r['start']), r['id']) for r in refs)
            if overlap >= max(0.299999, (e['end'] - e['start']) / 2):
                pieces[key] += 1
        return pieces

    before, after = counts(old), counts(new)
    splits = [{k for k, v in c.items() if v > 1} for c in (before, after)]
    return dict(
        match=match,
        side=side,
        team=TEAMS[match][side == 'away'],
        video=len(refs),
        split_before=len(splits[0]),
        split_after=len(splits[1]),
        reunited=sum(after[k] == 1 for k in splits[0]),
        disappeared=sum(after[k] == 0 for k in splits[0]),
        newly_split=len(splits[1] - splits[0]),
        excess_before=sum(before.values()) - len(before),
        excess_after=sum(after.values()) - len(after),
    )


def cases(match, old, new):
    before = {r['id']: r for r in old}
    for r in new:
        sources = [before[key] for key in r['sources']]
        if len(sources) == 1 and (r['start'], r['end']) == (sources[0]['start'], sources[0]['end']):
            continue
        yield dict(
            match=match,
            case_id=match + '-' + r['id'],
            start=r['start'],
            end=r['end'],
            side=r['side'],
            sources=' '.join(r['sources']),
            deflections=' '.join(r['deflections']),
            intervals=' '.join(f'{e["start"]:.2f}-{e["end"]:.2f}' for e in sources),
        )


def compute_support(data, cache, dest, name, new):
    artifacts = data / 'auto-ledger-v9' / name / 'artifacts'
    info = read(artifacts / 'meta.json')
    support = support_events(
        new,
        pl.read_parquet(artifacts / 'state.parquet'),
        pl.read_parquet(artifacts / 'tracks.parquet'),
        pl.read_parquet(cache / name / 'control.parquet'),
        read(cache / name / 'input.json'),
        read(data / 'auto-ledger-v9' / f'{name}-frozen.json')['side_map'],
        read(data / 'pass-authors-v3' / 'release' / f'{name}-reviewed.json')['preview']['rows'],
        (info['frame_width'], info['frame_height']),
    )
    (dest / name / 'support.json').write_text(json.dumps(support, indent=2, allow_nan=False))
    return support


def process(data, cache, dest):
    if cache.resolve() == dest.resolve() or cache.resolve() in dest.resolve().parents:
        raise ValueError('Keep the first review and its labels intact')
    summary = []
    splits = []
    automatic = []
    strict = []
    details = []
    changes = []
    for name in WINDOWS:
        old = read(cache / name / 'episodes.json')
        new = run(data, dest, name, cache=cache, refine=True)
        support = compute_support(data, cache, dest, name, new)
        refs = labels(cache / f'{name}.csv')
        changes.extend(cases(name, old, new))
        for side in ('home', 'away'):
            splits.append(fragmentation(name, side, refs, old, new))
            automatic.append(
                comparison(name, side, 'keeper', refs, old, [e for e in support if e['method'] != 'formation_review'])[
                    0
                ]
            )
            for kind in ('possession', 'keeper'):
                predictions = new if kind == 'possession' else support
                result, events = comparison(name, side, kind, refs, old, predictions)
                summary.append(result)
                details.extend(events)
                strict.append(comparison(name, side, kind, refs, old, predictions, 0.5, 2)[0])
    write_csv(dest / 'summary.csv', summary)
    write_csv(dest / 'fragmentation.csv', splits)
    write_csv(dest / 'automatic.csv', automatic)
    write_csv(dest / 'strict.csv', strict)
    write_csv(dest / 'audit.csv', details)
    write_csv(
        dest / 'changes.csv',
        changes,
        fields=['match', 'case_id', 'start', 'end', 'side', 'sources', 'deflections', 'intervals'],
    )


def review_rows(output):
    """Focus playback on the first join, and include every support signal, even without possession."""
    audit = {(r['match'], r['kind'], r['predicted']): r for r in read_csv(output / 'audit.csv') if r['predicted']}
    rows = []

    def add(match, kind, key, start, end, method, focus, intervals='', deflections=''):
        event = audit[match, kind, key]
        rows.append(
            dict(
                match=match,
                case_id=match + '-' + key,
                kind=kind,
                team=TEAMS[match][event['side'] == 'away'],
                start=start,
                end=end,
                focus=focus,
                method=method,
                intervals=intervals,
                deflections=deflections,
                status=event['status'],
                change=event['change'],
                reference=event['reference'],
                video_s=event['video_s'],
                model_s=event['model_s'],
                ref_end=event['ref_end'],
                pred_end=event['pred_end'],
            )
        )

    for c in read_csv(output / 'changes.csv'):
        add(
            c['match'],
            'possession',
            c['sources'].split()[0],
            c['start'],
            c['end'],
            'join',
            c['intervals'].split()[0].split('-')[1],
            c['intervals'],
            c['deflections'],
        )
    for match in WINDOWS:
        for e in read(output / match / 'support.json'):
            add(match, 'keeper', e['id'], str(e['start']), str(e['end']), e['method'], str(e['keeper']))
    return rows


def checked(rows, reviews):
    """Reject any edit in the evidence supplied to the video reviewer."""
    answers = {}
    for review in reviews:
        key = review['case_id']
        if key in answers or review['second_look'] not in ('true', 'false', 'unsure') or not review['note'].strip():
            raise ValueError(f'Invalid or repeated review for {key}')
        answers[key] = review
    for row in rows:
        key = row['case_id']
        answer = answers.pop(key, None)
        if not answer or any(answer.get(k) != str(v) for k, v in row.items()):
            raise ValueError(f'Stale or missing review for {key}')
        yield {**row, 'second_look': answer['second_look'], 'note': answer['note']}
    if answers:
        raise ValueError(f'Unexpected reviews: {list(answers)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v2'))
    parser.add_argument('--reviews', type=Path, help='CSV with the reviewed candidates, including second_look and note')
    args = parser.parse_args()
    process(args.data, args.cache, args.out)
    candidates = review_rows(args.out)
    if candidates and not args.reviews:
        write_csv(args.out / 'candidates.csv', [dict(r, second_look='', note='') for r in candidates])
    if args.reviews:
        results = list(checked(candidates, read_csv(args.reviews)))
        if results:
            write_csv(args.out / 'verified.csv', results)
            write_viewer(args.out, read(args.data / 'defense-v52' / 'manifest.json'), results, delta=True)
