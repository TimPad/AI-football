"""Link the alignment log to local match videos. Second-look annotations are optional."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from scripts.tactical_review import TEAMS, read, write_csv


def read_csv(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def annotate(events, output):
    second = {}
    for name in TEAMS:
        path = output / f'{name}-press.csv'
        if path.exists():
            for row in read_csv(path):
                key = (name, 'press', row['id'])
                if key in second:
                    raise ValueError(f'Duplicate review {key}')
                second[key] = row
    path = output / 'exits-spot.csv'
    if path.exists():
        for row in read_csv(path):
            key = (row['match'], 'exit', row['id'])
            if key in second:
                raise ValueError(f'Duplicate review {key}')
            second[key] = row

    for e in events:
        key = (e['match'], e['kind'], e['predicted'])
        decision = second.pop(key, None)
        if decision and (e['status'] not in ('FP', 'review') or decision['verdict'] not in ('true', 'false', 'unsure')):
            raise ValueError(f'Unexpected review for {key}')
        e['second_look'] = decision['verdict'] if decision else ''
        e['note'] = decision['note'] if decision else ''
    if second:
        raise ValueError(f'Stale event IDs {list(second)}')
    # A supported late signal may be the very episode marked missed in the first
    # alignment. Only link reviewed pairs, retaining both original rows.
    for event in events:
        event['linked_to'] = ''
    path = output / 'links.csv'
    if path.exists():
        for link in read_csv(path):
            group = [e for e in events if e['match'] == link['match'] and e['kind'] == link['kind']]
            refs = [e for e in group if e['status'] == 'FN' and e['reference'] == link['reference']]
            signals = [e for e in group if e['second_look'] == 'true' and e['predicted'] == link['id']]
            if len(refs) != 1 or len(signals) != 1:
                raise ValueError(f'Unmatched manual pair {link}')
            ref, signal = refs[0], signals[0]
            if ref['side'] != signal['side'] or ref['linked_to'] or signal['linked_to']:
                raise ValueError(f'Inconsistent manual pair {link}')
            ref['linked_to'] = signal['predicted']
            signal['linked_to'] = ref['reference']
    return events


def render(output, manifest):
    events = annotate(read_csv(output / 'audit.csv'), output)
    write_csv(output / 'checked.csv', events)
    followup = []
    for group in read_csv(output / 'summary.csv'):
        key = {k: group[k] for k in ('match', 'team', 'side', 'kind')}
        if key['kind'] not in ('press', 'exit'):
            continue
        group_events = [e for e in events if all(e[k] == v for k, v in key.items())]
        selected = [e for e in group_events if e['status'] in ('FP', 'review')]
        counts = Counter(e['second_look'] for e in selected)
        linked = sum(bool(e['linked_to']) for e in selected)
        followup.append(
            dict(
                **key,
                detected=group['detected'],
                matched=group['tp'],
                shifted=linked,
                additional=counts['true'] - linked,
                supported=int(group['tp']) + counts['true'],
                missed=int(group['fn']) - linked,
                rejected=counts['false'],
                unsure=counts['unsure'],
                unchecked=counts[''],
            )
        )
    write_csv(output / 'second-look.csv', followup)
    totals = []
    for row in read_csv(output / 'summary.csv'):
        checked = next((v for v in followup if all(row[k] == v[k] for k in ('match', 'side', 'kind'))), None)
        totals.append(
            {
                'Матч': ' — '.join(TEAMS[row['match']]),
                'С мячом': row['team'],
                'Эпизод': {
                    'keeper': 'Вратарь за центром',
                    'possession': 'Владение',
                    'press': 'Прессинг',
                    'exit': 'Успешный выход',
                }[row['kind']],
                'Сигналы': row['detected'],
                'Найдено': checked['supported'] if checked else row['tp'],
                'Пропуски по разметке': checked['missed'] if checked else row['fn'],
                'Лишние по разметке для владений или отклонённые для событий': checked['rejected']
                if checked
                else row['fp'],
                'Спорно': checked['unsure'] if checked else row['review'],
                'Ожидает проверки': checked['unchecked'] if checked else 0,
            }
        )
    write_csv(output / 'totals.csv', totals)
    write_viewer(output, manifest, events)


def write_viewer(output, manifest, events, *, delta=False):
    videos = {m: quote(os.path.relpath(manifest[m]['video'], output)) for m in TEAMS}
    payload = json.dumps(dict(videos=videos, events=events, teams=TEAMS, delta=delta), ensure_ascii=False).replace(
        '<', r'\u003c'
    )
    html = Path(__file__).with_name('tactical_report.html').read_text()
    (output / 'index.html').write_text(html.replace('/*DATA*/', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--manifest', type=Path, default=Path('data/evals/defense-v52/manifest.json'))
    args = parser.parse_args()
    render(args.out, read(args.manifest))
