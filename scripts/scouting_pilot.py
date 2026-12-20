"""Reproduce the scouting research from one local static-api release. No network or DB."""

import argparse
import json
import math
from base64 import urlsafe_b64encode
from collections import Counter
from pathlib import Path

VIDEO = urlsafe_b64encode(b'period=all&source=video').decode().rstrip('=')
LANES = ('left', 'centre', 'right')


def classify(p, length, width):
    """Use the direction of this pass only. The video coordinate origin is top left."""
    if p.get('attacking_direction') not in ('left', 'right') or type(p.get('success')) is not bool:
        return None
    pair = (p.get('start_xy'), p.get('end_xy'))
    for point in pair:
        if not isinstance(point, list) or len(point) != 2:
            return None
        if not all(type(v) in (float, int) and 0 <= v <= bound for v, bound in zip(point, (length, width))):
            return None
    (start, _), (end, y) = pair
    if p['attacking_direction'] == 'left':
        start, end, y = length - start, length - end, width - y
    line = length * 2 / 3
    margin = min(abs(start - line), abs(end - line), abs(y - width / 3), abs(y - 2 * width / 3))
    return {
        'cross_half': start < length / 2 <= end,
        'long': (start < length / 4 and end >= length / 2) or (start < length / 2 and end >= 3 * length / 4),
        'into_third': start < line <= end,
        'end_lane': 'left' if y < width / 3 else 'centre' if y < 2 * width / 3 else 'right',
        'near_boundary': margin < 0.5,
    }


def totals(events):
    valid = [e for e in events if e['geometry'] is not None]
    counts = {'mapped': len(events), 'classified': len(valid)}
    for key in ('cross_half', 'long', 'into_third'):
        selected = [e for e in valid if e['geometry'][key]]
        counts[key] = len(selected)
        counts[key + '_ok'] = sum(e['success'] for e in selected)
    entries = [e for e in valid if e['geometry']['into_third'] and e['success']]
    counts['verified_flag'] = sum(e['verified'] is True for e in entries)
    for lane in LANES:
        rows = [e for e in entries if e['geometry']['end_lane'] == lane]
        counts[lane] = len(rows)
        counts[lane + '_interior'] = sum(not e['geometry']['near_boundary'] for e in rows)
    return counts


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def side_facts(stats, side):
    source = stats['source']
    if stats['period'] != 'all' or source['kind'] != 'cv_auto' or source['clock_basis'] != 'video':
        raise ValueError('Нужны данные за весь доступный интервал с таймкодами видео')
    length, width = (stats['pitch'][k] for k in ('length_m', 'width_m'))
    if not all(math.isfinite(v) and v > 0 for v in (length, width)):
        raise ValueError('Неверные размеры площадки')
    rows = {r['key']: r for r in stats['rows']}
    counts = {}
    for key in ('passes_total', 'shots_total', 'shots_on_target'):
        r = rows[key]
        value = r[side]['value']
        if r['source'] != 'cv_auto' or r['coverage'] not in ('partial', 'complete') or value is None:
            raise ValueError(f'Нет совместимых данных видео для {key}')
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or int(value) != value:
            raise ValueError(f'Неверное число событий {key}')
        counts[key] = int(value)
    events = []
    seen = set()
    for p in stats['passes']:
        if not p['id'] or p['id'] in seen or p['source'] != 'cv_auto' or p['side'] not in ('home', 'away'):
            raise ValueError('Повтор или несовместимый источник передачи')
        seen.add(p['id'])
        if p['side'] == side:
            events.append({**p, 'geometry': classify(p, length, width)})
    counts.update(totals(events))
    counts['shots_mapped'] = sum(t['side'] == side for t in stats['shots'])
    if counts['mapped'] > counts['passes_total'] or counts['shots_mapped'] > counts['shots_total']:
        raise ValueError('Карта и сводка не согласованы')
    return {
        'side': side,
        'counts': counts,
        'events': events,
        'player_shots': {v['player_id']: v['shot'] for v in stats['video_players'] if v['side'] == side},
    }


def report(release, team_id, match_id=None):
    matches = []
    total = Counter()
    for path in sorted((release / 'public' / 'matches').glob('*/index.json')):
        m = read(path)
        sides = [s for s in ('home', 'away') if m[s + '_team_id'] == team_id]
        if not sides or (match_id and m['id'] != match_id):
            continue
        if len(sides) != 1 or m['id'] != path.parent.name or m['status'] != 'ended':
            raise ValueError(f'Неоднозначный или незавершённый матч {path.parent.name}')
        side = sides[0]
        other = 'away' if side == 'home' else 'home'
        stats = read(path.parent / 'action-stats' / f'q-{VIDEO}.json')
        facts = side_facts(stats, side)
        total.update(facts['counts'])
        matches.append(
            {
                'match_id': m['id'],
                'date': m['scheduled_at'],
                'team': m[side + '_name'],
                'opponent': m[other + '_name'],
                'source': stats['source'],
                'coverage': stats['coverage'],
                'against': side_facts(stats, other)['counts'],
                **facts,
            }
        )
    if not matches:
        raise ValueError('В этом срезе нет подходящих матчей')
    matches.sort(key=lambda m: m['date'])
    return {'release': release.name, 'team_id': team_id, 'matches': matches, 'total': dict(total)}


def markdown(data):
    matches = data['matches']
    lines = [
        f'# {matches[-1]["team"]} · наблюдения по видео',
        '',
        f'Срез `{data["release"]}` · матчей {len(matches)}. Черновик для проверки.',
        'Удары и передачи посчитаны по распознанным событиям. Один розыгрыш может содержать несколько входов.',
        '',
        '| Соперник | В треть, точно / попыток | Слева / центр / справа | Длинные, точно / попыток | Удары свои / чужие |',
        '|---|---:|---:|---:|---:|',
    ]
    for m in matches:
        c = m['counts']
        lanes = ' / '.join(str(c[lane]) for lane in LANES) if c['into_third_ok'] else '—'
        third = f'{c["into_third_ok"]} / {c["into_third"]}' if c['into_third'] else '—'
        long_passes = f'{c["long_ok"]} / {c["long"]}' if c['long'] else '—'
        lines.append(
            f'| {m["date"][:10]} · {m["opponent"]} | {third} | {lanes} | {long_passes} | '
            f'{c["shots_total"]:g} / {m["against"]["shots_total"]:g} |'
        )
    t = data['total']
    partial = sum(
        m['source'].get('analysis_scope') == 'continuous_excerpt'
        or any(m['coverage'].get(k) != 'complete' for k in ('shots', 'passes'))
        for m in matches
    )
    lines += [
        '',
        f'Матчей с неполным покрытием или фрагментом записи — {partial} из {len(matches)}.',
        f'Передач с пригодными координатами и направлением атаки — {t["classified"]} из {t["passes_total"]}.',
        f'Распознанных ударов команды — {t["shots_total"]}. На карте есть {t["shots_mapped"]}.',
    ]
    if t['into_third_ok']:
        lines.append(
            f'Входы пасом в треть — {t["into_third_ok"]} из {t["into_third"]} по данным алгоритма. '
            f'Приём слева — {t["left"]}, в центре — {t["centre"]}, справа — {t["right"]}.'
        )
    lines += [
        f'Длинных передач среди всех попыток пересечь среднюю линию пасом — {t["long"]} из {t["cross_half"]}.'
        if t['cross_half']
        else 'Для оценки длины нет подходящих передач через среднюю линию.',
        'Длинные передачи определены по переходам между четвертями 1→3, 1→4, 2→4. Высота мяча неизвестна.',
        'Для оценки прессинга и подключений вратаря нужна отдельная разметка.',
        '',
        '## Где проверить предполагаемые входы на записи',
        '',
    ]
    for m in matches:
        markers = []
        for e in sorted(m['events'], key=lambda e: e['start_ms'] or 0):
            g = e['geometry']
            if g and g['into_third'] and e['success'] and e['start_ms'] is not None:
                minute, ms = divmod(e['start_ms'], 60000)
                lane = 'ЛЦП'[LANES.index(g['end_lane'])]
                markers.append(f'{minute:02d}:{ms // 1000:02d} {lane}')
        lines.append(f'- {m["opponent"]} — ' + (', '.join(markers) or 'нет точек с таймкодом'))
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('--team-id', required=True)
    parser.add_argument('--match-id')
    parser.add_argument('--json', action='store_true', help='Локальная сверка с ID и координатами')
    args = parser.parse_args()
    result = report(args.release, args.team_id, args.match_id)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else markdown(result))
