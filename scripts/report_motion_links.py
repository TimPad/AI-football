"""Summarize reviewed boundaries independently from the player's time gain."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scripts.eval_motion_links import GAMES, read
from scripts.prepare_motion_links import geometry


def covered_seconds(observations, spans, cadence):
    """Only adjacent measured frames count. Intersect with union of ball-possession intervals."""
    intervals = sorted(spans)
    merged = []
    for a, b in intervals:
        if b <= a:
            raise ValueError('Invalid possession')
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    ts = np.asarray(observations)
    dt = np.diff(ts)
    if np.any(dt <= 0) or cadence <= 0:
        raise ValueError('Invalid time axis')
    use = dt <= cadence * 1.12
    start = ts[:-1][use]
    end = ts[1:][use]
    live = 0.0
    for a, b in merged:
        if len(start) and a < end[-1] and b > start[0]:
            live += float(np.maximum(0, np.minimum(end, b) - np.maximum(start, a)).sum())
    return float(dt[use].sum()), live


def ledger(folder, rows, attachments, episodes):
    links = {}
    for g in GAMES:
        x = read(folder, g)
        tracks = {t['track_id']: t for t in x['run']['tracks']['tracks']}
        boxes = geometry(attachments / x['run']['storage_key'] / 'tracks.parquet', tracks)
        owners = {int(i): a['player_id'] for i, a in x['ass'].items() if a['player_id']}
        spans = [(e['start'], e['end']) for e in json.loads(episodes[g].read_text())]
        cadence = 1 / (30 if g in 'jh' else 25)
        for r in rows:
            if r['g'] != g or r['label'] != 'anchor':
                continue
            i, j = r['a'], r['b']
            known, free = (i, j) if i in owners else (j, i)
            assert free not in owners
            full, live = covered_seconds(boxes[free][:, 0], spans, cadence)
            links[r['key']] = dict(
                g=g, track=free, owner=owners[known], full=full, live=live, intervals=tracks[free]['intervals']
            )
    return links


def time_credits(links, grades):
    """Conservative global veto if even different runs propose incompatible owners for the same free track."""
    targets = defaultdict(set)
    for k, item in links.items():
        if grades[k][0] == 'ok':
            targets[item['g'], item['track']].add(item['owner'])
    blocked = {p for p, owners in targets.items() if len(owners) > 1}
    indexes = defaultdict(dict)
    for k, item in links.items():
        if grades[k][0] == 'ok':
            indexes[item['g'], item['owner']][item['track']] = item['intervals']
    for (g, _), members in indexes.items():
        for i, a in members.items():
            for j, b in members.items():
                if i < j and any(max(l, x) < min(r, y) for l, r in a for x, y in b):
                    blocked.update([(g, i), (g, j)])
    return {k: v for k, v in links.items() if grades[k][0] == 'ok' and (v['g'], v['track']) not in blocked}


def summarize(keys, grades, credits):
    tags = Counter(grades[k][0] for k in keys)
    fragments = {(credits[k]['g'], credits[k]['track']): credits[k] for k in keys if k in credits}
    return dict(
        total=len(keys),
        ok=tags['ok'],
        wrong=tags['wrong'],
        unclear=tags['unclear'],
        fragments=len(fragments),
        seconds=round(sum(p['full'] for p in fragments.values()), 3),
        in_possession=round(sum(p['live'] for p in fragments.values()), 3),
    )


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(rows)


def report(folder, attachments, episodes):
    data = json.loads((folder / 'result.json').read_text())
    grades = json.loads((folder / 'grades.json').read_text())
    teams = json.loads((folder.parent / 'v21-organizer' / 'checked.json').read_text())
    batches = data['variants']
    keys = sorted({k for p in batches.values() for k in p['keys']})
    if set(keys) != set(grades) or any(row[0] not in ('ok', 'wrong', 'unclear') for row in grades.values()):
        raise ValueError('Review mismatch')
    rows = {r['key']: r for r in data['rows'] if r['key'] in grades}
    links = ledger(folder, rows.values(), attachments, episodes)
    credits = time_credits(links, grades)
    matrix = []
    summary = []
    for name, p in batches.items():
        s = summarize(p['keys'], grades, credits)
        checks = p['stats']
        summary.append(
            dict(
                method=name,
                **s,
                same_id=sum(x['yes'] for x in checks.values()),
                different_id=sum(x['no'] for x in checks.values()),
            )
        )
        for g in GAMES:
            for team in ('A', 'B'):
                side = [k for k in p['keys'] if rows[k]['g'] == g and rows[k]['team'] == team]
                matrix.append(
                    dict(method=name, game=g, side=teams[g]['teams'][team], **summarize(side, grades, credits))
                )
    table(folder / 'variants.csv', summary)
    table(folder / 'teams.csv', matrix)
    details = []
    for k, r in rows.items():
        p = credits.get(k)
        details.append(
            dict(
                key=k,
                team=teams[r['g']]['teams'][r['team']],
                start=r['start'],
                end=r['end'],
                verdict=grades[k][0],
                reason=grades[k][1],
                csrt=int(k in batches['CSRT']['keys']),
                lomo=int(k in batches['LOMO']['keys']),
                free_track=links[k]['track'] if k in links else '',
                credited_track=p['track'] if p else '',
                methods='|'.join(name for name, v in batches.items() if k in v['keys']),
            )
        )
    table(folder / 'audit.csv', details)
    print('union', summarize(keys, grades, credits))
    for s in summary:
        if s['method'] in (
            'CV',
            'KF',
            'BiKF',
            'IMM',
            'KCF',
            'CSRT',
            'Hybrid',
            'LOMO',
            'CV+KF+BiKF+IMM+KCF+CSRT+Hybrid',
        ):
            print(*s.values())
    for s in matrix:
        if s['method'] == 'CSRT':
            print(*s.values())
    detail = {k: dict(track=p['track'], seconds=p['full'], in_possession=p['live']) for k, p in credits.items()}
    (folder / 'credits.json').write_text(json.dumps(detail))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--attachments', type=Path, default=Path('data/service/attachments/track-review'))
    parser.add_argument('--shaur', type=Path, required=True)
    parser.add_argument('--four', type=Path, default=Path('output/tactical-v11'))
    opts = parser.parse_args()
    paths = {
        g: opts.four / name / 'episodes.json'
        for g, name in zip('jmrh', ('jwh', 'markhur', 'reservoir', 'rehab'), strict=True)
    }
    report(opts.folder, opts.attachments, dict(paths, s=opts.shaur))
