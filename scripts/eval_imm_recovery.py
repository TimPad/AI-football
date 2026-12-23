"""Re-evaluate V25 rejections without modifying organizer data or the reference results."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.eval_imm_cascade import differences, load_gallery
from scripts.eval_motion_links import CUTOFF, GAMES, read
from scripts.prepare_motion_links import geometry
from scripts.report_motion_links import ledger, table, time_credits

from aifootball.analytics.imm_recovery import recover


def predict_game(folder, g, rows, attachments):
    x = read(folder, g)
    tracks = {r['track_id']: r for r in x['run']['tracks']['tracks']}
    boxes = geometry(attachments / x['run']['storage_key'] / 'tracks.parquet', tracks)
    source = x['run']['manifest']['source_video']
    pairs = {r['key']: r for r in json.loads((folder / f'{g}-pairs.json').read_text())}
    measurements = {}
    for path in folder.glob(f'{g}-measure*.jsonl'):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item['key'] in measurements:
                raise ValueError('Duplicate measurement')
            measurements[item['key']] = item
    if (
        not rows
        or len(pairs) != len(rows)
        or pairs.keys() != {r['key'] for r in rows}
        or pairs.keys() != measurements.keys()
    ):
        raise ValueError(f'Incomplete data for {g}')
    for r in rows:
        k = r['key']
        p, obs = pairs[k], measurements[k]
        if any(p[key] != r[key] for key in ('a', 'b', 'g', 'team', 'sim', 'gap')) or (
            p['left'][-1][0] != r['start']
            or p['right'][0][0] != r['end']
            or max(abs(obs['pts'][2] - r['start']), abs(obs['pts'][4] - r['end'])) > 0.0175
        ):
            raise ValueError(f'Inconsistent reference for {k}')
    return recover(
        rows,
        x,
        pairs,
        measurements,
        load_gallery(folder.parent / 'v23-appearance', g, x),
        boxes,
        1 / (30 if g in 'jh' else 25),
        (source['width'], source['height']),
        CUTOFF,
    )


def evaluate(folder, attachments, episodes):
    data = json.loads((folder / 'result.json').read_text())
    rows = {r['key']: r for r in data['rows']}
    if len(rows) != len(data['rows']) or {r['g'] for r in rows.values()} != set(GAMES):
        raise ValueError('Duplicate pair or wrong match set')
    runs = {g: predict_game(folder, g, [r for r in rows.values() if r['g'] == g], attachments) for g in GAMES}
    base = set().union(*(s['base'] for s in runs.values()))
    added = {k: method for s in runs.values() for k, method in s['recovered'].items()}
    held = {k: reason for s in runs.values() for k, reason in s['rejected'].items()}
    checks = set().union(*(s['extra_controls'] for s in runs.values()))
    if set(added) - held.keys() or base & held.keys():
        raise ValueError('Only V25 rejections can be reconsidered')
    # Video assessments enter after prediction. Keep the denominator and time ledger identical to V25.
    reference = json.loads((folder / 'cascade.json').read_text())
    grades = json.loads((folder / 'grades.json').read_text())
    reference_rows = reference['boundaries']
    if (
        base != {r['key'] for r in reference_rows if r['guarded']}
        or held != {r['key']: r['held'] for r in reference_rows if r['held']}
        or any(grades[r['key']][0] != r['verdict'] for r in reference_rows)
        or set(grades) != {k for batch in data['variants'].values() for k in batch['keys']}
        or any(item[0] not in ('ok', 'wrong', 'unclear') for item in grades.values())
    ):
        raise ValueError('Stale baseline or incomplete review')
    links = ledger(folder, [r for k, r in rows.items() if k in grades], attachments, episodes)
    credits = time_credits(links, grades)
    names = json.loads((folder.parent / 'v21-organizer' / 'checked.json').read_text())
    variants = {'V25': base, 'V26': base | added.keys()}
    summary = []
    sides = []
    for name, keys in variants.items():
        stats = differences(keys, base, grades, credits)
        summary.append(dict(method=name, **stats))
        for g in GAMES:
            for team in 'AB':
                side = {k for k, r in rows.items() if r['g'] == g and r['team'] == team}
                sides.append(
                    dict(
                        method=name,
                        game=g,
                        team=names[g]['teams'][team],
                        candidates=len(side),
                        held_ok=sum(grades[k][0] == 'ok' for k in side & held.keys()),
                        **differences(side & keys, side & base, grades, credits),
                    )
                )
    changes = []
    for key in sorted(held, key=lambda k: (GAMES.index(rows[k]['g']), rows[k]['start'])):
        r = rows[key]
        g = r['g']
        e = runs[g]['evidence'].get(key)
        changes.append(
            dict(
                key=key,
                game=g,
                team=names[g]['teams'][r['team']],
                start=r['start'],
                end=r['end'],
                previous=held[key],
                recovered=added.get(key, ''),
                blocked=runs[g]['conflicts'].get(key, ''),
                verdict=grades[key][0],
                note=grades[key][1],
                **{
                    field: value
                    for field, value in zip(
                        ('shirt', 'shorts', 'socks', 'shoes'), e.parts if e else [None] * 4, strict=True
                    )
                },
                **{
                    field: asdict(e.view)[field] if e else None
                    for field in ('edge', 'feet_clipped', 'pan', 'camera_quality')
                },
            )
        )
    counts = Counter(rows[k]['label'] for k in checks)
    results = dict(summary=summary, teams=sides, changes=changes, extra_controls=sorted(checks), control_labels=counts)
    (folder / 'recovery.json').write_text(json.dumps(results, ensure_ascii=False, allow_nan=False))
    table(folder / 'recovery-summary.csv', summary)
    table(folder / 'recovery-teams.csv', sides)
    table(folder / 'recovery-changes.csv', changes)
    print(summary)
    print('Recovered', Counter(added.values()), 'additional controls', counts)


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
    evaluate(opts.folder, opts.attachments, dict(paths, s=opts.shaur))
