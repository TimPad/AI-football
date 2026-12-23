"""Compare CSRT-first IMM proposals against CSRT and simultaneous scoring on identical V24 inputs."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import cv2
from scripts.eval_motion_links import CUTOFF, GAMES, read
from scripts.report_motion_links import ledger, summarize, table, time_credits

from aifootball.analytics.imm_cascade import boundary_support, cascade


def load_gallery(root, game, snapshot):
    """Reject stale or unordered V23 samples, e.g. after a track has been split."""
    tracks = {t['track_id']: t['intervals'] for t in snapshot['run']['tracks']['tracks']}
    stamps = json.loads((root / f'{game}-times.json').read_text())

    def crops(track):
        image = cv2.imread(str(root / 'crops' / f'{game}{track}.jpg'))
        ts = stamps.get(str(track), [])
        if (
            image is None
            or image.shape != (128 * len(ts), 64, 3)
            or any(t >= u for t, u in pairwise(ts))
            or any(not any(a - 0.001 <= t <= b + 0.001 for a, b in tracks[track]) for t in ts)
        ):
            raise ValueError(f'Invalid gallery for {game}{track}')
        return image.reshape(-1, 128, 64, 3)

    return crops


def predict(folder, rows):
    proposed = defaultdict(set)
    controls = defaultdict(set)
    evidence = {}
    held = {}
    for g in GAMES:
        game = [r for r in rows if r['g'] == g]
        measures = {}
        for file in folder.glob(f'{g}-measure*.jsonl'):
            for line in file.read_text().splitlines():
                item = json.loads(line)
                if item['key'] in measures:
                    raise ValueError('Duplicate measurement')
                measures[item['key']] = item
        if not game or measures.keys() != {r['key'] for r in game}:
            raise ValueError(f'Incomplete measurements for {g}')

        snapshot = read(folder, g)
        crops = load_gallery(folder.parent / 'v23-appearance', g, snapshot)

        def support(r, load=crops, obs=measures):
            info = boundary_support(obs[r['key']], load(r['a']), load(r['b']))
            evidence[r['key']] = asdict(info)
            return info

        batch, reference, rejected = cascade(game, snapshot, support, CUTOFF)
        for name in batch:
            proposed[name].update(batch[name])
            controls[name].update(reference[name])
        held.update(rejected)
    return proposed, controls, evidence, held


def differences(keys, base, grades, credits):
    """Report both directions. Time is the net change after de-duplicating each complete set."""
    stats = summarize(keys, grades, credits)
    before = summarize(base, grades, credits)
    for prefix, pairs in [('added', keys - base), ('lost', base - keys)]:
        counts = Counter(grades[k][0] for k in pairs)
        for tag in ('ok', 'wrong', 'unclear'):
            stats[f'{prefix}_{tag}'] = counts[tag]
    for metric in ('fragments', 'seconds', 'in_possession'):
        stats[f'delta_{metric}'] = round(stats[metric] - before[metric], 3)
    return stats


def evaluate(folder, attachments, episodes):
    data = json.loads((folder / 'result.json').read_text())
    rows = {r['key']: r for r in data['rows']}
    if len(rows) != len(data['rows']):
        raise ValueError('Duplicate candidate')
    variants, controls, evidence, held = predict(folder, list(rows.values()))
    base = variants['csrt']
    for method, ref in [('csrt', 'CSRT'), ('mean', 'IMM+CSRT')]:
        if variants[method] != set(data['variants'][ref]['keys']):
            raise ValueError('CSRT or joint reference changed')
    if variants['union'] != base | set(data['variants']['IMM']['keys']):
        raise ValueError('IMM reference changed')
    # Only open the video verdicts after predictions are complete.
    grades = json.loads((folder / 'grades.json').read_text())
    expected = {k for variant in data['variants'].values() for k in variant['keys']}
    if set(grades) != expected or any(v[0] not in ('ok', 'wrong', 'unclear') for v in grades.values()):
        raise ValueError('Review the changed boundaries before reporting')
    links = ledger(folder, [r for k, r in rows.items() if k in grades], attachments, episodes)
    credits = time_credits(links, grades)
    teams = json.loads((folder.parent / 'v21-organizer' / 'checked.json').read_text())
    summary = []
    matrix = []
    for name, keys in variants.items():
        labels = Counter(rows[k]['label'] for k in controls[name])
        stats = differences(keys, base, grades, credits)
        summary.append(dict(method=name, **stats, same_id=labels['yes'], different_id=labels['no']))
        print(name, stats, dict(labels))
        for g in GAMES:
            for team in 'AB':
                side = {k for k, r in rows.items() if r['g'] == g and r['team'] == team}
                matrix.append(
                    dict(
                        method=name,
                        game=g,
                        team=teams[g]['teams'][team],
                        candidates=len(side),
                        **differences(keys & side, base & side, grades, credits),
                    )
                )
    table(folder / 'comparison.csv', summary)
    table(folder / 'comparison-teams.csv', matrix)
    old = {(credits[k]['g'], credits[k]['track']) for k in base if k in credits}
    records = []
    for k in sorted(set.union(*variants.values()), key=lambda k: (rows[k]['g'], rows[k]['start'], k)):
        r = rows[k]
        tag, note = grades[k]
        credit = credits.get(k)
        counted = credit and (r['g'], credit['track']) in old
        records.append(
            dict(
                key=k,
                game=r['g'],
                team=teams[r['g']]['teams'][r['team']],
                start=r['start'],
                end=r['end'],
                label=r['label'],
                verdict=tag,
                reason=note,
                **{name: int(k in keys) for name, keys in variants.items()},
                held=held.get(k, ''),
                **{col: evidence.get(k, {}).get(col) for col in ('distance', 'kit', 'boots', 'stability')},
                free_track=links[k]['track'] if k in links else None,
                credited_track=credit['track'] if credit else None,
                seconds=round(credit['full'], 6) if credit else 0,
                in_possession=round(credit['live'], 6) if credit else 0,
                credited_in_base=bool(counted),
            )
        )
    table(folder / 'boundaries.csv', records)
    (folder / 'cascade.json').write_text(
        json.dumps(
            dict(
                summary=summary,
                by_team=matrix,
                boundaries=records,
                extra_controls=sorted(controls['guarded'] - controls['csrt']),
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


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
