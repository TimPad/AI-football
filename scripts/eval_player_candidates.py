"""Offline gallery test against saved local labels and held-out-match embeddings.

Run from repository root with --output <new local directory>. No database or
site assignments are read or changed. Generated exports contain private UUIDs.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl

from aifootball.analytics.player_candidates import Fragment, matching_suggestions, suggest_players

# Home / away in the annotated roster vs processor colours in these specific packages.
TEAMS = {'jwh': {'home': 'A', 'away': 'B'}, 'markhur': {'home': 'B'}, 'rehab': {'away': 'B'}}


def load(root, match):
    with np.load(root / 'emb' / f'tuned-{match}.npz') as arrays:
        index = {key: i for i, key in enumerate(arrays['keys'])}
        vectors = arrays['backbone']
    roster = json.loads((root / 'suspects/items.json').read_text())['roster']
    names = {}
    teams = {}
    for side, team in TEAMS[match].items():
        for r in roster[f'{match}:{side}']:
            pid = UUID(r['player'])
            names[pid] = r['name']
            teams[pid] = team
    raw = pl.read_parquet(root / 'clean-final' / f'{match}.parquet').sort('ts', 'key')
    grouped = raw.partition_by('fragment', maintain_order=True)
    records = {}
    fragments = []
    for group in grouped:
        row = group.row(0, named=True)
        tid = row['fragment']
        for field in ('team', 'player', 'side', 'seconds'):
            if group[field].n_unique() != 1:
                raise ValueError(f'Inconsistent annotation in {match} fragment {tid}')
        sources = {int(key.split('_')[0]) for key in group['key']}
        if len(sources) != 1:
            raise ValueError('Ambiguous original track')
        keys = [index[s] for k in group['key'] if (s := f'{match}/{k}.jpg') in index]
        pid = UUID(row['player'])
        if teams[pid] != TEAMS[match][row['side']]:
            raise ValueError('Roster mismatch')
        records[tid] = dict(origin=sources.pop(), pid=pid, side=row['side'], seconds=row['seconds'])
        fragments.append(Fragment(tid, row['team'], float(group['ts'][0]), float(group['ts'][-1]), vectors[keys]))
    return fragments, records, names, teams


def seed_examples(fragments, records, teams, *, latest=False):
    anchors = defaultdict(list)
    chosen = {}
    for f in sorted(fragments, key=lambda x: (x.start, x.track_id), reverse=latest):
        r = records[f.track_id]
        p = r['pid']
        if (
            len(anchors[p]) < 3
            and len(f.frames) >= 12
            and r['origin'] == f.track_id
            and teams[p] == f.team
            and not any(f.overlaps(g) for g in anchors[p])
        ):
            chosen[f.track_id] = p
            anchors[p].append(f)
    if set(anchors) != set(teams) or any(len(group) != 3 for group in anchors.values()):
        raise ValueError('This benchmark requires three reviewed examples per player')
    return chosen


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-9)


def closest(fragments, confirmed):
    """Same gallery and features as the strict check. Only rank by cosine."""
    groups = defaultdict(list)
    for f in fragments:
        if f.track_id in confirmed:
            groups[confirmed[f.track_id]].append(unit(f.frames))
    ids = sorted(groups)
    mean = np.mean([np.mean([v.mean(0) for v in groups[p]], axis=0) for p in ids], axis=0)

    def vector(v):
        return unit(unit(v - mean).mean(0))

    gallery = np.stack([unit(np.mean([vector(v) for v in groups[p]], axis=0)) for p in ids])
    return {
        f.track_id: ids[np.argmax(gallery @ vector(unit(f.frames)))]
        for f in fragments
        if len(f.frames) >= 6 and f.track_id not in confirmed
    }


def evaluate(root, m, *, latest=False, consensus=False):
    fs, rows, names, teams = load(root, m)
    first = seed_examples(fs, rows, teams, latest=latest)
    last = seed_examples(fs, rows, teams, latest=True) if consensus else {}
    seeds = first | last

    def predict(case, subset):
        a = {tid: p for tid, p in first.items() if p in subset}
        if not consensus:
            return suggest_players(case, a, subset)
        b = {tid: p for tid, p in last.items() if p in subset}
        return matching_suggestions(case, a, b, subset)

    if any(r['origin'] in seeds and tid not in seeds for tid, r in rows.items()):
        raise ValueError('Split source present in both gallery and queries')
    results = predict(fs, teams)
    nearest = closest(fs, seeds)
    # Simulate each missing identity separately. Its remaining test fragments must be rejected.
    missing = {}
    for p in teams:
        case = [f for f in fs if seeds.get(f.track_id) != p]
        alt = predict(case, {k: v for k, v in teams.items() if k != p})
        missing.update({k: v.candidate for k, v in alt.items() if rows[k]['pid'] == p})
    report = []
    for f in fs:
        i = f.track_id
        r = rows[i]
        p = r['pid']
        result = results.get(i)
        candidate = result.candidate if result else None
        report.append(
            dict(
                match=m,
                side=r['side'],
                track_id=i,
                source=r['origin'],
                start=f.start,
                end=f.end,
                seconds=round(r['seconds'], 6),
                frames=len(f.frames),
                truth=p,
                nearest=nearest.get(i),
                proposal=candidate,
                name=names.get(candidate, ''),
                reason=result.reason if result else 'seed',
                similarity=result.similarity if result else None,
                margin=result.margin if result else None,
                unknown_test=missing.get(i),
            )
        )
    summary = []
    for side in [*TEAMS[m], 'all']:
        group = [r for r in report if side in ('all', r['side'])]
        test = [r for r in group if r['reason'] != 'seed']
        summary.append(summarize(m, side, group, test))
    players = []
    for p in sorted(teams):
        anchors = [str(k) for k, v in seeds.items() if v == p]
        claims = [r for r in report if r['proposal'] == p]
        players.append(
            dict(
                match=m,
                team=teams[p],
                player_id=p,
                name=names[p],
                confirmed=' '.join(anchors),
                proposed=' '.join(str(r['track_id']) for r in claims),
                review_count=len(claims),
                wrong=sum(r['truth'] != p for r in claims),
                available=sum(r['truth'] == p and r['reason'] != 'seed' for r in report),
            )
        )
    return report, summary, players


def summarize(m, side, group, test):
    proposed = [r for r in test if r['proposal']]
    wrong = [r for r in proposed if r['proposal'] != r['truth']]
    top = [r for r in test if r['nearest']]
    return dict(
        match=m,
        side=side,
        n=len(group),
        seeds=len(group) - len(test),
        test=len(test),
        closest=len(top),
        closest_wrong=sum(r['nearest'] != r['truth'] for r in top),
        proposed=len(proposed),
        correct=len(proposed) - len(wrong),
        wrong=len(wrong),
        abstain=len(test) - len(proposed),
        unknown_wrong=sum(bool(r['unknown_test']) for r in test),
        test_seconds=round(sum(r['seconds'] for r in test), 2),
        proposed_seconds=round(sum(r['seconds'] for r in proposed), 2),
        wrong_seconds=round(sum(r['seconds'] for r in wrong), 2),
    )


def write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/people-reid'))
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        '--consensus', action='store_true', help='Require matching suggestions with first and last galleries'
    )
    modes.add_argument('--latest', action='store_true', help='Use the last eligible examples instead of the first')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    all_rows, all_stats, all_players = [], [], []
    for m in TEAMS:
        report, summary, players = evaluate(args.data, m, latest=args.latest, consensus=args.consensus)
        all_rows.extend(report)
        all_stats.extend(summary)
        all_players.extend(players)
        print(m, dict(Counter(r['reason'] for r in report)))
    total = summarize('all', 'all', all_rows, [r for r in all_rows if r['reason'] != 'seed'])
    print(total)
    write(args.output / 'audit.tsv', all_rows)
    write(args.output / 'players.tsv', all_players)
    write(args.output / 'summary.tsv', all_stats + [total])


if __name__ == '__main__':
    main()
