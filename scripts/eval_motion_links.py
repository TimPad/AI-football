"""Evaluate motion-based V23 links, keeping validation labels separate from scores."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aifootball.analytics.appearance_chains import overlaps
from aifootball.analytics.motion_links import motion_features, mutual, score, variants

GAMES = 'sjmrh'
CUTOFF = 0.64


def read(folder, g):
    with gzip.open(folder / 'backup' / f'{g}.json.gz') as f:
        return json.load(f)


def combine(folder, g, partial=False):
    pairs = json.loads((folder / f'{g}-pairs.json').read_text())
    cache = folder / f'{g}-features.json'
    features = json.loads(cache.read_text()) if cache.exists() else {}
    obs = {}
    for path in folder.glob(f'{g}-measure*.jsonl'):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item['key'] in obs:
                raise ValueError('Repeated observation')
            obs[item['key']] = item
    expected = {row['key'] for row in pairs}
    if not partial and set(obs) != expected:
        raise ValueError(f'{g}: measured {len(obs)} of {len(pairs)}')
    meta = read(folder, g)
    tr = meta['run']['tracks']
    tracks = {t['track_id']: t for t in tr['tracks']}
    groups = {i: p['track_ids'] for p in tr['groups'] for i in p['track_ids']}
    owners = {int(i): a['player_id'] for i, a in meta['ass'].items() if a['player_id']}
    auto = {int(i) for batch in tr.get('manual_hybrid', {}).values() for i in batch['auto']}
    for version in ('v22-chains', 'v23-appearance'):
        auto.update(
            change['track']
            for change in json.loads((folder.parent / version / 'verified.json').read_text())[g]['changes']
        )
    by_player = defaultdict(list)
    for i, owner in owners.items():
        by_player[owner].append(i)
    output = []
    roster = {
        r['player_id']: r['side']
        for r in meta['context']['rosters']
        if r['player_id'] not in meta['run']['absent_players']
    }
    for r in pairs:
        key = r['key']
        if key not in obs:
            continue
        visual = obs[key]
        start = r.pop('left')[-1][0]
        end = r.pop('right')[0][0]
        pts_delta = max(abs(visual['pts'][2] - start), abs(visual['pts'][4] - end))
        if pts_delta > 0.0175:
            raise ValueError('Timebase mismatch')
        if not partial or key not in features:
            features[key] = motion_features(visual)
        i, j = r['a'], r['b']
        label = None
        if i in owners and j in owners:
            label = 'known' if i in auto or j in auto else ('yes' if owners[i] == owners[j] else 'no')
        else:
            group = groups.get(i, [i]) + groups.get(j, [j])
            ids = {owners[k] for k in group if k in owners}
            label = 'free'
            if len(ids) > 1:
                label = 'veto'
            elif ids:
                p = next(iter(ids))
                if roster.get(p) != meta['run']['side_map'][r['team']] or any(
                    overlaps(tracks[k], tracks[n]) for k in group if k not in owners for n in by_player[p]
                ):
                    label = 'veto'
                elif i in owners or j in owners:
                    label = 'anchor'
        output.append(dict(**r, **features[key], start=start, end=end, label=label, pts_delta=pts_delta))
    cache.write_text(json.dumps(features))
    return output


def evaluate(rows):
    out = {}
    tags = np.array([r['label'] for r in rows])
    games = np.array([r['g'] for r in rows])
    for subset in variants():
        val = score(rows, subset)
        keep = mutual(rows, val) & (val >= CUTOFF)
        stats = {}
        for g in GAMES:
            stats[g] = dict(
                yes=int(np.sum(keep & (games == g) & (tags == 'yes'))),
                no=int(np.sum(keep & (games == g) & (tags == 'no'))),
            )
        out['+'.join(subset)] = dict(
            stats=stats, keys=[rows[i]['key'] for i in np.flatnonzero(keep & np.isin(tags, ['anchor', 'free']))]
        )
    # Choose the variant for each game using only previously assigned controls in the other games.
    selected = {}
    chosen = []
    for g in GAMES:

        def objective(name):
            samples = [s for k, s in out[name]['stats'].items() if k != g]
            good = sum(s['yes'] for s in samples)
            bad = sum(s['no'] for s in samples)
            return good - 12 * bad, -bad, -len(name.split('+'))

        best = max(out, key=objective)
        selected[g] = best
        chosen.extend(k for k in out[best]['keys'] if k.startswith(g + '-'))
    out['LOMO'] = dict(selected=selected, stats={g: out[name]['stats'][g] for g, name in selected.items()}, keys=chosen)
    return out


def main(folder, partial=False):
    rows = [r for g in GAMES for r in combine(folder, g, partial)]
    out = evaluate(rows)
    keys = {k for batch in out.values() for k in batch['keys']}
    print(
        'variants',
        len(out) - 1,
        'all',
        len(rows),
        'max PTS delta',
        max(r['pts_delta'] for r in rows),
        'controls',
        sum(r['label'] in ('yes', 'no') for r in rows),
        'to review',
        len(keys),
        'chosen',
        out['LOMO']['selected'],
    )
    for g in GAMES:
        print(
            g,
            [
                (tag, sum(r['g'] == g and r['label'] == tag and r['key'] in keys for r in rows))
                for tag in ('anchor', 'free')
            ],
        )
    dst = folder / ('partial.json' if partial else 'result.json')
    dst.write_text(json.dumps(dict(rows=rows, variants=out)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    main(args.folder, args.partial)
