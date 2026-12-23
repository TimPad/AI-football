"""Read-only V27 retrieval from a private organizer export. Nothing here writes to the service."""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scripts.prepare_chain_video import binding
from scripts.prepare_motion_links import geometry, v23

from aifootball.analytics.appearance_chains import overlaps, unit
from aifootball.analytics.chain_identity import (
    Evidence,
    Similarity,
    block_reason,
    candidates,
    chain_number,
    cluster,
    describe,
    identify,
    jersey,
    visible_lineup,
)


def evaluate(snapshot, groups, boxes, metric):
    run = snapshot['run']
    doc = run['tracks']
    tracks = {v['track_id']: v for v in doc['tracks']}
    owners = {int(i): item['player_id'] for i, item in snapshot['ass'].items()}
    review = set(snapshot['protected'])
    automatic = set()
    for entry in doc.get('manual_hybrid', {}).values():
        review.update(entry['review'])
        automatic.update(map(int, entry['auto']))
    gallery = set(owners) - automatic - review
    roster = snapshot['context']['rosters'] + doc.get('manual_roster', [])
    joined = {tuple(item['track_ids']) for item in doc['groups']}
    members = [i for ids in groups for i in ids]
    if len(set(members)) != len(members) or any(len(ids) < 2 or tuple(ids) not in joined for ids in groups):
        raise ValueError('Not a disjoint selection of current chains')
    if not run['side_map_verified']:
        raise ValueError('Unverified teams')
    results = {}
    pool = {}
    for ids in groups:
        head = ids[0]
        side = tracks[head]['team']
        row = dict(ids=ids, team=side, proposal=None)
        results[head] = row
        stop = block_reason(ids, tracks, owners, review | automatic, metric.features, boxes)
        if stop:
            row.update(reason=stop)
            continue
        profiles = {
            p['player_id']: p
            for p in roster
            if p['side'] == run['side_map'][side] and p['player_id'] not in run['absent_players']
        }
        ranked = candidates(ids, tracks, owners, profiles, gallery, metric)
        pick, reason = identify(ranked)
        visible, full = visible_lineup(ids, tracks, owners, boxes)
        number, _ = chain_number(ids, metric.features)
        weakest = min(metric.pair(i, j) for i, j in combinations(ids, 2))
        if weakest < 0.20 or (
            weakest < 0.33
            and not pick
            and len(ids) > 2
            and max(metric.pair(i, j) for i, j in combinations(ids, 2)) > 0.69
        ):
            reason = 'check_fragments'
            pick = None
        if pick and full:
            reason = 'review_lineup'
        if not pick and (
            reason in ('weak', 'no_reference', 'tie') or (reason == 'simultaneous' and ranked[0]['score'] < 0.45)
        ):
            pool[head] = ids
        row.update(
            reason=reason,
            proposal=pick,
            number=number,
            weakest=weakest,
            ranking=ranked[:2],
            visible=visible,
            full_frames=full,
        )
    for a, b in combinations(results.values(), 2):
        if (
            a['proposal']
            and a['proposal'] == b['proposal']
            and any(overlaps(tracks[i], tracks[j]) for i in a['ids'] for j in b['ids'])
        ):
            a['reason'] = b['reason'] = 'duplicate_candidate'
    for row in results.values():
        if row['reason'] == 'duplicate_candidate':
            row['proposal'] = None
    return dict(source=run['id'], rows=results, groups=cluster(pool, tracks, metric))


def make_metric(game, root, folder, lookup, matrix):
    reads = json.loads((folder / f'{game}-reads.json').read_text())
    features = {}
    with np.load(root / 'v23-appearance' / f'{game}-looks.npz') as data:
        for i, k, b in zip(data['ids'], data['kits'], data['boots'], strict=True):
            if i in lookup:
                features[int(i)] = Evidence(
                    unit(np.vstack([*np.split(k, 3), b])),
                    *jersey(reads.get(str(i), [])),
                    reads=tuple(reads.get(str(i), [])),
                )
    for key, meta in json.loads((folder / f'{game}-frames.json').read_text()).items():
        image = cv2.imread(str(folder / 'crops' / f'{game}{key}.jpg'))
        if image is None or image.shape != (184, 96 * len(meta['ts']), 3):
            raise ValueError(f'Bad strip {key}')
        parts = np.array([cv2.resize(tile, (64, 128)) for tile in np.hsplit(image, len(meta['ts']))])
        features[int(key)] = describe(parts, meta['q'], reads.get(key, []))
    return Similarity(features, lookup, matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['snapshot', 'parquet', 'chains', 'root', 'folder', 'output']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--game', required=True, choices=list('sjmrh'))
    args = parser.parse_args()
    with gzip.open(args.snapshot, 'rt') as f:
        snapshot = json.load(f)
    run = snapshot['run']
    tracks = {v['track_id']: v for v in run['tracks']['tracks']}
    groups = json.loads(args.chains.read_text())
    source = run['manifest']['source_video']['sha256']
    if json.loads((args.folder / f'{args.game}-binding.json').read_text()) != binding(run, groups, args.parquet):
        raise ValueError('Different source or chain selection')
    manifest = json.loads((args.folder / f'{args.game}-frames.json').read_text())
    if {int(k): m['chain'] for k, m in manifest.items()} != {i: ids[0] for ids in groups for i in ids}:
        raise ValueError('Incomplete video evidence')
    lookup, matrix = v23(args.root, args.game, tracks, source)
    metric = make_metric(args.game, args.root, args.folder, lookup, matrix)
    result = evaluate(snapshot, groups, geometry(args.parquet, tracks), metric)
    with args.output.open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
