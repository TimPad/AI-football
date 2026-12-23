"""Build a read-only, file-based set of short track gaps from an organizer snapshot and V23 caches."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from aifootball.analytics.appearance_chains import fuse, pool_embeddings, raw_id


def v23(root, g, tracks, video_hash):
    model = root / 'hybrid-v13'
    with (
        np.load(model / 'banks' / f'{g}-idx.npz') as d,
        np.load(model / 'built' / f'{g}.npz') as f,
        np.load(root / ('hybrid-v11' if g == 's' else 'identity-lab-v10') / 'features' / f'{g}.npz') as raw,
        np.load(root / 'v23-appearance' / f'{g}-looks.npz') as looks,
    ):
        if str(f['source']) != video_hash:
            raise ValueError('Different source')

        def key(t):
            row = [t['track_id'], t.get('split_from'), t['role'], t['team'], t['intervals']]
            return hashlib.sha256(json.dumps(row, separators=(',', ':')).encode()).hexdigest()

        keys = f['keys']
        good = [j for j, i in enumerate(d['tid']) if i in tracks and keys[j] == key(tracks[i])]
        ids = d['tid'][good].tolist()
        idx = {i: n for n, i in enumerate(ids)}
        cur = {i: n for n, i in enumerate(looks['ids'])}
        order = [cur[i] for i in ids]
        sims = []
        for name in ('siglip', 'dino', 'osnet', 'hsv'):
            emb = pool_embeddings(raw[name][d['kept']], d['sample'], d['quality'], d['side'])[good]
            sims.append(emb @ emb.T)
        matrix = fuse(
            f['scores'][np.ix_(good, good)],
            0.33 * sims[0] + 0.37 * sims[1] + 0.3 * sims[2],
            sims[3],
            looks['kits'][order],
            looks['boots'][order],
            [tracks[i]['team'] for i in ids],
        )
        return idx, matrix


def geometry(path, tracks):
    data = pl.read_parquet(path, columns=['ts', 'track_id', 'x1', 'y1', 'x2', 'y2']).sort('ts')
    raw = {
        k[0]: r.select('ts', 'x1', 'y1', 'x2', 'y2').to_numpy()
        for k, r in data.partition_by('track_id', as_dict=True).items()
    }
    result = {}
    for i, t in tracks.items():
        if raw_id(t) not in raw:
            continue
        ar = raw[raw_id(t)]
        rows = np.vstack([ar[(ar[:, 0] >= l) & (ar[:, 0] < h)] for l, h in t['intervals']])
        if len(rows):
            result[i] = rows
    return result


def prepare(root, folder, g, attachments):
    with gzip.open(folder / 'backup' / f'{g}.json.gz') as f:
        x = json.load(f)
    run = x['run']
    tr = run['tracks']
    t = {r['track_id']: r for r in tr['tracks']}
    owners = {int(i): a['player_id'] for i, a in x['ass'].items()}
    lock = set(x['protected']) | {i for i, p in owners.items() if not p}
    vid = run['manifest']['source_video']['sha256']
    idx, mat = v23(root, g, t, vid)
    boxes = geometry(attachments / run['storage_key'] / 'tracks.parquet', t)
    groups = {i: gr['track_ids'] for gr in tr['groups'] for i in gr['track_ids']}

    def bounds(i):
        return t[i]['intervals'][0][0], t[i]['intervals'][-1][-1]

    groups = {i: sorted(groups.get(i, [i]), key=bounds) for i in t}
    valid = {
        i
        for i in idx
        if t[i]['role'] in ('player', 'goalkeeper')
        and t[i]['team'] in ('A', 'B')
        and i in boxes
        and len(boxes[i]) >= 5
        and not lock.intersection(groups[i])
    }
    starts = sorted((boxes[i][0, 0], i) for i in valid if groups[i][0] == i)
    ts = np.array([v[0] for v in starts])
    rows = []
    for i in sorted(valid):
        if groups[i][-1] != i:
            continue
        a = boxes[i]
        end = a[-1, 0]
        for start, j in starts[np.searchsorted(ts, end + 0.005) : np.searchsorted(ts, end + 1.601)]:
            if t[i]['team'] != t[j]['team'] or t[i]['role'] != t[j]['role'] or raw_id(t[i]) == raw_id(t[j]):
                continue
            if max(bounds(k)[1] for k in groups[i]) > min(bounds(k)[0] for k in groups[j]) + 1e-5:
                continue
            if {raw_id(t[k]) for k in groups[i]}.intersection(raw_id(t[k]) for k in groups[j]):
                continue
            b = boxes[j]
            delta = start - end
            left = a[a[:, 0] >= end - 0.65]
            right = b[b[:, 0] <= start + 0.65]
            if min(len(left), len(right)) < 4:
                continue
            h1 = np.median(left[:, 4] - left[:, 2])
            h2 = np.median(right[:, 4] - right[:, 2])
            h = (h1 + h2) / 2
            if h < 35 or min(h1, h2) < 0.52 * max(h1, h2):
                continue
            pixel = np.linalg.norm(((a[-1, 1:3] + a[-1, 3:]) - (b[0, 1:3] + b[0, 3:])) / 2) / h
            if pixel > 0.82 + 4.8 * delta:
                continue
            rows.append(
                dict(
                    key=f'{g}-{i}-{j}',
                    g=g,
                    team=t[i]['team'],
                    a=i,
                    b=j,
                    sim=float(mat[idx[i], idx[j]]),
                    gap=float(delta),
                    dist=float(pixel),
                    left=left.tolist(),
                    right=right.tolist(),
                )
            )
    (folder / f'{g}-pairs.json').write_text(json.dumps(rows))
    print(
        g,
        len(valid),
        len(rows),
        Counter((r['team'], int(r['a'] in owners) + int(r['b'] in owners)) for r in rows),
        flush=True,
    )
    for s in 'AB':
        sub = [r for r in rows if r['team'] == s]
        print(
            s,
            'sim',
            np.round(np.quantile([r['sim'] for r in sub], [0, 0.25, 0.5, 0.75, 1]), 2) if sub else '',
            'known same',
            sum(owners.get(r['a']) and owners.get(r['a']) == owners.get(r['b']) or 0 for r in sub),
            flush=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--games', default='sjmrh')
    parser.add_argument('--attachments', type=Path, default=Path('data/service/attachments/track-review'))
    opts = parser.parse_args()
    for game in opts.games:
        prepare(opts.folder.parent, opts.folder, game, opts.attachments)
