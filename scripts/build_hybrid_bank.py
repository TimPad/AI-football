"""Build a label-free organizer sidecar for one video using only other matches to train."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scripts.eval_identity_lab import fit, load, predict, samples
from scripts.identity_features import build_segments, pool_frames
from scripts.identity_search import Side, views
from scripts.identity_seed_quality import screen_examples

from aifootball.service.analysis.hybrid import MODEL, track_key


def prepare_index(rows, tracks, indices, quality):
    """Align the sampled detector frames to the organizer's current, possibly split, intervals."""
    ids = rows['track_id'].to_numpy()
    time = rows['ts'].to_numpy()
    if (np.diff(ids) < 0).any():
        raise ValueError('Detector rows must be sorted by original track')
    owners = np.full(len(rows), -1)
    definitions = []
    has_crop = np.zeros(len(rows), bool)
    has_crop[indices] = True
    for track in sorted(tracks, key=lambda t: t['track_id']):
        if track['role'] not in ('player', 'goalkeeper') or track['team'] not in ('A', 'B'):
            continue
        source = track.get('split_from') or track['track_id']
        ix = np.arange(ids.searchsorted(source), ids.searchsorted(source, side='right'))
        mask = np.zeros(len(ix), bool)
        for a, b in track['intervals']:
            mask |= (time[ix] >= a) & (time[ix] < b)
        use = ix[mask]
        if not has_crop[use].any():
            continue
        if (owners[use] != -1).any():
            raise ValueError('Overlapping source frames')
        owners[use] = len(definitions)
        definitions.append(track)
    take = owners >= 0
    ix = owners[take]
    frame = rows.filter(take).with_columns(
        *[pl.Series(k, [t[k] for t in definitions]).gather(ix) for k in ('track_id', 'team', 'role')]
    )
    kept = take[indices]
    data = build_segments(frame, (take.cumsum() - 1)[indices[kept]], quality[kept], np.full(len(frame), -1), np.inf)
    if not np.array_equal(data['tid'], [t['track_id'] for t in definitions]):
        raise ValueError('Frame alignment failed')
    return definitions, data, kept


def build(root, train, target, rows, tracks, source, dest):
    if target in train:
        raise ValueError('Training and target must be disjoint')
    sample = load(root, target + '-pick')
    defs, data, kept = prepare_index(rows, tracks, sample['indices'], sample['quality'])
    frames = {k: v[kept] for k, v in load(root, target).items()}
    vectors = pool_frames(data, frames)
    model = fit(train, {g: samples(root, g, 'raw') for g in train})['boost']
    scores = np.zeros((len(defs), len(defs)), np.float32)
    for s in (0, 1):
        side = Side.from_match(data, vectors, s)
        if len(side.ids) > 1:
            scores[np.ix_(side.ids, side.ids)] = predict({'boost': model}, side, views(side))['boost']
    if not np.isfinite(scores).all():
        raise ValueError('Invalid score')
    observations = rows[sample['indices'][kept]]
    shape = (
        observations.select((pl.col('y2') - pl.col('y1')) / (pl.col('x2') - pl.col('x1')).clip(lower_bound=1))
        .to_series()
        .to_numpy()
    )
    checks = screen_examples(data, frames, observations['ts'].to_numpy(), shape, scores)
    with dest.open('xb') as f:
        np.savez(f, model=MODEL, source=source, keys=[track_key(t) for t in defs], scores=scores, seed_check=checks)
    print(len(defs), int(kept.sum()), np.bincount(data['side']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('train')
    parser.add_argument('target')
    parser.add_argument('rows', type=Path)
    parser.add_argument('index', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    build(
        args.features,
        args.train,
        args.target,
        pl.read_parquet(args.rows),
        index['tracks'],
        index['source_sha256'],
        args.output,
    )


if __name__ == '__main__':
    main()
