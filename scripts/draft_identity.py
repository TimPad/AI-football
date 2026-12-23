"""Anonymous review candidates for a new match or an outer-fold replay, with no writes to the organizer."""

import argparse
import json
from pathlib import Path

import numpy as np
from scripts.eval_identity_lab import fit, key, load, predict, samples
from scripts.identity_search import Side, grouping_options, stitch_options, views


def consensus(side, labels, sim):
    """Choose one visible representative and compare all fragments against the strongest group members."""
    strength = np.zeros(len(labels))
    anchor = np.zeros(len(labels), int)
    for group in np.unique(labels):
        ids = np.flatnonzero(labels == group)
        block = sim[np.ix_(ids, ids)].copy()
        np.fill_diagonal(block, 1)
        weight = np.sqrt(side.length[ids])
        central = block @ weight / weight.sum()
        order = np.argsort(-(central * np.minimum(weight / 10, 1)), kind='stable')
        head = order[:5]
        anchor[ids] = ids[head[0]]
        strength[ids] = 0.5 * block[:, head[0]] + 0.5 * block[:, head].mean(axis=1)
        strength[ids[head[0]]] = 1
    return anchor, strength


def draft(side, models):
    sims = views(side)
    learned = predict(models, side, sims)
    # These are two separate suggestions. Never concatenate them into an assignment.
    edges = next(v for k, v in stitch_options(side, sims, learned) if key(k) == 'hybrid/20/assignment/0.65/0')
    groups = next(
        v
        for k, v in grouping_options(side, sims, learned, {'vote+motion0.7'})
        if key(k) == 'vote+motion0.7/duration/0.4'
    )
    anchor, strength = consensus(side, groups, 0.6 * learned['boost'] + 0.4 * learned['linear'])
    if np.any(np.triu(side.blocked, 1) & (groups[:, None] == groups[None, :])):
        raise ValueError('Conflicting intervals')
    return edges, groups, anchor, strength


def generate(root, games, target, output):
    if target in games or not target.isalpha() or not games.isalpha():
        raise ValueError('Keep the entire target match out of training')
    models = fit(games, {g: samples(root, g, 'raw') for g in games})
    # Explicit whitelist: targets require no assignments, counts, splits or review hints.
    with np.load(root / f'{target}-raw.npz') as data:
        raw = {k: data[k] for k in ('tid', 'side', 't0', 't1', 'length', 'edge', 'keeper')}
    vectors = load(root, f'{target}-raw-pooled')
    result = {}
    for s, letter in enumerate('AB'):
        side = Side.from_match(raw, vectors, s)
        if not len(side.ids):
            continue
        tracks = raw['tid'][side.ids]
        if len(set(tracks)) != len(tracks):
            raise ValueError('Expected original tracks')
        edges, groups, anchor, support = draft(side, models)
        result[letter] = dict(
            edges=tracks[edges].tolist(),
            fragments=[
                dict(
                    track_id=int(t),
                    start=float(side.t0[i]),
                    end=float(side.t1[i]),
                    group=int(groups[i]),
                    example=int(tracks[anchor[i]]),
                    support=float(support[i]),
                )
                for i, t in enumerate(tracks)
            ],
        )
    with output.open('x') as stream:
        json.dump(result, stream, separators=(',', ':'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('train')
    parser.add_argument('target')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    generate(args.features, args.train, args.target, args.output)


if __name__ == '__main__':
    main()
