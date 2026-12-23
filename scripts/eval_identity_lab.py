"""Broad offline identity sweep with nested leave-match-out predictions. No database or publication step."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scripts.identity_features import pool_frames
from scripts.identity_search import Side, features, grouping_options, stitch_options, views
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(root, key):
    with np.load(root / (key + '.npz')) as file:
        return dict(file)


def prepare(root, game, seg):
    data = load(root, f'{game}-{seg}')
    bank = load(root, game)
    vectors = pool_frames(data, bank)
    np.savez(root / f'{game}-{seg}-pooled.npz', **vectors)


def teams(root, game, seg):
    data = load(root, f'{game}-{seg}')
    vectors = load(root, f'{game}-{seg}-pooled')
    for s in (0, 1):
        side = Side.from_match(data, vectors, s)
        yield 'AB'[s], side, data['counts'][side.ids]


def reliable(counts):
    total = counts.sum(1)
    return np.where((total > 0) & (counts.max(1) == total), counts.argmax(1), -1)


def samples(root, game, seg):
    rng = np.random.default_rng(433)
    xs, ys = [], []
    for _, side, counts in teams(root, game, seg):
        label = reliable(counts)
        valid = (label >= 0) & (counts.sum(1) >= 0.8 * side.length)
        if len(np.unique(label[valid])) < 3 or counts.sum() < 0.25 * side.length.sum():
            continue
        sim = views(side)
        i, j = np.where(np.triu(valid[:, None] & valid[None, :] & ~side.blocked, 1))
        gap = np.maximum(side.t0[i] - side.t1[j], side.t0[j] - side.t1[i])
        near = np.flatnonzero(gap <= 20)
        ix = np.unique(np.r_[near, rng.choice(len(i), min(len(i), 20000), replace=False)])
        xs.append(features(side, sim, i[ix], j[ix]))
        ys.append(label[i[ix]] == label[j[ix]])
    return np.concatenate(xs), np.concatenate(ys)


def subsets(games):
    for k in (len(games) - 2, len(games) - 1):
        yield from combinations(games, k)


def fit(train, examples):
    x, y = [np.concatenate(items) for items in zip(*(examples[g] for g in train), strict=True)]
    return dict(
        linear=make_pipeline(StandardScaler(), LogisticRegression(max_iter=250)).fit(x, y),
        boost=HistGradientBoostingClassifier(
            max_iter=58, max_leaf_nodes=15, min_samples_leaf=55, early_stopping=False, random_state=28
        ).fit(x, y),
    )


def predict(models, side, sim):
    i, j = np.where(np.triu(~side.blocked, 1))
    out = {k: np.zeros_like(sim['siglip']) for k in models}
    for start in range(0, len(i), 65536):
        a, b = i[start : start + 65536], j[start : start + 65536]
        x = features(side, sim, a, b)
        for k, m in models.items():
            out[k][a, b] = out[k][b, a] = m.predict_proba(x)[:, 1]
    return out


class Evaluation:
    def __init__(self, counts):
        self.counts = counts
        self.label = reliable(counts)
        self.total = counts.sum()
        self.by_id = counts.sum(0).clip(1)
        self.ids, self.pid = np.nonzero(counts)
        self.mass = counts[self.ids, self.pid].astype(float)

    def edges(self, pairs):
        a, b = self.label[pairs.T]
        known = (a >= 0) & (b >= 0)
        return len(a), int(np.sum(known & (a == b))), int(np.sum(known & (a != b))), int(np.sum(~known))

    def groups(self, groups):
        n, k = self.counts.shape
        ids = groups[self.ids]
        table = np.bincount(ids * k + self.pid, weights=self.mass, minlength=n * k).reshape(n, k)
        table = table[table.any(axis=1)]
        total = max(self.total, 1)
        dominant = table.max(axis=1)
        squares = table**2
        precision = (squares.sum(1) / table.sum(1)).sum() / total
        recall = (squares.sum(0) / self.by_id).sum() / total
        purity = dominant.sum() / total
        cover = np.sort(dominant)[::-1].cumsum()
        to90 = int(cover.searchsorted(0.9 * total)) + 1 if purity >= 0.9 else -1
        return (
            np.count_nonzero(np.bincount(groups)),
            len(table),
            int(((table > 0).sum(1) > 1).sum()),
            int(self.total - dominant.sum()),
            purity,
            precision,
            recall,
            2 * precision * recall / max(precision + recall, 1e-10),
            to90,
        )


def key(values):
    return '/'.join(map(str, values))


def sweep(dest, side, counts, sim, learned):
    ev = Evaluation(counts)
    with dest.with_suffix('.edges.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['config', 'pairs', 'tp', 'fp', 'unverified'])
        if not learned:
            writer.writerow(['current', *ev.edges(side.links_baseline())])
        for settings, pairs in stitch_options(side, sim, learned):
            writer.writerow([key(settings), *ev.edges(pairs)])
    with dest.with_suffix('.groups.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['config', 'groups', 'marked', 'mixed', 'wrong', 'purity', 'precision', 'recall', 'f1', 'to90'])
        if not learned:
            writer.writerow(['separate', *ev.groups(np.arange(len(counts)))])
        for settings, labels in grouping_options(side, sim, learned):
            writer.writerow([key(settings), *ev.groups(labels)])
    dest.with_suffix('.done').touch()


def run(root, games, seg, target, mode):
    dest = root.parent / 'sweep'
    dest.mkdir(exist_ok=True)
    if mode == 'prepare':
        prepare(root, target, seg)
        return
    if mode == 'learn':
        examples = {game: samples(root, game, seg) for game in games if game != target}
        models = {''.join(combo): fit(combo, examples) for combo in subsets(games) if target not in combo}
    else:
        models = {'fixed': {}}
    for letter, side, counts in teams(root, target, seg):
        sim = views(side)
        info = dict(
            fragments=len(side.ids),
            rows=int(side.length.sum()),
            known=int(counts.sum()),
            pure=int((reliable(counts) >= 0).sum()),
            mixed=int(((counts > 0).sum(1) > 1).sum()),
        )
        if mode == 'fixed':
            (dest / f'{seg}-{target}{letter}.json').write_text(json.dumps(info))
        for train, model in models.items():
            out = dest / f'{seg}-{target}{letter}-{train}'
            if out.with_suffix('.done').exists():
                continue
            learned = predict(model, side, sim) if model else {}
            sweep(out, side, counts, sim, learned)
            print(out, info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('games', help='Unique single-letter aliases in a fixed order')
    parser.add_argument('seg', choices=['raw', 'gap'])
    parser.add_argument('target')
    parser.add_argument('mode', choices=['prepare', 'fixed', 'learn'])
    args = parser.parse_args()
    if args.target not in list(args.games) or len(set(args.games)) != len(args.games) or len(args.games) < 4:
        parser.error('Invalid match aliases')
    run(args.features, args.games, args.seg, args.target, args.mode)


if __name__ == '__main__':
    main()
