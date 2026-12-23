"""Iterate on episode-level joint and incomplete hand-off evidence."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from bench import as_slots, g, games, ids, labels, n, prevslot, results
from sweep import d, gap, learned

metadata = json.load(open('signals.json'))
q = {k: np.array([a[k] for a in metadata])[n - 1] for k in metadata[0] if k != 'partners'}
leader = d['leader'].astype(bool)
base = leader & (d['matches'] >= 3) & (d['past'] >= 0.5)
# Independent physical tests. Built after inspecting the previous iteration.
pair = (
    leader & (q['duo'] >= 0.75) & (d['sam'] >= 0.75) & (d['sam_gap'] >= 0.18) & (d['matches'] >= 3) & (q['lost40'] >= 1)
)
loss = base & (d['ret'] >= 0.5) & (d['rev'] >= 0.58) & (d['sam_gap'] >= 0.18) & (d['sam'] >= 0.65) & (q['lost40'] >= 2)
gap_recovery = loss & ((d['pre_alt'] == 0) | (d['conflicts'] >= 2))
anchor = base & (d['sam'] >= 0.9) & (d['sam_gap'] >= 0.5) & (q['lost40'] >= 2)
# Require agreement on destination rather than just a transition.
second = anchor & (
    (d['rev'] > 0) | ((d['flow'] >= 0.5) & (gap['flow'] > 0.1)) | ((d['raw_old_duration'] < 0.6) & (d['after'] >= 6))
)
fixed = {'pair': pair, 'gap': gap_recovery, 'strong': second}


def fill(p, default=prevslot):
    return np.where(default, default, p)


def mixed(groups):
    good = np.logical_or.reduce(groups)
    return fill(as_slots(good))


def extensions():
    methods = []
    arrays = []

    def take(title, x):
        methods.append(title)
        arrays.append(as_slots(x))

    for anchor0, confidence, lead, alt, source in product(
        [0.25, 0.5],
        [0.55, 0.65, 0.75, 0.85, 0.9],
        [0.05, 0.18, 0.35, 0.55],
        [
            'reverse',
            'cycle',
            'partial',
            'new',
            'optical',
            'short',
            'unpaired',
            'double',
            'duo',
            'history',
            'partial_new',
            'colour',
        ],
        ['none', 'loss', 'diff', 'long', 'weak', 'break', 'early', 'last'],
    ):
        test = leader & (d['matches'] >= 3) & (d['past'] >= anchor0) & (d['sam'] >= confidence) & (d['sam_gap'] >= lead)
        support = {
            'reverse': (d['ret'] >= 0.5) & (d['rev'] >= 0.58),
            'cycle': d['cycle'] > 0,
            'partial': d['rev'] > 0,
            'new': d['pre_alt'] == 0,
            'optical': (d['flow'] >= 0.5) & (gap['flow'] > 0.1),
            'short': (d['raw_old_duration'] <= 0.6) & (d['after'] >= 6),
            'unpaired': (d['rev'] > 0) | (d['flow'] >= 0.5),
            'double': q['duo'] >= 0.65,
            'duo': q['duo'] >= 0.75,
            'history': q['prepure'] >= 3,
            'partial_new': (d['rev'] > 0) & (d['pre_alt'] <= 1),
            'colour': (gap['jersey'] > 0) & (gap['siglip'] > 0),
        }[alt]
        check = {
            'none': True,
            'loss': q['lost40'] >= 1,
            'diff': q['lost40'] >= 2,
            'long': q['lost40'] >= 4,
            'weak': q['lost50'] >= 2,
            'break': q['lost25'] >= 2,
            'early': q['old_early'] >= 2,
            'last': q['oldlast'] < 0.35,
        }[source]
        take(f'{anchor0}/{confidence}/{lead}/{alt}/{source}', test & support & check)
    return methods, np.array(arrays, dtype=np.int16)


def stack(h):
    models = learned(h)
    res = []
    methods = []
    # Combine calibrated classifiers without assigning labels to unconfirmed rows at prediction time.
    for k in ['all', 'small', 'nomask', 'geometry', 'forest', 'avg', 'extra', 'svm', 'mlp', 'gb', 'logit', 'rf']:
        mat = np.stack([m for name, m in models.items() if k in name])
        for agg in ['mean', 'lower', 'upper']:
            score = mat.mean(0) if agg == 'mean' else np.quantile(mat, 0.25 if agg == 'lower' else 0.75, axis=0)
            for gate, threshold in product(
                ['SAM', 'mask', 'loss', 'gap', 'free', 'track', 'motion'], [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
            ):
                test = {
                    'SAM': leader & (d['sam'] > 0.55),
                    'mask': d['matches'] >= 2,
                    'loss': (q['lost40'] >= 1) & (d['matches'] >= 2),
                    'gap': (d['rev'] > 0) & (q['lost40'] >= 1),
                    'free': True,
                    'track': d['conflicts'] >= 1,
                    'motion': d['vote_raw'] > 0,
                }[gate]
                from bench import preds

                res.append(preds(score * test, threshold, 0.05))
                methods.append(f'{k}/{agg}/{gate}/{threshold}')
    return methods, np.array(res, dtype=np.int16)


def select(pool, mask, minimum=2, steps=3):
    # Greedy set cover. Reject a branch if it adds a single unconfirmed action on development data.
    out = prevslot.copy()
    seq = []
    for _ in range(steps):
        keep = mask & (out == 0)
        c = labels[ids[keep] - 1, pool[:, keep]]
        ok = ~(c > 1).any(1)
        gains = (c == 1).sum(1) * ok
        if gains.max() < minimum:
            break
        winner = int(gains.argmax())
        seq.append(winner)
        out = fill(pool[winner], out)
    return out, seq


if __name__ == '__main__':
    for key, sel in fixed.items():
        results(key, mixed([sel]))
    core = mixed(list(fixed.values()))
    results('core', core)
    m, gr = extensions()
    decisions = {'core': core}
    detailed = []
    test = np.zeros((len(gr) + 1764, 151), dtype=np.int16)
    for h in games:
        m2, st = stack(h)
        complete = np.vstack([gr, st])
        test[:, g == h] = complete[:, g == h]
        for mind in (1, 2, 3):
            for steps in (1, 2, 3):
                mode = f'cover-{mind}-{steps}'
                out, order = select(complete, g != h, mind, steps)
                decisions.setdefault(mode, np.zeros(151, dtype=int))[g == h] = out[g == h]
                detailed.append([h, mode, [(m + m2)[i] for i in order]])
    for mode in decisions:
        if mode.endswith('-3'):
            results(mode, decisions[mode])
    path = 'second'
    Path(path + '-names.json').write_text(json.dumps(m + m2))
    Path(path + '-folds.json').write_text(json.dumps(detailed))
    np.savez_compressed(path + '.npz', test=test, **decisions)
