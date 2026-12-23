"""Predefined policies and nested leave-one-match-out selection."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from bench import (
    as_slots,
    data,
    fit_models,
    g,
    games,
    grp,
    ids,
    labels,
    n,
    names,
    natives,
    preds,
    prevslot,
    results,
    val,
)

d = val
assert len(d['n']) == 625
margins = json.load(open('margins.json'))
assert [(a['n'], a['j']) for a in margins] == [(a['n'], a['j']) for a in data]
gap = {k: np.array([a.get(k + '_gap', 0.0) for a in margins]) for k in natives}


def learned(exclude):
    # Scores for test on all four development matches, and out-of-fold on each
    # development match using only the other three. Whole-match split throughout.
    out = {}
    for group in games:
        for name, prob in fit_models(set([exclude, group])).items():
            mask = grp == group
            out.setdefault(name, np.zeros(len(data)))[mask] = prob[mask]
    for block in ('all', 'small', 'nomask', 'geometry'):
        out['avg_' + block] = np.mean([p for k, p in out.items() if k.endswith('_' + block)], axis=0)
    out['forest'] = np.mean([p for k, p in out.items() if k.startswith(('extra', 'rf')) and 'nomask' not in k], axis=0)
    out['stack'] = np.mean([out['avg_all'], out['avg_geometry'], out['avg_small'], out['forest']], axis=0)
    return out


def trials(exclude):
    modes = []
    P = []

    def add(family, name, p, merge=False):
        P.append(p)
        modes.append((family, name))
        if merge:
            P.append(np.where(prevslot, prevslot, p))
            modes.append(('plus', name + '+v17'))

    add('previous', 'v17', prevslot)
    for key in natives:
        fam = key.split('_')[0] if key.startswith(('kit_', 'raw_')) else 'vision'
        gate = gap[key] > 0
        for quality, delta in product([0.2, 0.4, 0.6, 0.75, 0.9], [0, 0.05, 0.15]):
            vote = (d[key] >= quality) & gate & (gap[key] >= delta)
            p = as_slots(vote)
            add(fam, f'{key}/{quality}/{delta}', p)
            if delta == 0.05:
                add('veto', f'{key}/{quality}/conflict', as_slots(vote & (d['conflicts'] >= 2) & (d['past'] >= 0.5)))
    groups = [
        'vote_kit',
        'vote_raw',
        'vote_deep',
        'jersey',
        'osnet',
        'dinov2',
        'siglip',
        'path',
        'path_sam',
        'multi_joint',
        'flow',
        'velocity',
    ]
    agree = np.stack([(gap[k] > 0.01) for k in groups])
    native = np.mean(agree[:3], 0)
    visual = np.mean(agree[3:7], 0)
    globalvote = np.mean(agree[7:], 0)
    for coeffs in product([0, 1, 2], repeat=4):
        if not any(coeffs):
            continue
        score = np.average([native, visual, globalvote, d['sam']], 0, weights=coeffs)
        for t in [0.35, 0.5, 0.65, 0.8]:
            for req in [0, 2]:
                add('votes', f'votes/{coeffs}/{t}/{req}', preds(score * (d['conflicts'] >= req), t, 0.08))
    for alt in ['neither', 'rev', 'partial', 'cycle', 'deep', 'look', 'any', 'paired', 'motion']:
        support = {
            'neither': np.ones_like(n, dtype=bool),
            'rev': d['rev'] >= 0.55,
            'partial': d['rev'] > 0,
            'cycle': d['cycle'] > 0,
            'deep': native >= 0.33,
            'look': visual >= 0.25,
            'any': (d['rev'] >= 0.55) | (visual >= 0.5) | (native >= 0.67),
            'paired': (d['rev'] > 0) | (d['conflicts'] >= 4),
            'motion': (d['rev'] >= 0.55) | (globalvote >= 0.4),
        }[alt]
        for strength, margin, evidence, history in product(
            [0.55, 0.65, 0.75, 0.85, 0.92],
            [0.06, 0.18, 0.35, 0.55],
            ['off', 'conflict1', 'conflict2', 'conflict3', 'both', 'decay', 'fragment', 'partial', 'split'],
            [0.25, 0.5],
        ):
            gate = (
                (d['leader'] == 1)
                & (d['matches'] >= 3)
                & (d['sam'] >= strength)
                & (d['sam_gap'] >= margin)
                & (d['past'] >= history)
                & support
            )
            criterion = {
                'off': True,
                'conflict1': d['conflicts'] >= 1,
                'conflict2': d['conflicts'] >= 2,
                'conflict3': d['conflicts'] >= 3,
                'both': d['both'] >= 3,
                'decay': (d['conflicts'] >= 2) | (d['old_after'] >= 5),
                'fragment': (d['conflicts'] >= 2) | ((d['first'] >= 0.15) & (d['empty'] >= 3)),
                'partial': (d['conflicts'] >= 2) | ((d['first'] >= 0.2) & (d['pre_alt'] == 0)),
                'split': d['separate'] >= 2,
            }[evidence]
            add('rules', f'sam/{alt}/{strength}/{margin}/{evidence}/{history}', as_slots(gate & criterion), True)
    learned_models = learned(exclude)
    families = {
        'sam': d['sam'],
        'agreement': (native + visual + globalvote) / 3,
        'both': 0.5 * d['sam'] + 0.5 * d['sam_back'],
        'appearance': visual,
    }
    for name, sc in learned_models.items():
        for kind, weight in [('none', 0)] + [(s, w) for s in families for w in [0.2, 0.4]]:
            mix = (1 - weight) * sc + weight * families.get(kind, 0.0)
            for gate in ['free', 'conflict', 'mask', 'safe']:
                valid = {
                    'free': True,
                    'conflict': d['conflicts'] >= 1,
                    'mask': (d['leader'] > 0) & (d['matches'] >= 3) & (d['past'] >= 0.5),
                    'safe': (d['leader'] > 0) & (d['matches'] >= 3) & (d['past'] >= 0.5) & (d['conflicts'] >= 1),
                }[gate]
                for threshold in [0.18, 0.27, 0.36, 0.45, 0.54, 0.63, 0.72, 0.81]:
                    p = preds(mix * valid, threshold, 0.05)
                    add('ml' if not weight else 'blend', f'{name}/{kind}/{weight}/{gate}/{threshold}', p, True)
    return modes, np.asarray(P, np.int16)


def metric_counts(classes, mask):
    return np.stack([np.sum(classes[:, mask] == i, axis=1) for i in range(1, 6)], axis=1)


def utility(M):
    return M @ np.array([1, -4, -2, -2, -7])


def pick(M, chosen):
    ranks = utility(M)
    order = np.lexsort((np.arange(len(M)), -M[:, 0], M[:, 1] + M[:, 4], -ranks))
    return next(i for i in order if chosen[i])


if __name__ == '__main__':
    import time

    start = time.time()
    folds = []
    best = {}
    filled = None
    for h in games:
        modes, p = trials(h)
        if filled is None:
            filled = np.zeros_like(p)
            tags = np.array([k for k, name in modes])
            methods = sorted(set(tags))
            Path('policies.json').write_text(json.dumps(modes))
        cls = labels[ids - 1, p]
        train = g != h
        M = metric_counts(cls, train)
        filled[:, ~train] = p[:, ~train]
        for tag in [*methods, 'select', 'retain']:
            mask = (
                (tags == tag)
                if tag in methods
                else (np.ones(len(p), bool) if tag == 'select' else np.isin(tags, ['previous', 'plus']))
            )
            ix = pick(M, mask)
            best.setdefault(tag, np.zeros(151, dtype=int))[~train] = p[ix, ~train]
            folds.append(
                dict(
                    fold=h,
                    family=tag,
                    index=int(ix),
                    policy=modes[ix][1],
                    training=M[ix].tolist(),
                    test=metric_counts(cls[ix : ix + 1], ~train)[0].tolist(),
                )
            )
        print(h, len(p), round(time.time() - start, 1), folds[-1], flush=True)
    Path('folds.json').write_text(json.dumps(folds, indent=2))
    np.savez_compressed('outer.npz', p=filled)
    np.savez('selectors.npz', **best)
    with open('grid.csv', 'w') as f:
        w = csv.writer(f)
        w.writerow(['family', 'name'] + names)
        w.writerows(
            [
                [*m, *scores]
                for m, scores in zip(modes, metric_counts(labels[ids - 1, filled], np.ones(151, bool)), strict=True)
            ]
        )
    for tag, p0 in best.items():
        results(tag, p0)
