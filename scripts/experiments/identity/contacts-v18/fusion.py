"""Directional hand-offs. No game-specific conditions. Candidate mixing and stability tests."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from bench import (
    as_slots,
    data,
    fit_models,
    games,
    grp,
    ids,
    n,
    prevslot,
    results,
    slot,
    to_ids,
)
from second import d, leader, q
from sweep import gap

context = json.loads(Path('context.json').read_text())
assert all(a['n'] == b['n'] and a['j'] == b['j'] for a, b in zip(context, data, strict=True))
onfield = np.array([a['srole'] != 'referee' and a['drole'] != 'referee' for a in context])
samerole = np.array([a['srole'] == a['drole'] for a in context])
sameteam = np.array([a['steam'] is not None and a['steam'] == a['dteam'] for a in context])
old = prevslot[n - 1] == slot
options = [
    [0.60, 0.65, 0.70, 0.75],
    [0.08, 0.10, 0.15, 0.18],
    [0.65, 0.7, 0.75, 0.80],
    [0.5, 0.55, 0.6],
    [0.85, 0.9, 0.95],
    [0.10, 0.18, 0.25],
    [0.35, 0.4, 0.45, 0.5, 0.55],
    [0.45, 0.5, 0.55],
]
default = [0.65, 0.10, 0.70, 0.55, 0.90, 0.18, 0.45, 0.50]
names = ['previous', 'joint', 'fragment', 'strong', 'early', 'alternative']


def probabilities(hold=None):
    out = np.zeros(len(data))
    for h in games:
        omit = {h} if hold is None else {h, hold}
        mask = grp == h
        out[mask] = fit_models(omit)['extra_nomask'][mask]
    return out


def rules(sc, params=default):
    p, ply, m, r, strong, margin, confidence, secondary = params
    stable = leader & (d['matches'] >= 3)
    pre = (d['past'] >= 0.5) & (d['seed'] >= 0.5)
    duo = stable & (q['duo'] >= 0.75) & (d['sam'] >= p) & (d['sam_gap'] >= ply) & (q['lost40'] >= 1)
    partial = (
        stable
        & pre
        & (d['ret'] >= 0.5)
        & (d['rev'] >= r)
        & (d['sam_gap'] >= margin)
        & (d['sam'] >= m)
        & (q['lost40'] >= 2)
        & (sameteam | (d['pre_alt'] == 0))
    )
    independent = (
        ((d['flow'] >= 0.5) & (gap['flow'] > 0.1))
        | ((d['raw_old_duration'] <= 0.6) & (d['after'] >= 6))
        | ((d['rev'] > 0) & (d['pre_alt'] <= 1))
    )
    high = stable & pre & (d['sam'] >= strong) & (d['sam_gap'] >= 0.5) & (q['lost40'] >= 2) & independent
    long = (
        stable
        & (d['seed'] >= 1.0)
        & (q['preoverlap'] <= 0.25)
        & (q['lost40'] >= 3)
        & (d['sam'] >= p - 0.05)
        & (d['sam_gap'] >= 0.35)
    )
    alt = (
        (~leader)
        & pre
        & (q['lost40'] >= 2)
        & (d['matches'] >= 3)
        & (d['sam'] >= secondary)
        & (d['sam_gap'] >= -0.18)
        & (d['conflicts'] > 0)
        & (sc >= confidence)
    )
    return [old & onfield, *[a & samerole & onfield for a in [duo, partial, high, long, alt]]]


def compose(r, include=None):
    out = np.zeros(151, dtype=np.int16)
    rule = np.full(151, '', dtype='<U20')
    for title, row in zip(names, r, strict=True):
        if include is not None and title not in include:
            continue
        p = as_slots(row)
        rule[(out == 0) & (p != 0)] = title
        out = np.where(out, out, p)
    return out, rule


def matrix(sc):
    # Cache identical masks per branch instead of materialising the full Cartesian product per candidate.
    branches = [{} for _ in names]
    deps = [[], [0, 1], [2, 3, 5], [4], [0], [6, 7]]
    for b, keys in enumerate(deps):
        for vals in product(*(options[k] for k in keys)):
            vec = default.copy()
            for k, v in zip(keys, vals, strict=True):
                vec[k] = v
            branches[b][vals] = as_slots(rules(sc, vec)[b])
    params = np.array(list(product(*options)))
    pred = np.zeros((len(params), 151), dtype=np.int16)
    for b, keys in enumerate(deps):
        for values, p in branches[b].items():
            mask = np.all(params[:, keys] == np.array(values), axis=1)
            pred[mask] = np.where(pred[mask], pred[mask], p)
    return params, pred


if __name__ == '__main__':
    from bench import labels
    from sweep import metric_counts

    probs = probabilities()
    np.save('probs.npy', probs)
    r = rules(probs)
    full, chosen = compose(r)
    results('fused', full)
    print(
        'details',
        [
            (int(i), str(label), int(jj))
            for i, label, jj in zip(ids, chosen, to_ids(full), strict=True)
            if label and label != 'previous'
        ],
    )
    for k in names[1:]:
        results('minus ' + k, compose(r, set(names) - {k})[0])
    params, pred = matrix(probs)
    print(len(params), len(np.unique(pred, axis=0)))
    stats = metric_counts(labels[ids - 1, pred], np.ones(151, bool))
    print('span', stats.min(0), stats.max(0))
    print('quantiles', np.quantile(stats[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9]))
    print('stability', [(int(i), round((pred[:, i - 1] == full[i - 1]).mean(), 2)) for i in ids[full != prevslot]])
    np.savez_compressed('stability.npz', p=pred, params=params, stats=stats, selected=full, branches=chosen)
