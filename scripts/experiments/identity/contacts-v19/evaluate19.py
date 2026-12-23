"""Evaluate the frozen rules, then train a conservative add/veto policy on four games."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from base19 import (
    allowed,
    base,
    dest,
    episodes,
    field,
    g,
    games,
    ids,
    judge,
    labels,
    lost,
    margin,
    matched,
    sam,
    v18,
    v18safe,
)
from scores19 import scores

methods = {'M': 'McByte++', 'S': 'SRITrack', 'A': 'MOTIP2 · адаптация', 'P': 'PI-MOT · адаптация'}


def subsets(pool):
    return [''.join(a) for i in range(1, len(pool) + 1) for a in itertools.combinations(pool, i)]


def votes_for(name, h):
    return np.mean([scores(part, h) for part in name], axis=0)


def top(score):
    order = np.argsort(-score, axis=1, kind='stable')
    k = order[:, 0]
    peak = score[ids, k]
    lead = peak - score[ids, order[:, 1]]
    valid = allowed[ids, k] & field[ids, k]
    return k, peak, lead, valid


def fixed(score, old):
    k, peak, lead, valid = top(score)
    direct = np.where(valid & (peak >= 1 / 3) & (lead >= 0.12), k, 0)
    mask = (sam[ids, k] >= 0.5) & (margin[ids, k] >= 0.05) & (matched[ids, k] >= 3) & (lost[:, 0] >= 1)
    more = np.where(valid & (peak >= 0.25) & (lead >= 0.10) & mask, k, 0)
    return direct, np.where(old, old, more)


def proposals(score, old):
    # All settings were specified before downloading the complete predictions.
    k, peak, lead, valid = top(score)
    templates = {
        'mask': (sam >= 0.50) & (margin >= 0.05) & (matched >= 3),
        'strong': (sam >= 0.60) & (margin >= 0.10) & (matched >= 3),
        'support': (sam >= 0.40) & (margin >= -0.05) & (matched >= 2),
    }
    source = score[:, 0]
    old_score = score[ids, old]
    nop = np.zeros(len(ids), bool)
    vetoes = {
        'keep': nop,
        'review65': (source >= 0.65) & (old_score < 0.15),
        'review50': (source >= 0.5) & (old_score < 0.1),
    }
    variants = []
    params = []
    for veto, flag in vetoes.items():
        prior = np.where(flag, 0, old)
        variants.append(prior)
        params.append((veto, 'off', 0.0, 0.0))
        for mode, threshold, gap in itertools.product(templates, [0.55, 0.40, 0.30, 0.20, 0.10], [0.20, 0.10, 0.03]):
            mask = templates[mode][ids, k] & (lost[:, 0] >= 1)
            add = valid & (peak >= threshold) & (lead >= gap) & mask
            variants.append(np.where(old, prior, np.where(add, k, 0)))
            params.append((veto, mode, threshold, gap))
    return params, np.stack(variants)


def choose(params, pred, old, train):
    # Rank by the development sample only, abstain on any new risk or lost correction.
    before = judge[ids[train], old[train]]
    after = judge[ids[train], pred[:, train]]
    changed = pred[:, train] != old[train]
    risk = (((after > 1) & changed) | ((before == 1) & (after != 1))).sum(1)
    gain = ((after == 1) & (before != 1)).sum(1)
    removed = ((before > 1) & (after == 0)).sum(1)
    objective = np.where(risk == 0, 2 * gain + removed, -10000)
    best = int(np.argmax(objective))
    return best, dict(
        params=params[best], development_gain=int(gain[best]), development_removed=int(removed[best]), n=len(params)
    )


def deltas(old, new, mask=None):
    if mask is None:
        mask = np.ones(151, bool)
    a = judge[ids, old]
    b = judge[ids, new]
    change = old != new
    return {
        k: (np.flatnonzero(mask & x) + 1).tolist()
        for k, x in {
            'fixed': b == 1,
            'extra': (b == 2) | (b == 3),
            'wrong': b == 5,
            'unknown': b == 4,
            'gained': (b == 1) & (a != 1),
            'lost': (a == 1) & (b != 1),
            'new_extra': change & ((b == 2) | (b == 3)),
            'new_wrong': change & (b == 5),
            'new_unknown': change & (b == 4),
            'removed_extra': change & ((a == 2) | (a == 3)) & ~((b == 2) | (b == 3)),
            'altered': change,
        }.items()
    }


def counts(*args):
    return {k: len(v) for k, v in deltas(*args).items()}


def evaluate(pool='MSAP'):
    names = subsets(pool)
    variants = {'V18': v18, 'V18-safe': v18safe}
    folds = []
    raw = {}
    for name in names:
        direct = np.zeros(151, int)
        plus = direct.copy()
        tuned = direct.copy()
        strength = np.zeros_like(dest, float)
        for h in games:
            test = g == h
            old = base(h)
            score = votes_for(name, h)
            strength[test] = score[test]
            single, mix = fixed(score, old)
            direct[test] = single[test]
            plus[test] = mix[test]
            params, pred = proposals(score, old)
            arg, info = choose(params, pred, old, ~test)
            tuned[test] = pred[arg, test]
            folds.append(dict(method=name, held_out=h, **info))
        variants[name] = direct
        variants['V18+' + name] = plus
        variants['CV+' + name] = tuned
        raw[name] = strength
    for p in variants.values():
        assert ((p == 0) | allowed[ids, p]).all()
    return variants, folds, raw


def write(file, rows):
    with open(file, 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(rows)


def save(variants, folds, raw):
    stats = []
    allteams = []
    decisions = []
    changes = {}
    for name, p in variants.items():
        changes[name] = deltas(v18, p)
        stats.append(dict(method=name, **counts(v18, p)))
        for team in sorted({e['side'] for e in episodes}):
            mask = np.array([e['side'] == team for e in episodes])
            e = episodes[np.flatnonzero(mask)[0]]
            allteams.append(
                dict(method=name, game=e['match'], team=e['team'], total=mask.sum(), **counts(v18, p, mask))
            )
        for i, k in enumerate(p):
            e = episodes[i]
            decisions.append(
                dict(
                    method=name,
                    n=i + 1,
                    game=e['match'],
                    team=e['team'],
                    time=e['time'],
                    source=e['src'],
                    v18=dest[i, v18[i]],
                    decision=dest[i, k],
                    verdict=labels[judge[i, k]],
                    change=int(k != v18[i]),
                )
            )
    write('metrics.csv', stats)
    write('by-team.csv', allteams)
    write('decisions.csv', decisions)
    np.savez('predictions.npz', **variants)
    np.savez('strength.npz', **raw)
    Path('folds.json').write_text(json.dumps(folds, indent=2))
    Path('changes.json').write_text(json.dumps(changes, indent=2))


if __name__ == '__main__':
    import sys

    pool = sys.argv[1] if len(sys.argv) > 1 else 'MSAP'
    variants, folds, raw = evaluate(pool)
    if pool == 'MSAP':
        save(variants, folds, raw)
    for name, p in variants.items():
        d = deltas(v18, p)
        print(
            name,
            *[len(d[k]) for k in ['fixed', 'extra', 'wrong', 'unknown']],
            '+',
            d['gained'],
            'lost',
            len(d['lost']),
            'extra+',
            len(d['new_extra']),
            'removed',
            d['removed_extra'],
        )
