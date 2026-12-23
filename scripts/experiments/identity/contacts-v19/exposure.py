"""Exploratory follow-up. Count only visible detections and require prior separate tracks."""

from itertools import product

import numpy as np
from base19 import E, allowed, base, data, dest, field, g, games, ids, judge, margin, matched, sam, slots, v18, wide
from evaluate19 import deltas, subsets, write
from scores19 import scores


def options():
    seen = np.ones_like(dest, dtype=float)
    separate = np.zeros_like(dest, dtype=int)
    for i, e in enumerate(E):
        src = e['target']
        for k, key in enumerate(slots[i]):
            j = src if k == 0 else key
            count = total = 0
            for frame in e['frames']:
                boxes = {b[0]: b[1:5] for b in frame['boxes']}
                if 0.12 <= frame['t'] <= 1.05:
                    total += 1
                    count += int(j in boxes)
                if -0.99 <= frame['t'] <= -0.16 and j in boxes and src in boxes:
                    x, y = boxes[src], boxes[j]
                    if abs(x[0] + x[2] - y[0] - y[2]) > 0.8 * (x[2] - x[0] + y[2] - y[0]):
                        separate[i, k] += 1
            seen[i, k] = max(3, count) / max(1, total)
    return seen, separate


seen, separate = options()
reverse = wide([x['rev'] for x in data])
past = wide([x['past'] for x in data])
seed = wide([x['seed'] for x in data])
conflict = wide([x['conflicts'] for x in data])
specs = list(product([0.6, 0.45, 0.3, 0.2], [3, 2], [0.6, 0.5], [0.15, 0.05], [0.75, 0.6], ['early', 'past']))


def predict(z):
    score = np.minimum(1, z / seen)
    order = (-score).argsort(axis=1, kind='stable')
    k = order[:, 0]
    lead = score[ids, k] - score[ids, order[:, 1]]
    valid = allowed[ids, k] & field[ids, k] & (lead >= 0.10) & (matched[ids, k] >= 3)
    allrules = []
    for threshold, spacing, mask, adv, rev, anchor in specs:
        memory = seed if anchor == 'early' else past
        gate = (
            valid
            & (score[ids, k] >= threshold)
            & (separate[ids, k] >= spacing)
            & (sam[ids, k] >= mask)
            & (margin[ids, k] >= adv)
            & (reverse[ids, k] >= rev)
            & (memory[ids, k] >= 0.5)
        )
        allrules.append(np.where(gate, k, 0))
    return np.stack(allrules)


def train(p, old, mask):
    take = p[:, mask]
    lab = judge[ids[mask], take]
    new = (old[mask] == 0) & (take != 0)
    gains = ((lab == 1) & new).sum(1)
    risks = ((lab != 1) & new).sum(1)
    # A stand-alone extension has to show evidence on development games.
    # No gain in the four training games means retaining V18.
    utility = np.where(risks == 0, gains, -1)
    return int(np.argmax(utility)) if utility.max() > 0 else -1


def screen(pool='MSAP'):
    report = []
    chosen = {}
    examples = {}
    for name in subsets(pool):
        held = v18.copy()
        grid = np.zeros((len(specs), 151), int)
        folds = []
        for h in games:
            test = g == h
            z = np.mean([scores(part, h) for part in name], axis=0)
            p = predict(z)
            idx = train(p, base(h), ~test)
            folds.append(idx)
            add = test & (v18 == 0)
            if idx != -1:
                held[add] = p[idx, add]
            grid[:, test] = np.where(v18[test], v18[test], p[:, test])
        chosen[name] = (held, folds)
        assert np.all((grid == 0) | allowed[ids, grid])
        for r, v in enumerate(grid):
            delta = deltas(v18, v)
            report.append(
                dict(
                    method=name,
                    rule=r,
                    **dict(zip(['vote', 'separation', 'mask', 'lead', 'back', 'anchor'], specs[r], strict=True)),
                    gain=len(delta['gained']),
                    risk=len(delta['altered']) - len(delta['gained']),
                    additions=','.join(str(i) + '_' + str(dest[i - 1, v[i - 1]]) for i in delta['altered']),
                )
            )
            examples.setdefault(
                (len(delta['gained']), len(delta['altered']) - len(delta['gained'])), (name, r, delta['altered'])
            )
    return report, chosen, examples


if __name__ == '__main__':
    report, chosen, examples = screen()
    write('visibility.csv', report)
    for name, (p, fold) in chosen.items():
        d = deltas(v18, p)
        print(name, d['gained'], d['altered'], fold)
    for k in sorted(examples):
        if k[1] <= 2:
            print(k, examples[k])
    np.savez('visibility.npz', **{k: v[0] for k, v in chosen.items()})
