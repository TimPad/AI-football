"""Only read the frozen V18 folder. Build training-fold scores without the held-out game."""

import json
from pathlib import Path

import numpy as np
from data18 import E
from evidence import classify, rows

D = Path('../contacts-v18')


def read(name):
    return json.loads((D / name).read_text())


episodes = read('episodes.json')
data = read('features.json')
ctx = read('context.json')
signals = read('signals.json')
games = 'sjmrh'
g = np.array([e['id'][0] for e in E])
labels = ['skip', 'fixed', 'false', 'other', 'unknown', 'wrong']
ids = np.arange(151)


def protected(i, c):
    a = rows[i]
    if a['status'] != 'review':
        return True
    return any(
        b['status'] != 'review'
        and b['team'][0] == a['team'][0]
        and abs(float(a['sec']) - float(b['sec'])) <= 1.05
        and int(b['target']) in (int(a['target']), c)
        for b in rows
    )


keys = [(d['n'] - 1, d['j']) for d in data]
assert keys == [(d['n'] - 1, d['j']) for d in ctx]
slots = [[-1] + [c for i, c in keys if i == n] for n in ids]
dest = np.full((151, max(map(len, slots))), -1, int)
allowed = np.zeros_like(dest, bool)
judge = np.zeros_like(dest)
for i, S in enumerate(slots):
    for k, j in enumerate(S[1:], 1):
        dest[i, k] = j
        allowed[i, k] = not protected(i, j)
        judge[i, k] = labels.index(classify(i + 1, j))
ix = np.array([k[0] for k in keys])
col = np.array([slots[i].index(c) for i, c in keys])


def wide(z):
    a = np.zeros_like(dest, float)
    a[ix, col] = z
    return a


v18 = np.load(D / 'cross.npy')
v18safe = np.array([slots[i].index(int(x)) for i, x in enumerate(np.load(D / 'stable.npy'))])
assert all(dest[i, k] == (episodes[i]['cv'] or -1) for i, k in enumerate(v18))
assert all(dest[i, k] == (episodes[i]['stable'] or -1) for i, k in enumerate(v18safe))
assert allowed.sum() == 500
assert (judge[ids, v18] == 1).sum() == 36
assert (judge[ids, v18safe] == 1).sum() == 34
field = wide([a['srole'] == a['drole'] and a['srole'] != 'referee' for a in ctx]).astype(bool)
sam = wide([a['sam'] for a in data])
margin = wide([a['sam_gap'] for a in data])
matched = wide([a['matches'] for a in data])
lost = np.array([a['lost40'] for a in signals])[:, None]


def base(h):
    name = Path('results') / ('base' + h + '.npy')
    if not name.exists():
        import os

        os.chdir(D)
        try:
            from fusion import compose, probabilities, rules

            p = next(x for x in json.load(open('last-folds.json')) if x['game'] == h)
            out = compose(rules(probabilities(h), p['parameters']))[0]
        finally:
            os.chdir('../contacts-v19')
        np.save(name, out)
    out = np.load(name)
    assert np.array_equal(out[g == h], v18[g == h])
    return out


if __name__ == '__main__':
    for h in games:
        print(h, (judge[ids, base(h)] == 1).sum())
    print('OK', len(data), allowed.sum(), np.unique(judge[ids, v18], return_counts=True))
