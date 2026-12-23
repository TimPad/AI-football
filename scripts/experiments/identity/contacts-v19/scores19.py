"""Directional votes on common boxes. Read annotations only to measure predictions."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from base19 import E, dest, g, games, ids, slots


def read_track(n, kind):
    raw = json.loads(Path(f'results/{kind}{n}.json').read_text())
    e = E[n - 1]
    assert raw['id'] == e['id']
    frames = e['frames']
    states = [{int(k): v for k, v in x.items()} for x in raw['states']]
    for s, f in zip(states, frames, strict=True):
        assert len(set(s.values())) == len(s)
        assert s.keys() <= {b[0] for b in f['boxes']}
    return states


def vote(i, states):
    e = E[i]
    src = e['target']
    anchor = Counter()
    for f, s in zip(e['frames'], states, strict=True):
        if -0.99 <= f['t'] <= -0.16 and src in s:
            anchor[s[src]] += 1
    if not anchor:
        return {}
    t, num = anchor.most_common(1)[0]
    if len(anchor) > 1 and anchor.most_common(2)[1][1] == num:
        return {}
    out = Counter()
    tot = 0
    for f, s in zip(e['frames'], states, strict=True):
        if 0.12 <= f['t'] <= 1.05:
            tot += 1
            for b, oid in s.items():
                if oid == t:
                    out[b] += 1
    return {j: h / max(1, tot) * min(num / 3, 1) for j, h in out.items()}


def matrix(outputs):
    m = np.zeros_like(dest, float)
    for i, probs in enumerate(outputs):
        m[i, 0] = probs.get(E[i]['target'], 0)
        for k, j in enumerate(slots[i][1:], 1):
            m[i, k] = probs.get(j, 0)
    return m


@lru_cache(None)
def votes(name):
    return matrix([vote(i, read_track(i + 1, name)) for i in ids])


@lru_cache(None)
def anchor(h):
    rows = [Counter() for _ in E]
    for k in games:
        suffix = ''.join(a for a in games if a in {k, h})
        arr = np.load(f'results/mot{suffix}.npy')
        for n, t, j, v in arr:
            i = int(n) - 1
            if g[i] == k:
                assert round(j) in [b[0] for b in E[i]['frames'][int(t)]['boxes']]
                rows[i][int(j)] += v
    for i, r in enumerate(rows):
        tot = sum(0.12 <= f['t'] <= 1.05 for f in E[i]['frames'])
        for j in r:
            r[j] /= max(1, tot)
        assert sum(r.values()) <= 1.00001
    return matrix(rows)


def scores(name, h):
    if name == 'A':
        return anchor(h)
    if name == 'P':
        return (votes('pi') + votes('pib')) * 0.5
    return votes({'M': 'mc', 'S': 'sri'}[name])


if __name__ == '__main__':
    import sys

    for name in sys.argv[1:]:
        pred = np.stack([scores(name, h)[i] for i, h in enumerate(g)])
        print(name, np.sum(pred.max(1) > 0), np.sum(pred[:, 1:].max(1) > 0), np.sum(pred[:, 1:].max(1) > 0.25))
