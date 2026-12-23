"""Input integrity, no edits, threshold isolation, independent scalar scorer, media and grid tests."""

import numpy as np
from bench import allowed, count, data, grp, ids, labels, n, prevslot, rows, slot, split_masks, to_ids
from fusion import context
from second import metadata
from selected import choose

s = np.load('stability.npz')
test = np.load('cross.npy')
probs = np.load('probs.npy')


def run(review):
    out = []
    for i in ids:
        args = [
            dict(
                features=data[k],
                context=context[k],
                previous=bool(prevslot[i - 1] == slot[k]),
                protected=not allowed[k],
                forest_score=probs[k],
            )
            for k in np.flatnonzero(n == i)
        ]
        v = choose(args, metadata[i - 1], allow_review=review)
        out.append(v[0] if v else -1)
    return np.array(out)


if __name__ == '__main__':
    assert len(allowed) == 625 and allowed.sum() == 500
    assert all(not set(grp[split_masks(ex)]) & set(ex) for ex in ('s', 'j', 'm', 'r', 'h', 'sh', 'rm'))
    actual = run(True)
    assert np.array_equal(actual, to_ids(s['selected'])), ids[actual != to_ids(s['selected'])]
    conservative = run(False)
    np.save('stable.npy', conservative)
    assert count(conservative) == [34, 2, 1, 0, 0]
    assert count(to_ids(test)) == [36, 2, 1, 0, 0]
    assert count(actual) == [37, 2, 1, 0, 0]
    assert (conservative != actual).sum() == 3
    for x in [conservative, actual, to_ids(test)]:
        assert all(rows[i - 1]['status'] == 'review' for i in ids[x >= 0])
    p = np.vstack([np.load('outer.npz')['p'], np.load('second.npz')['test']])
    new = labels[ids - 1, np.where(s['selected'], 0, p)]
    assert (new[new.max(1) <= 1] == 1).sum() == 0
    print('verified', len(p), len(s['p']), len(np.unique(np.vstack([p, s['p']]), axis=0)))
    print(
        'marginal opportunities',
        [(int(i), int((new[new[:, i - 1] == 1] > 1).sum(1).min())) for i in ids[(new == 1).any(0)]],
    )
