"""Measure sensitivity of the only learned branch while leaving one match out."""

import numpy as np
from bench import count, data, features, games, grp, ids, results, split_masks, to_ids, val, y
from fusion import compose, rules
from sklearn.ensemble import ExtraTreesClassifier

columns = [
    k
    for k in features
    if not (
        k.startswith(('sam', 'os_', 'path_sam', 'raw_', 'kit_'))
        or k
        in (
            'mean_gain',
            'old_fit',
            'peak_gain',
            'matches',
            'distinct',
            'conflicts',
            'empty',
            'rev',
            'rev_gap',
            'ret',
            'cycle',
            'leader',
            'stable',
        )
    )
]
X = np.stack([val[k] for k in columns], axis=1)


def estimator(seed, trees=90):
    return ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=2, random_state=seed, n_jobs=1)


if __name__ == '__main__':
    probs = []
    for seed in range(821, 841):
        pred = np.zeros(len(data))
        for game in games:
            train = split_masks([game])
            test = grp == game
            pred[test] = estimator(seed).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        probs.append(pred)
    assert np.allclose(probs[0], np.load('probs.npy'))
    allp = np.array([compose(rules(q))[0] for q in probs])
    base = np.load('stability.npz')['selected']
    print(
        'different',
        [
            (int(i), int((allp[:, i - 1] == base[i - 1]).sum()))
            for i in ids
            if not (allp[:, i - 1] == base[i - 1]).all()
        ],
    )
    from collections import Counter

    print(Counter(tuple(count(to_ids(p))) for p in allp))
    results('median', compose(rules(np.median(probs, axis=0)))[0])
    np.savez_compressed('seeds.npz', probs=probs, p=allp)
