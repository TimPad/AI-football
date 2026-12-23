"""Evaluate without sharing a match across folds, including choice of threshold."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from evidence import baseline, classify, rows

data = json.load(open('features.json'))
natives = json.load(open('methods.json'))
assert all(set(a) <= set(data[0]) for a in data)
val = {k: np.array([a.get(k, 0) for a in data]) for k in data[0]}
n = val['n']
j = val['j']
ids = np.arange(1, 152)
games = 'sjmrh'
g = np.array([a['team'][0] for a in rows])
eligible = np.array([a['status'] == 'review' for a in rows])
locks = [a for a in rows if a['status'] != 'review']


def protected(i, c):
    a = rows[i - 1]
    if a['status'] != 'review':
        return True
    # Do not touch the target of an overlapping protected edit.
    return any(
        b['team'][0] == a['team'][0]
        and abs(float(a['sec']) - float(b['sec'])) <= 1.05
        and int(b['target']) in (int(a['target']), c)
        for b in locks
    )


allowed = np.array([not protected(i, c) for i, c in zip(n, j, strict=True)])
grp = g[n - 1]
cls = np.array([classify(i, c) for i, c in zip(n, j, strict=True)])
y = (cls == 'fixed').astype(int)
features = [k for k in val if k not in ('n', 'j')]
ix = np.flatnonzero(np.r_[True, n[:-1] != n[1:]])
idx = np.array([i for i in ids if i in n]) - 1
prev = np.array([baseline.get(i, -1) for i in ids])
assert set(np.where(prev >= 0)[0] + 1) == set(baseline)
names = ['fixed', 'false', 'other', 'unknown', 'wrong']


def count(out, mask=None):
    counts = Counter(classify(i, a) for i, a in enumerate(out, 1) if a >= 0 and (mask is None or mask[i - 1]))
    return [counts[k] for k in names]


# Vectorised outcome lookup, including abstentions. Never used as an input feature.
max_slot = int(n.max())
slot = np.zeros((len(data),), int)
labels = np.zeros((151, 1 + max(Counter(n).values())), int)
dest = np.full_like(labels, -1)
for i, (a, b, c) in enumerate(zip(n, j, cls, strict=True)):
    k = 1 + int(np.sum(labels[a - 1] > 0))
    labels[a - 1, k] = names.index(c) + 1
    dest[a - 1, k] = b
    slot[i] = k
prevslot = np.array([list(d).index(b) for b, d in zip(prev, dest, strict=True)])


def to_ids(sl):
    return dest[np.arange(151), sl]


def summarize(sl):
    return labels[np.arange(151), sl]


def aggregate(score):
    a = np.zeros((151, labels.shape[1]))
    a[n - 1, slot] = np.nan_to_num(score)
    order = np.argsort(-a, axis=1, kind='stable')
    best = order[:, 0]
    top = a[ids - 1, best]
    gap = top - a[ids - 1, order[:, 1]]
    allow = np.zeros_like(a, dtype=bool)
    allow[n - 1, slot] = allowed
    best = np.where(allow[ids - 1, best], best, 0)
    return best, top, gap


def preds(score, lo=0.5, diff=0.0):
    best, top, gap = aggregate(score)
    return np.where((top >= lo) & (gap >= diff), best, 0)


def as_slots(take):
    return aggregate(np.asarray(take, dtype=float))[0]


def results(title, p):
    stat = count(to_ids(p))
    print(
        title,
        stat,
        'added',
        list(map(int, ids[(summarize(p) == 1) & (prev < 0)])),
        'lost',
        list(map(int, ids[(summarize(prevslot) == 1) & (to_ids(p) != prev)])),
        'risks',
        list(map(int, ids[summarize(p) > 1])),
    )


def split_masks(excluded):
    return allowed & ~np.isin(grp, list(excluded))


def fit_models(excluded):
    import warnings

    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    warnings.filterwarnings('ignore', category=UserWarning)
    tag = ''.join(sorted(excluded))
    fn = Path('cache') / f'models_{tag}.npz'
    if fn.exists():
        return dict(np.load(fn))
    train = split_masks(excluded)
    test = ~train
    assert not set(grp[train]) & set(excluded)
    res = {}
    for group, columns in [
        ('all', features),
        ('small', [k for k in features if not k.startswith(('kit_', 'raw_')) and not k.endswith('_old')]),
        (
            'nomask',
            [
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
            ],
        ),
        (
            'geometry',
            'sam sam_gap sam_old rev rev_gap seed past pre_alt pre first end after raw_old separate sep_duration both matches distinct conflicts old_after mean_gain peak_gain old_fit'.split(),
        ),
    ]:
        X = np.stack([val[k] for k in columns], axis=1)
        for method, est in [
            ('extra', ExtraTreesClassifier(n_estimators=90, min_samples_leaf=2, random_state=821, n_jobs=1)),
            ('rf', RandomForestClassifier(n_estimators=80, min_samples_leaf=2, random_state=821, n_jobs=1)),
            (
                'gb',
                GradientBoostingClassifier(
                    n_estimators=45, learning_rate=0.07, max_depth=2, min_samples_leaf=4, random_state=821
                ),
            ),
            ('logit', make_pipeline(StandardScaler(), LogisticRegression(C=0.08, solver='liblinear', max_iter=400))),
            ('svm', make_pipeline(StandardScaler(), SVC(C=3, random_state=821))),
            (
                'mlp',
                make_pipeline(
                    StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(16,), alpha=0.6, solver='lbfgs', max_iter=130, random_state=821),
                ),
            ),
        ]:
            est.fit(X[train], y[train])
            sc = np.zeros(len(data))
            sc[test] = (
                1 / (1 + np.exp(-2 * est.decision_function(X[test])))
                if method == 'svm'
                else est.predict_proba(X[test])[:, 1]
            )
            res[method + '_' + group] = sc
    np.savez(fn, **res)
    return res


if __name__ == '__main__':
    import itertools
    import time

    start = time.time()
    print('grid', len(data), sum(allowed), sum(y[allowed]))
    results('v17', prevslot)
    for excl in list(itertools.combinations(games, 1)) + list(itertools.combinations(games, 2)):
        d = fit_models(excl)
        print('fit', ''.join(excl), len(d), round(time.time() - start, 1), flush=True)
