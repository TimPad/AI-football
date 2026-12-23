"""An exploratory post-review policy. Does not read the verdicts or change tracks."""

import numpy as np


def select_changes(
    episodes, features, context, baseline, track_votes, locked, *, paired=None, short=False, consensus=False
):
    """Output candidates to review. Caller supplies a pre-existing, read-only V18 decision."""
    out = baseline.copy()
    changes = []
    for i, e in enumerate(episodes):
        if baseline[i] >= 0:
            continue
        source = e['target']
        history = sum(-1.05 <= f['t'] <= -0.16 and any(b[0] == source for b in f['boxes']) for f in e['frames'])
        if history < 4:
            continue
        contenders = []
        for a, b in zip(features, context, strict=True):
            if a['n'] != i + 1:
                continue
            j = a['j']
            if (i, j) in locked or b['srole'] != b['drole'] or b['srole'] == 'referee':
                continue
            assert a['n'] == b['n'] and a['j'] == b['j']
            support = [v[i].get(j, 0) for v in track_votes]
            if consensus and (
                a['pre'] >= 4
                and a['pre_alt'] >= 3
                and a['sep_duration'] >= 0.3
                and a['old_after'] >= 3
                and min(support) > 0.5
            ):
                contenders.append((j, 'unanimous'))
                continue
            if not (
                a['leader']
                and a['sam'] >= 0.5
                and a['sam_gap'] >= 0.05
                and a['past'] >= 0.6
                and a['seed'] >= 0.5
                and a['matches'] >= 3
            ):
                continue
            # The two tracks must coexist after they separate. Require a second tracking signal.
            if a['sep_duration'] >= 0.3 and a['distinct'] >= 3 and max(support) >= 0.25:
                contenders.append((j, 'separated'))
            elif (
                paired is not None
                and paired[i]['duo'] >= 0.75
                and paired[i]['lost40'] >= 1
                and a['sam'] >= 0.65
                and a['sam_gap'] >= 0.10
                and max(support) >= 0.5
            ):
                contenders.append((j, 'reciprocal'))
            # A brief visible exit is review-only. Require consensus of both native trackers.
            elif (
                short
                and len(support) >= 2
                and 0 <= b['slast'] < b['dlast'] <= 1.0
                and a['pre_alt'] >= 3
                and a['rev'] >= 0.7
                and a['sam_gap'] >= 0.1
                and min(support[:2]) >= 0.2
            ):
                contenders.append((j, 'short'))
        if len(contenders) == 1:
            out[i] = contenders[0][0]
            changes.append((i + 1, *contenders[0]))
    return out, changes


if __name__ == '__main__':
    from base19 import E, ctx, data, dest, ids, keys, protected, slots, v18
    from base19 import signals as evidence
    from scores19 import read_track, vote

    lock = {k for k in keys if protected(*k)}
    tracks = {name: [vote(i, read_track(i + 1, kind)) for i in ids] for name, kind in [('M', 'mc'), ('S', 'sri')]}
    grid = {}
    for name in ['M', 'S', 'MS', 'Sjoint', 'MSjoint', 'MSexit']:
        signals = [tracks[m] for m in 'MS' if m in name]
        res, changes = select_changes(
            E,
            data,
            ctx,
            dest[ids, v18],
            signals,
            lock,
            paired=evidence if name.endswith(('joint', 'exit')) else None,
            short=name == 'MSexit',
        )
        print(name, changes)
        grid['Pair' + name] = np.array([slots[i].index(int(x)) for i, x in enumerate(res)])
    # Exploratory alternative: a jointly supported match can outvote a contaminated mask.
    # Require two simultaneously visible trajectories and a clear majority in each tracker.
    from base19 import allowed, field, g, wide
    from scores19 import scores

    ballots = np.stack([np.stack([scores(m, h)[i] for i, h in enumerate(g)]) for m in 'MSAP'])
    support = (ballots > 0.5).sum(axis=0)
    active = wide(
        [a['pre'] >= 4 and a['pre_alt'] >= 3 and a['sep_duration'] >= 0.3 and a['old_after'] >= 3 for a in data]
    ).astype(bool)
    for count in (2, 3, 4):
        ok = (support >= count) & active & allowed & field
        for base in ('V18', 'PairSjoint', 'PairMSjoint'):
            ref = v18 if base == 'V18' else grid[base]
            out = np.where((ref == 0) & (ok.sum(axis=1) == 1), ok.argmax(axis=1), ref)
            grid['Vote' + str(count) + base] = out
            print('Vote', count, base, [(int(i) + 1, int(dest[i, out[i]])) for i in ids[out != ref]])
    from evaluate19 import subsets

    mapped = {
        m: [dict(zip(slots[i], z[i, : len(slots[i])], strict=True)) for i in ids]
        for m, z in zip('MSAP', ballots, strict=True)
    }
    for sub in subsets('MSAP'):
        res, changes = select_changes(
            E, data, ctx, dest[ids, v18], [mapped[m] for m in sub], lock, paired=evidence, consensus=True
        )
        grid['Gate' + sub] = np.array([slots[i].index(int(x)) for i, x in enumerate(res)])
        print('Gate', sub, changes)
    np.savez('extra.npz', **grid)
