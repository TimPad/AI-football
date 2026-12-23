"""Input preparation for the offline player-linking benchmark. Label rows never define boundaries."""

import numpy as np
import polars as pl


def build_segments(rows, indices, quality, labels, gap=1.5):
    """Match original row numbers to unmodified detector tracks. Labels are anonymous, -1 is unknown."""
    r = (
        rows.with_row_index('_row')
        .filter(pl.col('role').is_in(['player', 'goalkeeper']) & pl.col('team').is_in(['A', 'B']))
        .sort('track_id', 'ts')
    )
    row = r['_row'].to_numpy()
    tid, t = r['track_id'].to_numpy(), r['ts'].to_numpy()
    start = np.r_[0, np.flatnonzero((np.diff(tid) != 0) | (np.diff(t) > gap)) + 1]
    stop = np.r_[start[1:], len(t)]
    seg = np.repeat(np.arange(len(start)), stop - start)
    lookup = np.full(len(rows), -1)
    lookup[row] = seg
    use = lookup[indices]
    if (use < 0).any() or len(np.unique(use)) != len(start) or len(indices) != len(quality):
        raise ValueError('Unmatched or missing crops')
    xy = r.select('x_m', 'y_m', 'vx', 'vy').to_numpy()
    edges = []
    for a, b in zip(start, stop, strict=True):
        u = t[a:b]
        edges.append([np.median(xy[a:b][mask], axis=0) for mask in (u <= u[0] + 0.5, u >= u[-1] - 0.5)])
    count = np.zeros((len(start), int(labels.max()) + 1), np.int64)
    known = labels[row] >= 0
    np.add.at(count, (seg[known], labels[row[known]]), 1)
    side = (r['team'].to_numpy() == 'B').astype(int)
    if np.any(side != side[start][seg]):
        raise ValueError('Team changes within a fragment')
    return dict(
        tid=tid[start],
        t0=t[start],
        t1=t[stop - 1],
        length=stop - start,
        side=side[start],
        keeper=(r['role'].to_numpy()[start] == 'goalkeeper'),
        edge=np.asarray(edges),
        sample=use,
        quality=quality,
        counts=count,
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def pool_frames(data, bank):
    """Independent of labels. Pool raw, match-centred and quality-weighted team residuals."""
    n = len(data['tid'])
    idx = data['sample']
    side = data['side'][idx]
    weights = np.maximum(data['quality'].astype('f4'), 0.05)[:, None] ** 2

    def pool(x):
        y = np.zeros((n, x.shape[1]), np.float32)
        np.add.at(y, idx, x)
        return unit(y)

    features = {}
    for name in ('siglip', 'dino', 'osnet', 'hsv'):
        x = unit(bank[name].astype('f4'))
        features[name + '0'] = pool(x)
        features[name] = pool(unit(x - x.mean(axis=0)))
        residual = x - np.stack([x[side == i].mean(0) for i in [0, 1]])[side]
        features[name + 'q'] = pool(unit(residual) * weights)
    return features
