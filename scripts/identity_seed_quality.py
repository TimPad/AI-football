"""Screen organizer example tracks using the ordered crops, without player labels."""

import numpy as np
from scripts.identity_features import unit

MIN_FRAMES = 8
NEIGHBORS = 5


def _change_points(features, starts, time):
    """For each usable track find the strongest sustained visual change.

    Each time segment needs several different frames. Compare the two
    directions separately for each encoder before averaging their cosines.
    """
    cuts = []
    for i, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        if end - start < MIN_FRAMES:
            continue
        for split in range(start + 3, end - 2):
            if time[split - 1] - time[start] >= 0.4 and time[end - 1] - time[split] >= 0.4:
                cuts.append((i, start, split, end))
    if not cuts:
        return np.empty((0, 4), dtype=int)
    cuts = np.asarray(cuts)
    ids, lo, mid, hi = cuts.T
    similarity = np.zeros(len(cuts))
    for vectors in features:
        sums = np.vstack([np.zeros((1, vectors.shape[1])), vectors.cumsum(axis=0, dtype=np.float64)])
        for k in range(0, len(cuts), 1024):
            q = slice(k, k + 1024)
            left = unit(sums[mid[q]] - sums[lo[q]])
            right = unit(sums[hi[q]] - sums[mid[q]])
            similarity[q] += np.einsum('ij,ij->i', left, right) / len(features)
    # A change in one descriptor alone is not enough.
    order = np.lexsort((similarity, ids))
    best = order[np.r_[True, np.diff(ids[order]) != 0]]
    return cuts[best[similarity[best] < 0.20]]


def _mixed(left, right, pool, scores, candidates, colors):
    """Require two distinct groups of visual neighbours as independent support."""
    peers = []
    for vector in (left, right):
        similarity = pool @ vector
        similarity[~candidates] = -np.inf
        nearest = np.argpartition(-similarity, NEIGHBORS - 1)[:NEIGHBORS]
        if similarity[nearest].mean() < 0.45:
            return False
        peers.append(nearest)
    a, b = peers
    if np.intersect1d(a, b).size:
        return False
    within = [scores[np.ix_(v, v)].sum() / (NEIGHBORS * (NEIGHBORS - 1)) for v in peers]
    across = scores[np.ix_(a, b)].mean()
    if max(within) < 0.80 or across >= 0.15:
        return False

    # color_feature stores three horizontal HSV bands. A change confined
    # to the lower body needs agreement within both groups of neighbours.
    first, last = (unit(v.mean(axis=0).reshape(3, -1)) for v in colors)
    shirt, shorts, _ = np.einsum('ij,ij->i', first, last)
    return shirt < 0.82 or (shorts < 0.88 and min(within) >= 0.60 and across < 0.12)


def screen_examples(data, frames, time, aspect, scores):
    """Return one reason per track in score-bank order. Empty means usable."""
    count = len(data['tid'])
    idx, quality = data['sample'], data['quality']
    if not len(idx) or not (len(time) == len(aspect) == len(quality) == len(idx)) or scores.shape != (count, count):
        raise ValueError('Mismatched example frame data')
    order = np.lexsort((-quality, time, idx))
    order = order[np.r_[True, (np.diff(time[order]) > 0) | (np.diff(idx[order]) != 0)]]
    order = order[quality[order] >= 0.25]
    samples = idx[order]
    starts = np.searchsorted(samples, np.arange(count + 1))
    side = data['side']
    reasons = np.where(np.diff(starts) < MIN_FRAMES, 'sparse', '')
    if not len(order):
        return reasons

    features = []
    for key in ('dino', 'siglip', 'osnet'):
        vectors = unit(frames[key][order].astype(np.float32))
        for team in np.unique(side):
            mask = side[samples] == team
            if mask.any():
                vectors[mask] -= vectors[mask].mean(axis=0)
        features.append(unit(vectors))
    cuts = _change_points(features, starts, time[order])
    if not len(cuts):
        return reasons
    pool = []
    for vectors in features:
        pooled = np.zeros((count, vectors.shape[1]), np.float32)
        np.add.at(pooled, samples, vectors)
        pool.append(unit(pooled))
    pool = np.concatenate(pool, axis=1) / np.sqrt(np.float32(len(features)))
    shape = aspect[order]
    times = time[order]
    colors = frames['hsv'][order].astype(np.float32)
    for i, start, split, end in cuts:
        # A burst of near-identical frames at a gap can dominate the mean.
        # Discard that cut instead of moving it into the stable segment.
        if min(times[split - 1] - times[start], times[end - 1] - times[split]) < 1:
            continue
        # A cropped torso followed by a full-body view is often a camera cut.
        if min(np.median(shape[start:split]), np.median(shape[split:end])) < 1.6:
            continue
        candidates = (side == side[i]) & (np.diff(starts) >= 5)
        candidates[i] = False
        if candidates.sum() < 2 * NEIGHBORS:
            continue
        left, right = [
            np.concatenate([unit(x[a:b].sum(0, keepdims=True))[0] for x in features])
            / np.sqrt(np.float32(len(features)))
            for a, b in [(start, split), (split, end)]
        ]
        if _mixed(left, right, pool, scores, candidates, (colors[start:split], colors[split:end])):
            reasons[i] = 'mixed'
    return reasons
