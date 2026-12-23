"""Candidate algorithms for an offline comparison. All indices are local to one team, never roster IDs."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from aifootball.analytics.track_groups import Track, link_tracks

CHANNELS = ('siglip', 'dino', 'osnet', 'hsv')
LEARNED = ('boost', 'linear')


@dataclass
class Side:
    ids: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    length: np.ndarray
    edge: np.ndarray
    keeper: np.ndarray
    vectors: dict
    blocked: np.ndarray

    @classmethod
    def from_match(cls, data, features, side):
        ids = np.flatnonzero(data['side'] == side)
        t0, t1, length, edge, keeper = [data[k][ids] for k in ('t0', 't1', 'length', 'edge', 'keeper')]
        blocked = np.minimum.outer(t1, t1) - np.maximum.outer(t0, t0) > 0.3
        np.fill_diagonal(blocked, True)
        return cls(ids, t0, t1, length, edge, keeper, {k: x[ids] for k, x in features.items()}, blocked)

    def geometry(self, i, j):
        gap = self.t0[j] - self.t1[i]
        end = self.edge[i, 1]
        start = self.edge[j, 0]
        delta = start[:, :2] - end[:, :2]
        distance = np.linalg.norm(delta, axis=1)
        prediction = 0.5 * (end[:, 2:] + start[:, 2:]) * np.clip(gap + 0.45, 0, 1.25)[:, None]
        residual = np.linalg.norm(delta - prediction, axis=1)
        bench = (gap > 1) & ((np.maximum(end[:, 1], start[:, 1]) <= 0.6) | (np.minimum(end[:, 1], start[:, 1]) >= 19.4))
        return gap, distance, residual, bench

    def links_baseline(self):
        tracks = {
            i: Track(i, 'A', 'goalkeeper' if self.keeper[i] else 'player', self.t0[i], self.t1[i], e[0, :2], e[1, :2])
            for i, e in enumerate(self.edge)
            if self.length[i] >= 3
        }
        pairs = link_tracks(tracks, 20)
        return np.array([(i, j) for i, (j, _) in pairs.items()], int).reshape(-1, 2)


def views(side):
    sim = {k: x @ x.T for k, x in side.vectors.items()}
    for suffix in ('', 'q'):
        sim['dual' + suffix] = 0.55 * sim['siglip' + suffix] + 0.45 * sim['dino' + suffix]
        sim['mix' + suffix] = (
            0.42 * sim['siglip' + suffix]
            + 0.32 * sim['dino' + suffix]
            + 0.2 * sim['osnet' + suffix]
            + 0.06 * sim['hsv' + suffix]
        )
    sim['combined'] = 0.45 * sim['mix'] + 0.55 * sim['mixq']
    sim['kit'] = 0.6 * sim['osnetq'] + 0.4 * sim['hsvq']
    x = sim['combined']
    k = min(10, len(x) - 1)
    if k:
        near = np.argpartition(-x, k, axis=1)[:, : k + 1]
        level = np.take_along_axis(x, near, axis=1).mean(1)
        sim['scaled'] = x - 0.5 * (level[:, None] + level[None, :]) + 0.5
        graph = np.zeros_like(x)
        np.put_along_axis(graph, near, 1, axis=1)
        graph *= graph.T
        graph /= np.maximum(np.linalg.norm(graph, axis=1, keepdims=True), 1e-8)
        sim['reciprocal'] = 0.65 * x + 0.35 * (graph @ graph.T)
    else:
        sim['scaled'] = sim['reciprocal'] = x
    return sim


def features(side, sim, i, j):
    """Undirected comparisons. Earlier-ending track comes first for motion extrapolation."""
    swap = side.t1[i] > side.t1[j]
    a, b = np.where(swap, j, i), np.where(swap, i, j)
    gap, distance, residual, bench = side.geometry(a, b)
    lo = np.minimum(side.length[i], side.length[j])
    hi = np.maximum(side.length[i], side.length[j])
    return np.column_stack(
        [
            *[sim[k][i, j] for k in sim],
            np.log1p(lo),
            np.log1p(hi),
            side.keeper[i] != side.keeper[j],
            np.log1p(np.maximum(gap, 0)),
            gap < 0,
            distance,
            residual,
            distance / np.maximum(0.3, gap),
            bench,
        ]
    ).astype('f4')


def stitch_options(side, sim, learned):
    """Score only chronological arcs. Include a separate no-successor option for each node."""
    t0, t1 = side.t0, side.t1
    gaps = t0[None, :] - t1[:, None]
    i, j = np.where(
        (gaps >= -0.3) & (gaps <= 60) & (t1[None, :] > t1[:, None]) & (t0[None, :] >= t0[:, None]) & ~side.blocked
    )
    gap, dist, pred, bench = side.geometry(i, j)
    valid = dist <= 1.5 + 9 * np.maximum(0.2, gap)
    motion = np.exp(-dist / (2 + np.clip(gap, 0, 5)) - 0.09 * np.maximum(gap, 0))
    inertia = np.exp(-(0.3 * dist + 0.7 * pred) / (2 + np.clip(gap, 0, 5)) - 0.09 * np.maximum(gap, 0))
    if learned:
        scores = {name: matrix[i, j] for name, matrix in learned.items()}
        scores['hybrid'] = 0.8 * scores['boost'] + 0.2 * inertia
        scores['vote'] = 0.6 * scores['boost'] + 0.4 * scores['linear']
    else:
        scores = {'motion': motion, 'velocity': inertia}
        for key in ('siglip', 'osnet', 'dino', 'hsv', 'dual', 'combined', 'scaled', 'reciprocal'):
            look = np.clip(sim[key][i, j], 0, 1)
            for w in (0.35, 0.75):
                scores[f'{key}-{w}'] = w * look + (1 - w) * inertia
    n = len(t0)
    for window in (2, 6, 20, 60):
        use = valid & (gap <= window) & (~bench | (window == 60))
        a, b = i[use], j[use]
        for name, all_scores in scores.items():
            score = all_scores[use]
            # Compute the runner-up at both ends, including candidates below the accept threshold.
            rivals = np.zeros(len(a))
            for idx in (a, b):
                top = np.zeros(n)
                np.maximum.at(top, idx, score)
                winner = top[idx] == score
                second = np.zeros(n)
                np.maximum.at(second, idx[~winner], score[~winner])
                ties = np.bincount(idx[winner], minlength=n)
                rivals = np.maximum(rivals, np.where(winner & (ties[idx] == 1), second[idx], top[idx]))
            for floor in (0.25, 0.4, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97):
                keep = score >= floor
                aa, bb = a[keep], b[keep]
                for margin in (0.02, 0.08, 0.18):
                    mutual = score[keep] - rivals[keep] >= margin
                    yield (name, window, 'mutual', floor, margin), np.column_stack([aa[mutual], bb[mutual]])
                dummy = np.arange(n)
                matrix = coo_matrix(
                    (np.r_[1.1 - score[keep], np.full(n, 1.100001 - floor)], (np.r_[aa, dummy], np.r_[bb, dummy + n])),
                    shape=(n, n * 2),
                )
                row, col = min_weight_full_bipartite_matching(matrix.tocsr())
                yield (name, window, 'assignment', floor, 0), np.column_stack([row[col < n], col[col < n]])


def hierarchy(score, blocked, method, weights, thresholds):
    """Exact constrained average, duration-weighted, complete or single linkage, one tree per score matrix."""
    scores = np.where(blocked, -np.inf, score).astype('f4')
    np.fill_diagonal(scores, -np.inf)
    n = len(scores)
    labels = np.arange(n)
    size = np.sqrt(weights.astype(float)) if method == 'duration' else np.ones(n)
    if method not in ('average', 'complete', 'single', 'duration'):
        raise ValueError(method)
    rows = np.arange(n)
    nearest = scores.argmax(axis=1)
    best = scores[rows, nearest]
    for threshold in sorted(thresholds, reverse=True):
        while best.max() >= threshold:
            i = best.argmax()
            j = nearest[i]
            labels[labels == j] = i
            a, b = scores[i], scores[j]
            if method == 'complete':
                merged = np.minimum(a, b)
            elif method == 'single':
                merged = np.where(np.isfinite(a) & np.isfinite(b), np.maximum(a, b), -np.inf)
            else:
                merged = (size[i] * a + size[j] * b) / (size[i] + size[j])
            size[i] += size[j]
            scores[i] = scores[:, i] = merged
            scores[j] = scores[:, j] = -np.inf
            # A merged similarity never exceeds the larger source. Only former neighbours can change.
            dirty = (nearest == i) | (nearest == j)
            dirty[i] = dirty[j] = True
            update = rows[dirty]
            nearest[update] = scores[update].argmax(axis=1)
            best[update] = scores[update, nearest[update]]
        yield threshold, labels.copy()


def grouping_options(side, sim, learned, requested=None):
    scores = dict(learned or sim)
    if learned:
        scores['vote'] = 0.6 * scores['boost'] + 0.4 * scores['linear']
        scores['blend'] = 0.75 * scores['boost'] + 0.25 * sim['combined']
    # Give near, physically plausible continuations a head start, but keep cannot-links transitive.
    gaps = side.t0[None, :] - side.t1[:, None]
    i, j = np.where((gaps >= -0.3) & (gaps <= 20) & (side.t1[None, :] > side.t1[:, None]) & ~side.blocked)
    gap, dist, pred, bench = side.geometry(i, j)
    ok = (dist <= 1.5 + 9 * np.maximum(0.2, gap)) & ~bench
    motion = np.exp(-(0.3 * dist + 0.7 * pred) / (2 + np.clip(gap, 0, 5)) - 0.09 * np.maximum(gap, 0)) * ok
    for key in ('boost', 'vote') if learned else ('siglip', 'combined', 'mixq', 'reciprocal'):
        for w in (0.35, 0.7):
            a = scores[key].copy()
            a[i, j] = a[j, i] = a[i, j] + w * motion * (1 - a[i, j])
            scores[f'{key}+motion{w}'] = a
    for name, matrix in scores.items():
        if requested is not None and name not in requested:
            continue
        cuts = np.arange(5, 100, 5).tolist() + [97, 99]
        if name.split('+')[0] in ('siglip0', 'dino0', 'osnet0', 'hsv0'):
            cuts += [91, 92, 93, 94, 96, 98, 99.5, 99.8]
        for method in ('average', 'duration', 'complete', 'single'):
            for cut, groups in hierarchy(matrix, side.blocked, method, side.length, [x / 100 for x in cuts]):
                yield (name, method, cut), groups
