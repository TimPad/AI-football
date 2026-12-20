"""Simultaneous lineup estimates for the ledger track and nearby release candidates."""

from collections import defaultdict

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from .pass_author_kit import Sample, _features


def _samples(tracks, events):
    """Sparse context from ±6 s, then all visible kits around the possible release."""
    ts = tracks['ts'].unique().sort().to_numpy()
    if not len(ts):
        return [], []
    wanted = defaultdict(set)
    all_tracks = set()
    additional = set()
    for row in events:
        t = row['start_ms'] / 1000
        for dt in np.arange(-6, 6.01, 0.2):
            ti = ts[np.argmin(abs(ts - t - dt))]
            wanted[ti].add(row['track_id'])
            if abs(dt) <= 1.21:
                if round(dt * 10) % 4 == 0:
                    all_tracks.add(ti)
                if row.get('recipient_track_id') is not None:
                    wanted[ti].add(row['recipient_track_id'])
        for dt in np.arange(-1.6, min(2.4, 0.51 + (row['end_ms'] - row['start_ms']) / 1000), 0.2):
            additional.add(ts[np.argmin(abs(ts - t - dt))])
    dense, extra = [], []
    selected = tracks.filter(pl.col('ts').is_in(list(set(wanted) | additional))).sort('ts', 'track_id')
    for ti, tid, x, y, right, bottom, conf in selected.select(
        'ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf'
    ).iter_rows():
        if right - x < 14 or bottom - y < 55 or conf < 0.27:
            continue
        sample = Sample(ti, tid, None, (max(0, round(x)), max(0, round(y)), round(right), round(bottom)), conf)
        if ti in all_tracks or tid in wanted.get(ti, ()):
            dense.append(sample)
        elif ti in additional:
            extra.append(sample)
    return dense, extra


def _scores(samples, vectors, gallery, labels):
    """Exclude the entire physical query track even if it straddles a split."""
    keys, features = gallery
    center = features.mean(axis=0)

    def normalize(v):
        z = v - center
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-5)

    train = [i for i, sample in enumerate(keys) if sample.player in labels and sample.confidence >= 0.5]
    if len(train) < 16:
        return None
    references = normalize(features[train])
    targets = np.eye(len(labels), dtype=np.float32)[[labels.index(keys[i].player) for i in train]]
    tid = np.array([keys[i].track for i in train])
    ms = np.array([round(keys[i].ts * 1000) for i in train])
    query = normalize(vectors)
    dq = np.array([s.track for s in samples])
    times = np.array([round(1000 * s.ts) for s in samples])
    mat = np.zeros((len(dq), len(labels)))
    nn = np.zeros_like(mat)
    valid = np.zeros(len(dq), dtype=bool)
    for fold in range(11):
        mask = dq % 11 == fold
        other = tid % 11 != fold
        if not mask.any() or other.sum() < 16:
            continue
        g = references[other]
        y = targets[other]
        if (y.sum(axis=0) > 0).sum() < 2:
            continue
        valid[mask] = True
        test = query[mask]
        pred = np.linalg.solve(g.T @ g + 0.65 * np.eye(g.shape[1], dtype='f'), g.T @ y)
        sv = test @ g.T
        top = np.argpartition(sv, -16, axis=1)[:, -16:]
        distance = np.abs(ms[other][top] - times[mask, None])
        weight = (0.45 + 0.55 * np.exp(-distance / 45000)) * np.exp(np.take_along_axis(sv, top, axis=1) * 10)
        nn[mask] = np.sum(y[top] * weight[..., None], axis=1) / weight.sum(axis=1, keepdims=True)
        mat[mask] = 0.63 * (test @ pred + y.mean(0)) + 0.37 * nn[mask]
    return dq, times, mat, nn, valid


def _joint(events, bound, labels, scores, conf, *, extended):
    """Give each player at most one visible track, allowing unassigned tracks."""
    dq, times, mat, nn, valid = scores
    out = {}
    for q in events:
        m = q['start_ms']
        ids = sorted(set(dq[valid & (abs(times - m) < (1450 if extended else 460))].tolist()))
        if not ids:
            continue
        rows = []
        cost = []
        deltas = abs(times - m)
        for t in ids:
            idx = (dq == t) & (deltas <= 6000)
            w = np.exp(-deltas[idx] / 2100) * np.minimum(1, conf[idx] / 0.85) ** 2
            p = np.average(mat[idx], axis=0, weights=w)
            v = np.average(nn[idx], axis=0, weights=w)
            close = idx & (deltas <= (1450 if extended else 1300))
            local = np.average(mat[close], axis=0, weights=conf[close])
            anchors = sorted(
                (max(a - m, m - b, 0), pid, a - m, b - m)
                for a, b, pid in bound.get(t, [])
                if b > a and pid in labels and a <= m + 3500 and b >= m - 3500
            )
            support = np.zeros(len(labels))
            if anchors and len({r[1] for r in anchors}) == 1:
                gap, pid, _, _ = anchors[0]
                support[labels.index(pid)] = 0.9 if gap == 0 else 0.30 * np.exp(-gap / 3000)
            c = 0.7 * p + 0.3 * local + support
            cost.append(c)
            rows.append((t, p, v, local, idx, w, anchors))
        assign = dict(zip(*linear_sum_assignment(-np.column_stack([cost, np.full((len(ids), len(ids)), 0.13)]))))
        info = {}
        for i, (t, p, v, local, idx, w, anchors) in enumerate(rows):
            best = p.argmax()
            select = int(assign[i]) if assign[i] < len(labels) else None
            margin = p[best] - np.delete(p, best).max()
            agree = np.average(mat[idx].argmax(1) == best, weights=w)
            info[t] = dict(
                best=labels[best],
                local=labels[local.argmax()],
                nn=labels[v.argmax()],
                joint=labels[select] if select is not None else None,
                anchors=anchors[:6],
                strength=round(float(p[best]), 4),
                margin=round(float(margin), 4),
                agree=round(float(agree), 4),
                samples=int(idx.sum()),
                snap=int(deltas[idx].min()),
            )
        out[q['id']] = info
    return out


def lineups(tracks, events, bound, roster, gallery, video, models, cache):
    if not gallery or len(roster) < 2:
        return {}, {}
    dense, extra = _samples(tracks, events)
    samples = dense + extra
    if not samples:
        return {}, {}
    vectors = np.vstack(
        [
            _features(video, batch, models, cache.with_suffix(suffix) if cache else None)
            for batch, suffix in [(dense, '.dense.npz'), (extra, '.additional.npz')]
            if batch
        ]
    )
    labels = list(roster)
    scores = _scores(samples, vectors, gallery, labels)
    if scores is None:
        return {}, {}
    conf = np.array([s.confidence for s in samples])
    # Both temporal views reuse one fit per fold. Classification is per sample.
    base = tuple(arr[: len(dense)] for arr in scores)
    return (
        _joint(events, bound, labels, base, conf[: len(dense)], extended=False),
        _joint(events, bound, labels, scores, conf, extended=True),
    )


def conflict(bound, track, ms, player):
    return any(
        tid != track and lo + 140 < ms < hi - 140 and pid == player
        for tid, intervals in bound.items()
        for lo, hi, pid in intervals
    )


def bridge(tracks, row, bound, roster):
    """Only bridge a short gap on a continuous track with one nearby identity."""
    t, m = row['track_id'], row['start_ms']
    anchors = sorted(
        (max(a - m, m - b, 0), pid, a, b)
        for a, b, pid in bound.get(t, ())
        if b > a and pid in roster and a <= m + 3000 and b >= m - 3000
    )
    if len({a[1] for a in anchors}) != 1:
        return None
    _, pid, a, b = anchors[0]
    if b - a < 300 or conflict(bound, t, m, pid):
        return None
    lo = min(m, b - 180)
    hi = max(m, a + 180)
    tr = tracks.filter((pl.col('track_id') == t) & pl.col('ts').is_between((lo - 50) / 1000, (hi + 50) / 1000)).sort(
        'ts'
    )
    if len(tr) < 3:
        return None
    ts, left, top, right, bottom = tr.select('ts', 'x1', 'y1', 'x2', 'y2').to_numpy().T
    h = bottom - top
    if np.any(h <= 0):
        return None
    timegap = np.max(np.diff(np.r_[lo - 50, ts * 1000, hi + 50]))
    jump = np.max(np.hypot(np.diff((left + right) / 2), np.diff(bottom)) / h[:-1])
    size = np.max(abs(np.diff(np.log(h))))
    return pid if timegap <= 140 and jump <= 0.4 and size <= 0.34 else None
