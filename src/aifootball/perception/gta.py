"""GTA-Link tracklet split and merge, adapted from GTA-Link e4d5cc4 (tracking-licenses.txt)."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.sports_appearance import normalized

MIN_TRACKLET = 100
MAX_CLUSTER_OBSERVATIONS = 2048
MERGE_DISTANCE = 0.4


@dataclass
class _Tracklet:
    track_id: int
    rows: np.ndarray
    frames: np.ndarray
    times: np.ndarray
    feature_sum: np.ndarray
    feature_count: int

    def merge(self, other: '_Tracklet') -> None:
        frames = np.concatenate((self.frames, other.frames))
        order = np.argsort(frames, kind='stable')
        self.rows = np.concatenate((self.rows, other.rows))[order]
        self.frames = frames[order]
        self.times = np.concatenate((self.times, other.times))[order]
        self.feature_sum += other.feature_sum
        self.feature_count += other.feature_count


def _parts(vectors: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    if len(rows) < MIN_TRACKLET:
        return [np.arange(len(rows))]

    from scipy.spatial.distance import cdist
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler

    # DBSCAN can allocate quadratic working memory. Fit on a uniform sample of long
    # tracklets, then assign all other usable crops to the fitted appearance clusters.
    samples = np.linspace(0, len(rows) - 1, min(len(rows), MAX_CLUSTER_OBSERVATIONS), dtype=int)
    features = normalized(vectors[rows[samples]], np.float64)
    valid = np.any(features, axis=1)
    samples, features = samples[valid], features[valid]
    if len(samples) < MIN_TRACKLET:
        return [np.arange(len(rows))]
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    labels = DBSCAN(eps=0.7, min_samples=10, metric='cosine').fit_predict(features)
    clusters = np.unique(labels[labels >= 0])
    if len(clusters) < 2:
        return [np.arange(len(rows))]

    def centers():
        return np.stack([features[labels == label].mean(axis=0) for label in clusters])

    noise = labels < 0
    if noise.any():
        labels[noise] = clusters[
            np.argmin(np.nan_to_num(cdist(features[noise], centers(), 'cosine'), nan=np.inf), axis=1)
        ]
    while len(clusters) > 3:
        centroids = centers()
        distances = np.nan_to_num(cdist(centroids, centroids, 'cosine'), nan=2.0)
        np.fill_diagonal(distances, np.inf)
        first, second = np.unravel_index(distances.argmin(), distances.shape)
        labels[labels == clusters[second]] = clusters[first]
        clusters = np.delete(clusters, second)

    full = np.empty(len(rows), dtype=int)
    centroids = centers()
    for start in range(0, len(rows), MAX_CLUSTER_OBSERVATIONS):
        stop = min(len(rows), start + MAX_CLUSTER_OBSERVATIONS)
        features = normalized(vectors[rows[start:stop]], np.float64)
        valid = np.any(features, axis=1)
        distances = cdist(scaler.transform(features), centroids, 'cosine')
        full[start:stop] = np.where(valid, clusters[np.argmin(np.nan_to_num(distances, nan=np.inf), axis=1)], -1)
    full[samples] = labels
    # An unavailable crop should retain an observation in the nearest labelled part.
    unlabeled = np.flatnonzero(full < 0)
    if len(unlabeled):
        known = np.flatnonzero(full >= 0)
        right = np.searchsorted(known, unlabeled).clip(0, len(known) - 1)
        left = (right - 1).clip(0, len(known) - 1)
        nearest = np.where(abs(known[left] - unlabeled) <= abs(known[right] - unlabeled), left, right)
        full[unlabeled] = full[known[nearest]]
    return [np.flatnonzero(full == label) for label in clusters]


def _stats(vectors: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, int]:
    total = np.zeros(vectors.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(rows), MAX_CLUSTER_OBSERVATIONS):
        features = normalized(vectors[rows[start : start + MAX_CLUSTER_OBSERVATIONS]], np.float64)
        count += int(np.any(features, axis=1).sum())
        total += features.sum(axis=0)
    return total, count


def _can_merge(first: _Tracklet, second: _Tracklet, max_gap_s: float | None) -> bool:
    # Factor 1.0 makes GTA-Link's spatial range the full extent of the input.
    # PTZ additionally honours the camera profile's time limit for reconnecting fragments.
    if first.frames[-1] < second.frames[0]:
        return max_gap_s is None or second.times[0] - first.times[-1] <= max_gap_s
    if second.frames[-1] < first.frames[0]:
        return max_gap_s is None or first.times[0] - second.times[-1] <= max_gap_s
    return not np.intersect1d(first.frames, second.frames, assume_unique=True).size


def _merge(tracklets: dict[int, _Tracklet], max_gap_s: float | None) -> None:
    if len(tracklets) < 2:
        return
    means = np.stack([part.feature_sum / max(part.feature_count, 1) for part in tracklets.values()])
    active = np.ones(len(tracklets), dtype=bool)
    no_match = (MERGE_DISTANCE, len(tracklets))

    def best_partner(first: int) -> tuple[float, int]:
        # Mean pairwise cosine distance is 1 minus the dot product of the two means.
        # Retain one candidate per row so a long match needs no quadratic matrix.
        distances = 1.0 - means[first + 1 :] @ means[first]
        candidates = np.flatnonzero(active[first + 1 :] & (distances < MERGE_DISTANCE))
        for offset in candidates[np.argsort(distances[candidates], kind='stable')]:
            second = first + 1 + int(offset)
            if _can_merge(tracklets[first], tracklets[second], max_gap_s):
                return float(distances[offset]), second
        return no_match

    nearest = {index: best_partner(index) for index in tracklets}
    while nearest:
        first = min(nearest, key=nearest.__getitem__)
        distance, second = nearest[first]
        if distance >= MERGE_DISTANCE:
            return
        merged = tracklets[first]
        merged.merge(tracklets.pop(second))
        active[second] = False
        del nearest[second]
        means[first] = merged.feature_sum / merged.feature_count
        distances = 1.0 - means[:first] @ means[first]
        for index, (_, partner) in nearest.items():
            if index == first or partner in (first, second):
                nearest[index] = best_partner(index)
            elif index < first:
                candidate = (float(distances[index]), first)
                if candidate < nearest[index] and _can_merge(tracklets[index], merged, max_gap_s):
                    nearest[index] = candidate


def refine_tracklets(tracks: pl.DataFrame, vectors: np.ndarray, *, max_gap_s: float | None = None) -> pl.DataFrame:
    if tracks.is_empty():
        return tracks
    next_id = int(tracks['track_id'].max()) + 1
    tracklets = {}
    ordered = tracks.with_row_index('position').select('position', 'track_id', 'row', 'frame_id', 'ts')
    for (track_id,), part in ordered.sort('track_id', 'frame_id').group_by('track_id', maintain_order=True):
        rows = part['row'].to_numpy()
        pieces = _parts(vectors, rows)
        for piece in pieces:
            total, count = _stats(vectors, rows[piece])
            new_id = track_id if len(pieces) == 1 else next_id
            if len(pieces) > 1:
                next_id += 1
            tracklets[len(tracklets)] = _Tracklet(
                new_id,
                part['position'].to_numpy()[piece],
                part['frame_id'].to_numpy()[piece],
                part['ts'].to_numpy()[piece],
                total,
                count,
            )
    _merge(tracklets, max_gap_s)
    ids = tracks['track_id'].to_numpy().copy()
    for part in tracklets.values():
        ids[part.rows] = part.track_id
    return tracks.with_columns(track_id=pl.Series(ids)).sort('frame_id', 'track_id')


def review_join_times(before: pl.DataFrame, after: pl.DataFrame, vectors: np.ndarray) -> dict[int, float]:
    """Find weak appearance transitions at the boundaries of actual GTA joins."""
    joined = after.select('row', 'ts', 'track_id').join(
        before.select('row', pl.col('track_id').alias('source_track')), on='row', validate='1:1'
    )
    candidates = []
    for (track_id,), part in joined.sort('track_id', 'ts').group_by('track_id'):
        source = part['source_track'].to_numpy()
        rows = part['row'].to_numpy()
        times = part['ts'].to_numpy()
        bounds = np.r_[0, np.flatnonzero(source[1:] != source[:-1]) + 1, len(part)]
        best = None
        for start, at, end in zip(bounds, bounds[1:], bounds[2:]):
            if min(at - start, end - at) < 5:
                continue
            left = normalized(vectors[rows[max(start, at - 16) : at]])
            right = normalized(vectors[rows[at : min(end, at + 16)]])
            left = left[np.any(left, axis=1)]
            right = right[np.any(right, axis=1)]
            if min(len(left), len(right)) < 5:
                continue
            means = normalized(np.stack((left.mean(axis=0), right.mean(axis=0))))
            distance = float(1.0 - means[0] @ means[1])
            if distance >= 0.17 and (best is None or distance > best[0]):
                best = (distance, track_id, float(times[at]))
        if best is not None:
            candidates.append(best)
    return {track_id: at for _, track_id, at in sorted(candidates, reverse=True)[:60]}
