"""Offline checks for a person change between teammates in a reviewed match.

Use the original track_id for cross-validation. Even two manually separated
pieces of a parent must be held out together. No predicted player is exported.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.reciprocal_switches import _iou


@dataclass(frozen=True)
class Switch:
    track_id: int
    frame_id: int
    team: str
    reason: str


def sample_indices(tracks: pl.DataFrame) -> np.ndarray:
    """One confident observation per 200 ms, in video order."""
    return (
        tracks.with_row_index('_pos')
        .filter(pl.col('role').is_in(['player', 'goalkeeper']) & pl.col('in_pitch') & (pl.col('conf') >= 0.42))
        .with_columns(_bin=(pl.col('ts') * 5).floor().cast(pl.Int64))
        .sort(['conf', 'frame_id'], descending=[True, False])
        .unique(['track_id', '_bin'], keep='first', maintain_order=True)
        .sort('frame_id', 'track_id')['_pos']
        .to_numpy()
    )


def appearance(embeddings: np.ndarray, patches: np.ndarray) -> np.ndarray:
    """Augment Sports OSNet with hue and brightness distributions along the body."""
    import cv2

    if patches.shape != (len(embeddings), 32, 16, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected one BGR patch of size 16×32 per embedding')
    result = np.empty((len(patches), 65), np.float32)
    for start in range(0, len(patches), 4096):
        part = patches[start : start + 4096]
        hue, sat, v = cv2.split(cv2.cvtColor(part.reshape(-1, 512, 3), cv2.COLOR_BGR2HSV))
        bins = np.digitize(hue, [6, 19, 32, 55, 86, 109, 144, 164]) % 8
        bins = np.where(sat < 80, 8 + (v >= 136).astype(int) + (v >= 183).astype(int), bins)
        bins[v < 68] = 11
        bins[v < 40] = 12
        bins = bins.reshape((-1, 32, 16))
        # Head, jersey, shorts, shins and shoes. Avoid background at the sides.
        for j, (top, bottom, inset) in enumerate([(0, 6, 5), (6, 15, 2), (15, 21, 3), (21, 28, 2), (28, 32, 1)]):
            region = bins[:, top:bottom, inset : 16 - inset].reshape(len(part), -1)
            idx = region + np.arange(len(part))[:, None] * 13
            hist = np.bincount(idx.ravel(), minlength=len(part) * 13).reshape((-1, 13))
            result[start : start + len(part), 13 * j : 13 * (j + 1)] = hist / region.shape[1]
    return np.column_stack([embeddings.astype(np.float32), 0.20 * np.sqrt(result)])


def _overlap(frame, ids, box, teams):
    all_people = np.zeros(len(ids))
    same = np.zeros(len(ids))
    partner = np.full(len(ids), -1)
    order = np.lexsort((ids, frame))
    frames = frame[order]
    for step in range(1, len(ids)):
        pair = np.flatnonzero(frames[step:] == frames[:-step])
        if not len(pair):
            break
        a, b = order[pair], order[pair + step]
        near = (box[a, 0] < box[b, 2]) & (box[b, 0] < box[a, 2])
        a, b = a[near], b[near]
        iou = _iou(box[a], box[b])
        own = iou * (teams[a] == teams[b])
        for i, other in [(a, b), (b, a)]:
            change = own > same[i]
            partner[i[change]] = other[change]
            all_people[i] = np.maximum(all_people[i], iou)
            same[i] = np.maximum(same[i], own)
    return all_people, same, partner


def _predict(samples, features, labels, clean):
    """Five-fold ridge regression with less weight for long runs and frequent players."""
    players = sorted({str(value) for value in labels.values() if value is not None})
    if len(players) < 2:
        return None
    lookup = {player: i for i, player in enumerate(players)}
    targets = np.array([lookup.get(str(labels.get(item)), -1) for item in samples['review_track_id']])
    source = samples['track_id'].to_numpy()
    team = samples['review_team'].fill_null('-').to_numpy()
    allowed = (targets >= 0) & clean & ~samples['needs_review'].to_numpy() & (samples['conf'].to_numpy() >= 0.62)
    folds = source % 5
    x = np.column_stack([features, np.ones(len(samples), np.float32)]).astype(np.float32)
    scores = np.zeros((len(samples), len(players)), np.float32)
    sides = np.full((5, len(players)), '-')
    for fold in np.unique(folds):
        train = (folds != fold) & allowed
        for person in np.unique(targets[train]):
            known = np.unique(team[train & (targets == person)])
            if len(known) == 1:
                sides[fold, person] = known[0]
        train &= sides[fold, targets] != '-'
        if len(np.unique(targets[train])) < 2:
            continue
        y = targets[train]
        _, inv, count = np.unique(source[train], return_inverse=True, return_counts=True)
        w = np.maximum(1, count[inv] / 28) ** (-0.65) * np.maximum(1, np.bincount(y)[y] / 350) ** (-0.25)
        data = x[train]
        weighted = data * w[:, None].astype('float32')
        gram = data.T @ weighted
        gram.flat[:: len(gram) + 1] += 1.8
        responses = np.eye(len(players), dtype=np.float32)[y]
        coef = np.linalg.solve(gram, weighted.T @ responses)
        scores[folds == fold] = x[folds == fold] @ coef
    return scores, sides


class _Match:
    def __init__(self, rows, size, *, use_review_teams=True):
        self.ids = rows['track_id'].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.teams = rows['review_team'].fill_null('-').to_numpy() if use_review_teams else np.full(len(rows), '*')
        self.time = rows['ts'].to_numpy()
        box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        self.overlap, self.same, self.partner = _overlap(self.frame, self.ids, box, self.teams)
        x, y, r, b = box.T
        h = np.maximum(1, b - y)
        center = (box[:, :2] + box[:, 2:]) / 2
        self.jump = np.linalg.norm(np.diff(center, prepend=center[:1], axis=0), axis=1) / np.maximum(h, np.roll(h, 1))
        self.height = h
        self.scale = np.abs(np.log(h / np.roll(h, 1)))
        self.dt = np.diff(self.time, prepend=0)
        self.clean = (
            rows['in_pitch'].fill_null(False).to_numpy()
            & (self.teams != '-')
            & (rows['conf'].to_numpy() > 0.50)
            & (h >= 55)
            & (x > 3)
            & (r < size[0] - 3)
            & (b < size[1] - 3)
            & (self.overlap < 0.12)
        )

    def exchanges(self, k, features):
        """Both new appearances must match the opposite trajectories better."""
        source = self.ids[k]
        seen = {}
        for i in np.flatnonzero((self.same >= 0.15) & (self.teams != '-')):
            j = self.partner[i]
            if j < i or self.partner[j] != i:
                continue
            seen.setdefault((self.ids[i], self.ids[j]), []).append(i)
        for pair, contacts in seen.items():
            for cluster in np.split(contacts, np.flatnonzero(np.diff(self.time[contacts]) > 0.65) + 1):
                i = cluster[self.same[cluster].argmax()]
                # A very short encounter can leave one common detection before
                # the tracker loses a player. Require much stronger overlap.
                if len(cluster) < 2 and self.same[i] < 0.4:
                    continue
                peak = self.time[i]
                profiles = []
                for person in pair:
                    local = np.arange(*np.searchsorted(source, [person, person + 1]))
                    dt = self.time[k[local]] - peak
                    for direction in [-1, 1]:
                        window = local[(direction * dt > 0.13) & (direction * dt < 1.6)]
                        if len(window) >= 3 and (self.teams[k[window]] == self.teams[i]).all():
                            f = features[window].mean(0)
                            profiles.append(f / max(np.linalg.norm(f), 1e-8))
                if len(profiles) != 4:
                    continue
                a, b, c, d = profiles
                swapped = min(a @ d, b @ c)
                original = max(a @ b, c @ d)
                if swapped >= 0.81 and swapped - original >= 0.025:
                    yield int(i), int(self.partner[i])

    def candidates(self, k, score, sides, n):
        # Only compare two short runs of unoccluded observations. No data from
        # an adjacent trajectory can enter a window, however small the gap.
        centers = np.arange(n, len(k) - n + 1)
        p, q = centers - n, centers + n - 1
        t = self.time[k]
        centers = centers[
            (self.ids[k[p]] == self.ids[k[q]])
            & (t[centers] - t[centers - 1] < 1.85)
            & (t[centers - 1] - t[p] < 0.32 * n + 0.3)
            & (t[q] - t[centers] < 0.32 * n + 0.3)
        ]
        acc = np.vstack([np.zeros((1, score.shape[1])), np.cumsum(score, axis=0, dtype=np.float64)])
        u = (acc[centers] - acc[centers - n]) / n
        v = (acc[centers + n] - acc[centers]) / n
        a, b = u.argmax(1), v.argmax(1)
        for i in np.flatnonzero(a != b):
            m = centers[i]
            lo, hi = k[m - 1], k[m]
            fold = self.ids[lo] % 5
            old, new = a[i], b[i]
            team = sides[fold, old]
            if team == '-' or team != sides[fold, new] or self.teams[lo] != team or self.teams[hi] != team:
                continue
            vote = min((score[m - n : m].argmax(1) == old).mean(), (score[m : m + n].argmax(1) == new).mean())
            if vote < 0.6:
                continue
            left, right = u[i], v[i]
            strength = min(left[old] - np.partition(left, -2)[-2], right[new] - np.partition(right, -2)[-2])
            margin = min(left[old] - left[new], right[new] - right[old])
            avg = (left[old] - left[new] + right[new] - right[old]) / 2
            quality = 0.45 * strength + 0.30 * margin + 0.25 * avg + 0.12 * vote
            if quality < 0.20:
                continue
            w = np.arange(lo + 1, hi + 1)
            evidence = (
                np.clip(self.dt[w] - 0.04, 0, 0.4) * 2
                + np.minimum(self.jump[w], 0.7)
                + np.minimum(self.scale[w], 0.4)
                + 0.3 * self.overlap[w]
                - 0.08 * abs(self.time[w] - (self.time[lo] + self.time[hi]) * 0.5)
            )
            pos = w[evidence.argmax()]
            j = np.arange(max(0, pos - 20), min(len(self.ids), pos + 21))
            j = j[(self.ids[j] == self.ids[pos]) & (abs(self.time[j] - self.time[pos]) < 0.75)]
            contact = max(self.same[j])
            gap = self.dt[pos]
            yield int(pos), team, quality, contact, gap, max(self.overlap[j]), old, new, n


def _choose(match, candidates, pairs=()):
    accepted = []
    for a, b in pairs:
        if any(
            match.ids[i] in (match.ids[a], match.ids[b]) and abs(match.time[i] - match.time[a]) < 1.6
            for i, _ in accepted
        ):
            continue
        for j in (a, b):
            accepted.append(
                (j, Switch(int(match.ids[j]), int(match.frame[j]), str(match.teams[j]), 'teammate_exchange'))
            )
    for j, team, quality, contact, gap, overlap, old, new, n in sorted(candidates, key=lambda c: -c[2]):
        # A player with passing opponents can look different while turning.
        # Require a same-side witness, or a gap and a strong profile change.
        if contact >= 0.14 and quality >= 0.30:
            local = np.arange(max(1, j - 17), min(len(match.ids), j + 18))
            local = local[
                (match.ids[local - 1] == match.ids[j])
                & (match.ids[local] == match.ids[j])
                & (abs(match.time[local] - match.time[j]) < 0.7)
            ]
            if not len(local):
                continue
            # Find the physical break, which may precede the first clear sample.
            evidence = (
                np.minimum(match.dt[local], 0.35) * 2 + np.minimum(match.jump[local], 0.55) + 0.45 * match.same[local]
            )
            pos = local[evidence.argmax()]
            if match.dt[pos] < 0.075 and (match.jump[pos] < 0.32 or match.scale[pos] > 0.50):
                continue
            # A brief head-only detection often snaps back to the full body.
            recent = local[(local < pos) & (match.time[pos] - match.time[local] < 0.5)]
            if (
                match.dt[pos] < 0.25
                and len(recent) >= 3
                and match.height[pos - 1] < 0.5 * match.height[pos]
                and np.median(match.height[recent]) > 0.8 * match.height[pos]
            ):
                continue
            j = int(pos)
            reason = 'teammate_contact'
        elif gap >= 0.35 and quality >= 0.26 and overlap >= 0.20 and match.jump[j] >= 0.30:
            reason = 'teammate_gap'
        else:
            continue
        if any(match.ids[i] == match.ids[j] and abs(match.time[i] - match.time[j]) < 1.6 for i, _ in accepted):
            continue
        if match.teams[j] != team or match.teams[j - 1] != team:
            continue
        accepted.append((j, Switch(int(match.ids[j]), int(match.frame[j]), str(team), reason)))
        # A brief A→B→A change has two boundaries. A reversal of the profile
        # vote alone is insufficient without a second physical discontinuity.
        returns = [
            (confidence, k)
            for k, side, confidence, _, _, _, before, after, _ in candidates
            if match.ids[k] == match.ids[j]
            and side == team
            and before == new
            and after == old
            and 0.55 <= match.time[k] - match.time[j] < 1.6
            and confidence >= 0.30
            and match.jump[k] >= 0.2
            and match.scale[k] >= 0.3
            and match.teams[k] == team
        ]
        if returns:
            _, k = max(returns)
            if all(match.ids[i] != match.ids[k] or abs(match.time[i] - match.time[k]) >= 0.55 for i, _ in accepted):
                accepted.append((k, Switch(int(match.ids[k]), int(match.frame[k]), str(team), 'teammate_return')))
    return [cut for _, cut in sorted(accepted)]


def find_switches(
    tracks: pl.DataFrame, indices: np.ndarray, features: np.ndarray, labels: dict, *, frame_size=(1920, 1080)
) -> list[Switch]:
    """Propose cuts in a single recording. Labels are keyed by draft track ID."""
    if (
        features.ndim != 2
        or len(indices) != len(features)
        or not np.isfinite(features).all()
        or indices.ndim != 1
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(tracks))
    ):
        raise ValueError('Invalid feature rows')
    if not len(indices):
        return []
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate observations')
    ordered = tracks.with_row_index('_pos').sort('track_id', 'ts')
    match = _Match(ordered, frame_size)
    order = ordered['_pos'].to_numpy()
    idx = np.argsort(order)[indices]
    fitted = _predict(tracks[indices], features, labels, match.clean[idx])
    keep = np.argsort(idx)
    keep = keep[match.clean[idx[keep]]]
    candidates = []
    if fitted is not None:
        scores, sides = fitted
        for n in (3, 5, 8):
            candidates.extend(match.candidates(idx[keep], scores[keep], sides, n))
    pairs = match.exchanges(idx[keep], features[keep, :512])
    return _choose(match, candidates, pairs)


def apply_splits(tracks: pl.DataFrame, changes: list[Switch]) -> pl.DataFrame:
    """Only add boundaries. Both children require review; all draft keys survive."""
    if not changes:
        return tracks
    rows = tracks.with_row_index('_pos').sort('track_id', 'ts')
    ids = rows['track_id'].to_numpy()
    t = rows['ts'].to_numpy()
    segments = rows['segment_id'].to_numpy().astype(np.int64)
    reasons = rows['split_reason'].to_list()
    lookup = {(c.track_id, c.frame_id): c for c in changes}
    if len(lookup) != len(changes):
        raise ValueError('Duplicate proposals')
    existing = np.flatnonzero((ids[1:] == ids[:-1]) & (segments[1:] != segments[:-1])) + 1
    starts = []
    for j, (track, frame) in enumerate(zip(ids, rows['frame_id'], strict=True)):
        cut = lookup.pop((int(track), frame), None)
        if cut is None:
            continue
        if j == 0 or ids[j - 1] != track:
            raise ValueError('Cannot cut the first observation')
        if ((ids[existing] == track) & (abs(t[existing] - t[j]) <= 1.0)).any():
            continue
        if reasons[j] is not None or rows['review_team'][j] != cut.team:
            raise ValueError('Conflicting split or team')
        reasons[j] = cut.reason
        starts.append(j)
    if lookup:
        raise ValueError('Unknown proposal')
    if not starts:
        return tracks
    roots = np.zeros(len(rows), int)
    boundaries = np.flatnonzero(segments[1:] != segments[:-1]) + 1
    roots[boundaries] = boundaries
    roots[starts] = starts
    affected = np.isin(segments, segments[starts])
    segments[starts] = 1 + max(segments.max(), ids.max(), rows['review_track_id'].max()) + np.arange(len(starts))
    return (
        rows.with_columns(
            pl.Series('segment_id', segments[np.maximum.accumulate(roots)], dtype=rows.schema['segment_id']),
            pl.Series('split_reason', reasons, dtype=pl.String),
            pl.Series('needs_review', rows['needs_review'].to_numpy() | affected),
        )
        .sort('_pos')
        .drop('_pos')
    )
