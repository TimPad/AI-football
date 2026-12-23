"""V27. Local chain retrieval. Neither cluster IDs nor shirt numbers are player UUIDs."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product

import cv2
import numpy as np

from .appearance_chains import outfit, overlaps, raw_id, unit


@dataclass(frozen=True)
class Evidence:
    parts: np.ndarray
    number: int | None = None
    conflict: bool = False
    colors: np.ndarray | None = None
    reads: tuple = ()


def jersey(readings):
    """Count distinct images, suppress weak and conflicting OCR, never count a detection twice."""
    frames = defaultdict(set)
    for frame, number, confidence in readings:
        if confidence >= 0.8 and 0 <= number <= 99:
            frames[frame].add(number)
    counts = Counter(next(iter(s)) for s in frames.values() if len(s) == 1)
    if not counts:
        return None, False
    (best, votes), *others = counts.most_common()
    if others and others[0][1] >= 3:
        return None, True
    return (best if votes >= 3 and votes / sum(counts.values()) >= 0.75 else None), False


def accents(images):
    """Saturated accents in chronological order. Subtract the side strips at shoe level."""
    hsv = cv2.cvtColor(images.reshape(-1, 64, 3), cv2.COLOR_BGR2HSV).reshape(images.shape)
    h, s, v = np.moveaxis(hsv, -1, 0)
    vivid = (s > 86) & (v > 60)
    masks = np.stack(
        [
            ((h < 10) | (h >= 168)) & vivid,
            (h > 28) & (h < 99) & vivid,
            (h >= 99) & (h < 137) & vivid,
            (s < 65) & (v >= 152),
            (h >= 10) & (h <= 28) & vivid,
            v < 64,
        ],
        axis=-1,
    )

    def region(y, z, edge=16):
        return masks[:, y:z, edge:-edge].mean((1, 2))

    borders = np.concatenate([masks[:, 103:125, :5], masks[:, 103:125, -5:]], axis=2)
    foot = region(103, 125, 5) - 0.75 * borders.mean((1, 2))
    return np.stack([region(18, 49), region(54, 75), region(81, 103, 10), np.maximum(foot, 0)], axis=1)


def changes_kit(series):
    """Look for a sustained change at either end, even inside a single long fragment."""
    if len(series) < 12:
        return False
    # Consecutive windows also catch a change hidden between two similar endpoints.
    base = np.median(series, axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(series, 5, axis=0)
    medians = np.median(windows, axis=-1)
    dark_loss = base[0, 5] - medians[:, 0, 5]
    bright_gain = (medians[:, 0, :5] - base[0, :5]).clip(0).sum(axis=1)
    colored_shorts = medians[:, 1, :3].max(axis=1)
    if (
        np.count_nonzero(
            (dark_loss > 0.30) & (bright_gain > 0.10) & (colored_shorts > 0.24) & (medians[:, 0, 5] < 0.24)
        )
        >= 3
    ):
        return True
    if len(series) >= 36:
        early = np.median(series[:12, 3, :3], axis=0)
        late = np.median(series[-12:, 3, :3], axis=0)
        # Bright shoes disappearing into occlusion are not sufficient. Require a second colour,
        # or a stable span of weak colour surrounded by contrasting frames.
        middle = np.quantile(series[:, 3, :3], 0.75, axis=0)
        if np.any(
            (np.abs(early - late) > 0.075)
            & (np.minimum(early, late) < 0.06)
            & ((middle < 0.07) | ((np.minimum(early, late) > 0.025) & (np.maximum(early, late) > 0.14)))
        ):
            return True
    for edge in (medians[0], medians[-1]):
        if np.linalg.norm(edge[:2] - base[:2]) > 0.85 and np.abs(edge[0, :3] - base[0, :3]).max() > 0.33:
            return True
    return False


def describe(images, quality, readings=()):
    """One vote per fragment. Suppress truncated frames while keeping a short fragment visible."""
    q = np.asarray(quality)
    if len(images) != len(q) or not len(q) or not np.isfinite(q).all():
        raise ValueError('Missing or invalid frame quality')
    keep = q >= min(0.5, np.median(q))
    kit, shoes = outfit(images[keep])
    return Evidence(unit(np.vstack([*np.split(kit, 3), shoes])), *jersey(readings), accents(images), tuple(readings))


def same_box_seam(left, right):
    """Permit only brief duplicate detections of the same subject inside an already joined chain."""
    common, a, b = np.intersect1d(left[:, 0], right[:, 0], return_indices=True)
    if not len(common) or len(common) > 3 or common[-1] - common[0] > 0.14:
        return False
    l, r = left[a, 1:], right[b, 1:]
    area = lambda d: d[:, 0] * d[:, 1]
    cross = area(np.maximum(0, np.minimum(l[:, 2:], r[:, 2:]) - np.maximum(l[:, :2], r[:, :2])))
    union = area(l[:, 2:] - l[:, :2]) + area(r[:, 2:] - r[:, :2]) - cross
    return bool(np.all((union > 0) & (cross >= 0.48 * union)))


def visible_lineup(ids, tracks, owners, boxes):
    """Observed concurrent profiles per frame. Substitutes at the touchline may also be visible."""
    side = tracks[ids[0]]['team']
    times = np.unique(np.concatenate([boxes[i][:, 0] for i in ids]))
    lineups = defaultdict(set)
    for i, owner in owners.items():
        if not owner or tracks[i]['team'] != side or not any(overlaps(tracks[i], tracks[j]) for j in ids):
            continue
        for ts in np.intersect1d(times, boxes[i][:, 0]):
            lineups[ts].add(owner)
    return max(map(len, lineups.values()), default=0), sum(len(v) >= 5 for v in lineups.values())


def chain_number(ids, features):
    digits = {features[i].number for i in ids if features[i].number is not None}
    aggregate, conflict = jersey(((i, frame), digit, score) for i in ids for frame, digit, score in features[i].reads)
    if aggregate is not None:
        digits.add(aggregate)
    invalid = conflict or len(digits) > 1 or any(features[i].conflict for i in ids)
    return (None if invalid else next(iter(digits), None)), invalid


def block_reason(ids, tracks, owners, protected, features, boxes):
    if set(ids).intersection(owners) or set(ids).intersection(protected):
        return 'prior_decision'
    if (
        any(tracks[i]['role'] not in ('player', 'goalkeeper') for i in ids)
        or len({tracks[i]['team'] for i in ids}) != 1
    ):
        return 'side'
    if any(i not in features or i not in boxes or not len(boxes[i]) for i in ids):
        return 'missing'
    if chain_number(ids, features)[1]:
        return 'number_conflict'
    for i, j in combinations(ids, 2):
        if overlaps(tracks[i], tracks[j]):
            duration = sum(
                max(0, min(b, d) - max(a, c)) for a, b in tracks[i]['intervals'] for c, d in tracks[j]['intervals']
            )
            if duration > 0.15 or not same_box_seam(boxes[i], boxes[j]):
                return 'collision'
    samples = [features[i].colors for i in ids if features[i].colors is not None]
    if samples and (changes_kit(np.concatenate(samples)) or any(changes_kit(z) for z in samples)):
        return 'kit_change'
    return None


class Similarity:
    """Combine the V23 bank with fresh, body-region-specific colour evidence."""

    def __init__(self, features, lookup, matrix):
        self.features = features
        self.lookup = lookup
        self.matrix = matrix
        if matrix.shape != (len(lookup), len(lookup)) or not np.isfinite(matrix).all():
            raise ValueError('Invalid V23 bank')

    def pair(self, i, j):
        a, b = self.features[i], self.features[j]
        if a.number is not None and b.number is not None and a.number != b.number:
            return -1.0
        scores = (a.parts * b.parts).sum(axis=1)
        clothes = float(scores @ [0.24, 0.26, 0.18, 0.32])
        if i not in self.lookup or j not in self.lookup:
            return 0.62 * clothes
        old = self.matrix[self.lookup[i], self.lookup[j]]
        return float(0.70 * old + 0.30 * clothes)

    def compare(self, first, second):
        sims = np.array([[self.pair(i, j) for j in second] for i in first])
        bonus = 0.0
        if all(self.features[i].colors is not None for i in [*first, *second]):

            def boots(ids):
                samples = np.concatenate([self.features[i].colors[:, 3, :3] for i in ids])
                return np.quantile(samples, 0.75, axis=0)

            a, b = boots(first), boots(second)
            if a.max() > 0.05 and b.max() > 0.05 and a.argmax() != b.argmax():
                return -1.0, -1.0
            if min(a.max(), b.max()) > 0.04 and a.argmax() == b.argmax():
                bonus = 0.06
            if max(a.max(), b.max()) > 0.055 and min(a.max(), b.max()) < 0.028:
                bonus = -0.16
        return float(sims.mean()) + bonus, float(min(sims.max(0).min(), sims.max(1).min()))


def candidates(ids, tracks, owners, roster, manual, metric):
    """Roster contains eligible UUIDs for this side only. A blocked winner must not promote a runner-up."""
    number, conflict = chain_number(ids, metric.features)
    if conflict:
        return []
    raw = {raw_id(tracks[i]) for i in ids}
    groups = defaultdict(dict)
    for j in sorted(manual):
        pid = owners.get(j)
        source = raw_id(tracks[j])
        if (
            pid
            and pid in roster
            and source not in raw
            and j in metric.features
            and tracks[j]['team'] == tracks[ids[0]]['team']
        ):
            groups[pid].setdefault(source, j)
    profiles = []
    for pid, examples in groups.items():
        refs = list(examples.values())
        shirt = roster[pid].get('shirt_number')
        if not str(shirt).isdigit():
            shirt, _ = chain_number(refs, metric.features)
        else:
            shirt = int(shirt)
        conflict = number is not None and shirt is not None and number != shirt
        uniform = number is not None and shirt == number
        values = np.array([[metric.pair(i, j) for j in refs] for i in ids])
        scores = np.sort(values, axis=1)[:, -3:].mean(1)
        blocked = any(o == pid and any(overlaps(tracks[j], tracks[i]) for i in ids) for j, o in owners.items())
        profiles.append(
            dict(
                player=pid,
                score=float(scores.mean()) + (0.055 if uniform else 0),
                weakest=float(scores.min()),
                samples=len(refs),
                strong_views=len({raw_id(tracks[i]) for i, v in zip(ids, scores, strict=True) if v >= 0.76}),
                keeper=all(tracks[i]['role'] == 'goalkeeper' for i in ids),
                best=[refs[k] for k in np.argsort(-values.mean(0))[:3]],
                collision=blocked,
                number_conflict=conflict,
            )
        )
    profiles.sort(key=lambda z: (-z['score'], z['player']))
    return profiles


def identify(profiles):
    if not profiles:
        return None, 'no_reference'
    top = profiles[0]
    if top['number_conflict']:
        return None, 'number_conflict'
    if top['collision']:
        return None, 'simultaneous'
    # With one exemplar, only offer a visual check. Never auto-enrol from a previous suggestion.
    if (
        len(profiles) == 1
        and top['keeper']
        and top['strong_views'] >= 2
        and top['score'] >= 0.56
        and top['weakest'] >= 0.22
    ):
        return top['player'], 'review_keeper'
    if top['score'] < (0.63 if top['samples'] >= 3 else 0.67) or top['weakest'] < 0.44:
        return None, 'weak'
    if len(profiles) > 1 and top['score'] - profiles[1]['score'] < 0.11:
        return None, 'tie'
    return top['player'], 'review'


def cluster(chains, tracks, metric, *, floor=0.38, threshold=0.54, weakest=0.24):
    """Agglomeration without transitive bridges. Recheck all opponents, times and weak fragments."""
    pairs = {}
    for a, b in combinations(sorted(chains), 2):
        left, right = chains[a], chains[b]
        if tracks[left[0]]['team'] != tracks[right[0]]['team']:
            continue
        if any(overlaps(tracks[i], tracks[j]) for i, j in product(left, right)):
            continue
        if chain_number(left + right, metric.features)[1]:
            continue
        score, low = metric.compare(left, right)
        if score >= floor and low >= weakest:
            pairs[a, b] = score
    sets = {k: {k} for k in chains}
    for (a, b), score in sorted(pairs.items(), key=lambda z: (-z[1], z[0])):
        if score < threshold:
            break
        if b in sets[a]:
            continue
        cross = [pairs.get(tuple(sorted((i, j)))) for i, j in product(sets[a], sets[b])]
        if None in cross or np.mean(cross) < threshold:
            continue
        group = sets[a] | sets[b]
        for k in group:
            sets[k] = group
    return sorted({tuple(sorted(v)) for v in sets.values()})
