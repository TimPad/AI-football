"""Appearance retrieval within a single match. Only return suggestions for review."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def outfit(crops):
    """Separate shirt, shorts, socks and boots. Crops are BGR with 4% below the box."""
    if crops.dtype != np.uint8 or crops.ndim != 4 or crops.shape[1:] != (128, 64, 3) or not len(crops):
        raise ValueError('Expected non-empty BGR crops of size 64 x 128')
    hsv = cv2.cvtColor(crops.reshape(-1, 64, 3), cv2.COLOR_BGR2HSV).reshape(crops.shape)
    hue, sat, val = np.moveaxis(hsv.astype(np.int32), -1, 0)
    # Hue is unstable on dark or neutral material. Retain its brightness instead.
    bins = np.where((sat < 55) | (val < 58), val // 32, 8 + ((hue + 6) % 180 // 12) * 4 + val // 64)

    def region(start, stop, edge, shoes=False):
        pixels = bins[:, start:stop, edge:-edge]
        if shoes:
            # Reduce the influence of the floor, including the space between the feet.
            borders = np.concatenate([bins[:, start:, :5], bins[:, start:, -5:]], axis=2)
            background = np.array([np.bincount(v.ravel(), minlength=68) for v in borders])
        rows = []
        for i, v in enumerate(pixels):
            counts = np.bincount(v.ravel(), minlength=68) / v.size
            if shoes:
                counts = np.maximum(0, counts - 0.7 * background[i] / borders[i].size)
            rows.append(np.sqrt(counts))
        rows = np.array(rows, np.float32)
        return unit(rows.mean(0) + np.median(rows, axis=0))

    kit = unit(np.concatenate([region(16, 54, 18), region(57, 78, 15), region(81, 103, 10)]))
    return kit, region(105, 126, 5, True)


def pool_embeddings(embeddings, indices, weights, teams):
    """Quality-weighted residuals suppress common team kit and venue colours."""
    pooled = np.zeros((len(teams), embeddings.shape[1]), np.float32)
    keep = (
        (weights > 0) & np.isfinite(weights) & np.isfinite(embeddings).all(1) & (np.linalg.norm(embeddings, axis=1) > 0)
    )
    indices, weights = indices[keep], weights[keep]
    rows = unit(embeddings[keep].astype(np.float32))
    for team in np.unique(teams):
        subset = teams[indices] == team
        if subset.any():
            rows[subset] -= rows[subset].mean(axis=0)
    np.add.at(pooled, indices, unit(rows) * np.clip(weights[:, None], 0, 1) ** 2)
    return unit(pooled)


def overlaps(a, b):
    return any(max(x, u) < min(y, v) for x, y in a['intervals'] for u, v in b['intervals'])


def raw_id(track):
    return track.get('split_from') or track['track_id']


def distance(a, b):
    return max(a['intervals'][0][0] - b['intervals'][-1][1], b['intervals'][0][0] - a['intervals'][-1][1], 0)


def gallery(chain, tracks, references, *, blocked=(), gap=60):
    """Caller supplies only trusted manual UUIDs, never previous predictions."""
    members = [tracks[i] for i in chain]
    side = members[0]['team']
    if not side or any(t['team'] != side for t in members):
        return {}
    raw = {raw_id(t) for t in members}
    block = set(blocked)
    groups = defaultdict(list)
    for i, owner in references.items():
        t = tracks[i]
        if (
            owner
            and i not in block
            and t['team'] == side
            and raw_id(t) not in raw
            and all(distance(t, u) >= gap for u in members)
        ):
            groups[owner].append(i)
    return groups


@dataclass(frozen=True)
class Match:
    owner: str
    score: float
    margin: float
    examples: tuple[int, ...]
    unanimous: bool


def rank(query, groups, lookup, similarity, *, support=3):
    """Rank by equally many distinct track exemplars per player. Scores aren't probabilities."""
    if not query or not all(i in lookup for i in query) or support < 1:
        return None
    profiles = []
    for owner, refs in groups.items():
        refs = sorted({i for i in refs if i in lookup and i not in query})
        if len(refs) < support:
            continue
        scores = similarity[np.ix_([lookup[i] for i in query], [lookup[i] for i in refs])]
        if not np.isfinite(scores).all():
            raise ValueError('Invalid affinity')
        votes = np.sort(scores, axis=1)[:, -support:].mean(1)
        examples = tuple(refs[i] for i in np.argsort(-scores.mean(0), kind='stable')[:support])
        profiles.append((owner, votes, examples))
    if len(profiles) < 2:
        return None
    profiles.sort(key=lambda v: -v[1].mean())
    owner, votes, examples = profiles[0]
    margin = float(votes.mean() - profiles[1][1].mean())
    unanimous = all((votes > v).all() for _, v, _ in profiles[1:])
    return Match(owner, float(votes.mean()), margin, examples, unanimous)


def veto(chain, tracks, owners, player, *, protected=()):
    """Fail closed on existing decisions, internal collisions and simultaneous assignments."""
    if set(chain).intersection(protected):
        return 'protected'
    if any(i in owners and owners[i] != player for i in chain):
        return 'conflict'
    if len({tracks[i]['team'] for i in chain}) != 1 or any(
        tracks[i]['role'] not in ('player', 'goalkeeper') for i in chain
    ):
        return 'team'
    if any(overlaps(tracks[i], tracks[j]) for i, j in combinations(chain, 2)):
        return 'overlap'
    if any(
        p == player and j not in chain and any(overlaps(tracks[i], tracks[j]) for i in chain if i not in owners)
        for j, p in owners.items()
    ):
        return 'overlap'
    return None


def centered_similarity(features, teams):
    residual = np.array(features, dtype=np.float32, copy=True)
    teams = np.asarray(teams)
    for team in set(teams):
        mask = teams == team
        residual[mask] -= residual[mask].mean(axis=0)
    vectors = unit(residual)
    return vectors @ vectors.T


def fuse(old, neural, hsv, kits, boots, teams):
    """Inputs must share the same source video, interval keys and row order."""
    if (
        any(v.shape != (len(teams), len(teams)) for v in (old, neural, hsv))
        or len(kits) != len(teams)
        or len(boots) != len(teams)
    ):
        raise ValueError('Mismatched appearance rows')
    return (
        0.40 * old
        + 0.32 * neural
        + 0.04 * hsv
        + 0.12 * centered_similarity(kits, teams)
        + 0.12 * centered_similarity(boots, teams)
    )


def agreement(query, examples, lookup, features):
    """Check the weakest fragment against all exemplars, before team centering."""
    a = [lookup[i] for i in query]
    b = [lookup[i] for i in examples]
    return float((features[a] @ features[b].T).mean(axis=1).min())


def screen(match, query, lookup, kits, boots, *, anchor=None):
    """Triage for video review. A partial chain must agree with its fixed player."""
    if match is None or not match.unanimous or match.score < 0.4:
        return 'weak'
    if anchor and anchor != match.owner:
        return 'conflict'
    if match.margin < (0.015 if anchor else 0.07):
        return 'ambiguous'
    if agreement(query, match.examples, lookup, kits) < 0.84 or agreement(query, match.examples, lookup, boots) < 0.60:
        return 'outfit'
    return None


def distant_neighbors(chains, tracks, lookup, affinity, *, gap=60):
    """Search unlabelled chains without silently assigning a roster identity.

    Every fragment contributes. Penalize links propped up by one similar pair.
    The returned index, affinity and reverse rank are only video review hints.
    """
    pairs = defaultdict(list)
    for (i, left), (j, right) in combinations(enumerate(chains), 2):
        if not left or not right or not all(k in lookup for k in (*left, *right)):
            continue
        if any(tracks[k]['team'] != tracks[left[0]]['team'] for k in (*left, *right)):
            continue
        if any(
            raw_id(tracks[u]) == raw_id(tracks[v]) or distance(tracks[u], tracks[v]) < gap for u in left for v in right
        ):
            continue
        cross = affinity[np.ix_([lookup[u] for u in left], [lookup[v] for v in right])]
        weakest = min(cross.max(0).min(), cross.max(1).min())
        score = float(0.65 * cross.mean() + 0.35 * weakest)
        if np.isfinite(score):
            pairs[i].append((score, j))
            pairs[j].append((score, i))
    orders = {i: [j for _, j in sorted(values, reverse=True)] for i, values in pairs.items()}
    for i, values in pairs.items():
        score, j = max(values)
        yield i, j, score, orders[j].index(i) + 1


def _zones(crops):
    hsv = cv2.cvtColor(crops.reshape(-1, 64, 3), cv2.COLOR_BGR2HSV).reshape(crops.shape)
    for start, end in ((20, 54), (51, 78)):
        hue, sat, val = np.moveaxis(hsv[:, start:end, 14:-14], -1, 0)
        yield hue.astype(int), (sat > 60) & (val > 75)


def uniform_signature(reference):
    """Two distinct, recurrent chromatic regions. A single example only opens video review."""
    peaks = []
    for hue, mask in _zones(reference):
        peak = int(np.bincount(hue[mask] // 5, minlength=36).argmax()) * 5 + 2
        support = (mask & (abs((hue - peak + 90) % 180 - 90) <= 16)).mean((1, 2))
        if np.median(support) < 0.15:
            return None
        peaks.append(peak)
    if abs((peaks[0] - peaks[1] + 90) % 180 - 90) < 40:
        return None
    return tuple(peaks)


def uniform_support(crops, signature):
    """Return one shirt and shorts coverage value per frame."""
    return np.column_stack(
        [
            (mask & (abs((hue - peak + 90) % 180 - 90) <= 16)).mean((1, 2))
            for (hue, mask), peak in zip(_zones(crops), signature, strict=True)
        ]
    )


def uniform_candidate(chain, reference, tracks, support, *, gap=60):
    """Return False on missing evidence. Never propagate a single example automatically."""
    if not chain or any(
        i not in support
        or tracks[i]['team'] != tracks[reference]['team']
        or raw_id(tracks[i]) == raw_id(tracks[reference])
        or distance(tracks[i], tracks[reference]) < gap
        for i in chain
    ):
        return False
    return all((np.median(support[i], axis=0) > [0.20, 0.10]).all() for i in chain)


@dataclass(frozen=True)
class Suggestion:
    chain: tuple[int, ...]
    free: tuple[int, ...]
    match: Match | None
    blocked: str | None


def suggest(review, owners, roster, lookup, similarity, kits, boots, *, trusted, protected=(), gap=60):
    """Propose, never write, assignments in one match.

    owners includes exclusions (None). roster maps available UUIDs to review
    sides. trusted identifies manually labelled tracks that passed seed checks.
    The caller must pass source- and interval-verified arrays and lock unresolved
    episodes. Each query is independent of every other suggested assignment.
    """
    t = {track['track_id']: track for track in review['tracks']}
    locked = set(protected)
    locked.update(i for pair in review.get('manual_group_breaks', []) for i in pair)
    auto = set()
    for history in review.get('manual_hybrid', {}).values():
        auto.update(map(int, history['auto']))
        locked.update(history.get('review', []))
    refs = {
        i: owners[i]
        for i in set(trusted) - auto
        if i in owners and owners[i] and owners[i] in roster and roster[owners[i]] == t[i]['team']
    }
    proposals = []
    for group in review.get('groups', []):
        chain = tuple(group['track_ids'])
        free = tuple(i for i in chain if i not in owners)
        if not free:
            continue
        examples = gallery(chain, t, refs, blocked=locked, gap=gap)
        best = rank(free, examples, lookup, similarity)
        reason = 'protected' if locked.intersection(chain) else 'insufficient'
        if best:
            reason = veto(chain, t, owners, best.owner, protected=locked)
            anchor = next((owners[i] for i in chain if i in owners), None)
            reason = reason or screen(best, free, lookup, kits, boots, anchor=anchor)
        proposals.append(Suggestion(chain, free, best, reason))
    # Keep both for inspection if two new chains compete for one player.
    ambiguous = set()
    for a, b in combinations([p for p in proposals if p.blocked is None], 2):
        if a.match.owner == b.match.owner and any(overlaps(t[i], t[j]) for i in a.free for j in b.free):
            ambiguous.update([a.chain, b.chain])
    return [Suggestion(p.chain, p.free, p.match, 'collision') if p.chain in ambiguous else p for p in proposals]


def continuity_alert(times, boxes, scores, *, width, height):
    """Review short colour changes and abrupt endpoint changes. Sample about 4 Hz."""
    times = np.asarray(times)
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    if (
        times.ndim != 1
        or scores.shape != times.shape
        or boxes.shape != (len(times), 4)
        or not len(times)
        or not np.isfinite(np.column_stack((times, boxes, scores))).all()
        or np.any(np.diff(times) <= 0)
        or np.any(boxes[:, 2:] <= boxes[:, :2])
    ):
        raise ValueError('Invalid sample sequence')
    interior = (boxes[:, 0] > 3) & (boxes[:, 1] > 3) & (boxes[:, 2] < width - 3) & (boxes[:, 3] < height - 3)
    bad = interior & (scores < 0.70 * np.median(scores))
    h = boxes[:, 3] - boxes[:, 1]
    if len(h) >= 4:
        for i, adjacent in [(0, h[1:5]), (-1, h[-5:-1])]:
            if bad[i] and h[i] > 1.65 * np.median(adjacent):
                return 'endpoint'
    if np.any(bad[:-2] & bad[1:-1] & bad[2:] & (times[2:] - times[:-2] < 1)):
        return 'interior'
    return None


def rare_uniform_review(chains, tracks, owners, reference, crops, *, protected=(), gap=60):
    """Queue video comparisons for a side with one trusted reference.

    The caller must validate the reference against the roster, manual history and source.
    crops(track_id) returns the aligned crop sequence or None. This separate queue
    deliberately has no automatic player transfer or numerical confidence.
    """
    locked = set(protected)
    player = owners.get(reference)
    if not player or reference in locked:
        return []
    side = tracks[reference]['team']
    if not side or any(i != reference and p and tracks[i]['team'] == side for i, p in owners.items()):
        return []
    images = crops(reference)
    if images is None or len(images) < 3:
        return []
    signature = uniform_signature(images)
    if signature is None:
        return []
    eligible = [
        tuple(chain) for chain in chains if chain and all(i not in owners and tracks[i]['team'] == side for i in chain)
    ]
    support = {}
    for i in {i for chain in eligible for i in chain} - locked:
        images = crops(i)
        if images is not None and len(images):
            support[i] = uniform_support(images, signature)
    hits = [chain for chain in eligible if uniform_candidate(chain, reference, tracks, support, gap=gap)]
    if len(hits) > 0.20 * len(eligible):
        return []
    return [chain for chain in hits if not veto(chain, tracks, owners, player, protected=locked)]


def frame_similarity(crops, examples):
    """Score sampled frames against a fixed gallery for continuity_alert."""
    kit, shoes = outfit(examples)
    result = []
    for frame in crops:
        body, boots = outfit(frame[None])
        result.append(0.78 * (body @ kit) + 0.22 * (boots @ shoes))
    return np.asarray(result)
