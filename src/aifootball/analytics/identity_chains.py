"""Plan identity transfers without writing review data.

Each invocation covers one match. Times are half-open, in seconds. Boxes contain
[t, x1, y1, x2, y2] in video pixels. Identifiers of players come only from the
caller's roster-backed assignments. A transfer is a proposal for a child draft,
never permission to modify a manual assignment in the source.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np


@dataclass(frozen=True)
class Transfer:
    anchor: int
    target: int
    owner: str
    start: float
    end: float
    reason: str
    # In a derived draft only, quarantine the intersection with this sibling.
    displaced: int | None = None
    simultaneous: int = 0


def _iou(a, b):
    common = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(axis=-1)
    areas = (a[..., 2:] - a[..., :2]).prod(axis=-1) + (b[..., 2:] - b[..., :2]).prod(axis=-1)
    return common / np.maximum(areas - common, 1e-6)


def _shared(a, b):
    _, left, right = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
    return _iou(a[left, 1:], b[right, 1:])


def _intersection(left, right):
    return [(max(a, c), min(b, d)) for a, b in left for c, d in right if max(a, c) < min(b, d)]


def _near_duplicate(a, b, common):
    # A cropped torso and full body can have a modest IoU. Allow these only
    # with several shared timestamps and consistent centers at body scale.
    if np.median(common) >= 0.5:
        return True
    if len(common) < 3 or np.median(common) < 0.15:
        return False
    _, u, v = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
    offsets = (a[u, 1:3] + a[u, 3:]) - (b[v, 1:3] + b[v, 3:])
    height = a[u, 4] - a[u, 2] + b[v, 4] - b[v, 2]
    return bool((np.linalg.norm(offsets, axis=1) <= 0.3 * height).all())


def _clear_path(frames):
    if len(frames) < 4 or not np.isfinite(frames).all():
        return False
    sizes = frames[:, 3:] - frames[:, 1:3]
    if np.min(sizes) < 2:
        return False
    centers = frames[:, 1:3] + sizes / 2
    dt = np.diff(frames[:, 0])
    shift = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    limit = (0.45 + dt * 4) * np.maximum(sizes[1:, 1], sizes[:-1, 1])
    return bool((dt > 0).all() and dt.max() <= 0.5 and (shift <= limit).all())


def _neighbors(a, b):
    if a[-1, 0] >= b[0, 0] or b[0, 0] - a[-1, 0] > 0.20:
        return False
    return bool(_iou(a[-1, 1:], b[0, 1:]) >= 0.30)


def propose_extensions(tracks, boxes, owners, joins, parents, *, protected=(), breaks=()):
    """Extend the outside ends of confirmed joins within a split parent.

    'parents' maps new parts to the immediate parent before machine splitting.
    A raw tracker ID is insufficient because it can cross a manual cut.
    The caller must validate proposed links on the video before saving them.
    """
    locked = set(protected) | {i for pair in breaks for i in pair}
    joins = [tuple(pair) for pair in joins]
    used = {i for pair in joins for i in pair}
    siblings = defaultdict(list)
    for i, p in parents.items():
        if i in tracks:
            siblings[p].append(i)
    choices = defaultdict(list)
    for left, right in joins:
        if left in locked or right in locked or tracks[left]['team'] != tracks[right]['team']:
            continue
        for anchor, forward in ((left, False), (right, True)):
            if anchor not in parents or anchor not in boxes:
                continue
            for other in siblings[parents[anchor]]:
                if other in locked or other in used or other in owners or other not in boxes:
                    continue
                a, b = (anchor, other) if forward else (other, anchor)
                if tracks[other]['role'] != tracks[anchor]['role'] or tracks[other]['team'] != tracks[anchor]['team']:
                    continue
                if tracks[a].get('split_from', a) != tracks[b].get('split_from', b):
                    continue
                if tracks[a]['intervals'][-1][1] != tracks[b]['intervals'][0][0]:
                    continue
                if _clear_path(boxes[other]) and _neighbors(boxes[a], boxes[b]):
                    choices[other].append((a, b))
    return sorted(v[0] for v in choices.values() if len(v) == 1)


def assemble(groups, links, tracks, owners, *, protected=(), breaks=()):
    """Keep existing edges, reject forks, cycles, overlaps and conflicting components."""
    blocked = set(protected) | {i for pair in breaks for i in pair}
    result = [tuple(v) for v in groups]
    membership = {i: group for group in result for i in group}
    if sum(map(len, result)) != len(membership):
        raise ValueError('Track in multiple groups')
    proposed = set(map(tuple, links))
    starts = defaultdict(set)
    ends = defaultdict(set)
    for a, b in proposed:
        starts[a].add(b)
        ends[b].add(a)
    for a, b in sorted(proposed):
        if len(starts[a]) != 1 or len(ends[b]) != 1:
            continue
        left = membership.get(a, (a,))
        right = membership.get(b, (b,))
        if left == right or left[-1] != a or right[0] != b:
            continue
        chain = left + right
        if blocked.intersection(chain) or not set(chain) <= tracks.keys():
            continue
        if len({tracks[i]['team'] for i in chain}) != 1 or tracks[a]['team'] not in ('A', 'B'):
            continue
        if len({tracks[i]['role'] for i in chain}) != 1 or tracks[a]['role'] not in ('player', 'goalkeeper'):
            continue
        labels = {owners[i] for i in chain if i in owners}
        if len(labels) > 1 or None in labels:
            continue
        if max(tracks[i]['intervals'][-1][1] for i in left) > min(tracks[j]['intervals'][0][0] for j in right):
            continue
        for old in (left, right):
            if len(old) > 1:
                result.remove(old)
        result.append(chain)
        membership.update(dict.fromkeys(chain, chain))
    return result


def plan_transfers(tracks, boxes, owners, groups, joins, parents, *, protected=(), automatic=(), breaks=(), costs=None):
    """Propagate from a single known UUID per chain, never from an inferred label.

    Allow corrections only on machine-inherited siblings of a reviewed anchor.
    A short duplicate on an unreviewed link can only trim the free side. Weak
    links, mixed groups, branches and ambiguous collisions are held for review.
    """
    locked = set(protected) | {i for pair in breaks for i in pair}
    auto = set(automatic)
    confirmed = set(map(tuple, joins))
    endpoints = {i for p in confirmed for i in p}
    costs = costs or {}
    busy = defaultdict(list)
    for i, p in owners.items():
        if p:
            busy[p].append(i)
    candidates = []
    for group in groups:
        if locked.intersection(group) or not set(group) <= boxes.keys():
            continue
        if len({tracks[i]['team'] for i in group}) != 1 or tracks[group[0]]['team'] not in ('A', 'B'):
            continue
        if len({tracks[i]['role'] for i in group}) != 1 or tracks[group[0]]['role'] not in ('player', 'goalkeeper'):
            continue
        people = {owners[i] for i in group if i in owners}
        if len(people) != 1 or None in people:
            continue
        owner = next(iter(people))
        seeds = [i for i in group if i in owners and i not in auto]
        if not seeds:
            continue
        for i in group:
            if i in owners or not _clear_path(boxes[i]):
                continue
            spans = tracks[i]['intervals']
            if len(spans) != 1:
                continue
            ((lo, hi),) = spans
            valid = []
            for j in seeds:
                first, last = sorted((group.index(j), group.index(i)))
                edges = list(pairwise(group[first : last + 1]))
                if len(edges) > 3:
                    continue
                if any(k in owners and k in auto and k not in endpoints for k in group[first : last + 1]):
                    continue
                reviewed = all(edge in confirmed for edge in edges)
                if not reviewed:
                    if any(
                        (l, r) not in confirmed
                        and (
                            costs.get((l, r), float('inf')) > 4.5
                            or not -0.5 <= boxes[r][0, 0] - boxes[l][-1, 0] <= 1.25
                        )
                        for l, r in edges
                    ):
                        continue
                    if any(k not in owners and k != i for k in group[first : last + 1]):
                        continue
                valid.append((not reviewed, len(edges), j))
            if not valid:
                continue
            weak, _, anchor = min(valid)
            hits = [j for j in busy[owner] if _intersection(spans, tracks[j]['intervals'])]
            if not hits:
                candidates.append(Transfer(anchor, i, owner, lo, hi, 'link' if weak else 'confirmed'))
                continue
            if len(hits) != 1 or hits[0] not in boxes:
                continue
            other = hits[0]
            common = _shared(boxes[i], boxes[other])
            occupied = [(a, b) for a, b in tracks[other]['intervals'] if max(a, lo) < min(b, hi)]
            if not len(common) or len(occupied) != 1:
                continue
            ((a, b),) = occupied
            if not weak:
                if other in locked | endpoints | auto or other not in parents or parents.get(anchor) != parents[other]:
                    continue
                if tracks[other].get('split_from', other) != tracks[anchor].get('split_from', anchor):
                    continue
                if tracks[other]['team'] != tracks[i]['team'] or tracks[other]['role'] != tracks[i]['role']:
                    continue
                if len(common) < 2 or np.median(common) > 0.25 or hi - lo > 2:
                    continue
                candidates.append(Transfer(anchor, i, owner, lo, hi, 'priority', other, len(common)))
            elif other == anchor and min(b, hi) - max(a, lo) <= 0.5 and _near_duplicate(boxes[i], boxes[other], common):
                if lo < a < hi <= b:
                    hi = a
                elif a <= lo < b < hi:
                    lo = b
                else:
                    continue
                if np.count_nonzero((boxes[i][:, 0] >= lo) & (boxes[i][:, 0] < hi)) >= 4:
                    candidates.append(Transfer(anchor, i, owner, lo, hi, 'trim', None, len(common)))
    return sorted(
        [
            p
            for p in candidates
            if not any(
                p is not z
                and (
                    p.target == z.target
                    or p.owner == z.owner
                    and max(p.start, z.start) < min(p.end, z.end)
                    or p.displaced is not None
                    and p.displaced == z.displaced
                )
                for z in candidates
            )
        ],
        key=lambda p: p.target,
    )


def kit_profile(crops):
    """Mean HSV histograms in four vertical bands of tightly cropped players.

    Expect ordered BGR player crops, without drawing overlays. Only use this
    cue for finding candidates within one match, never to assign a UUID.
    """
    import cv2

    values = []
    for image in crops:
        if image.size == 0:
            continue
        hue, sat, val = cv2.split(cv2.cvtColor(cv2.resize(image, (20, 80)), cv2.COLOR_BGR2HSV))
        bins = np.select(
            [
                val < 28,
                (sat < 56) & (val > 130),
                sat < 60,
                (hue < 9) | (hue >= 166),
                hue < 23,
                hue < 40,
                hue < 96,
                hue < 133,
            ],
            [0, 1, 0, 2, 3, 4, 5, 6],
            default=7,
        )
        values.append(
            [
                np.bincount(bins[a:b].ravel(), minlength=8) / bins[a:b].size
                for a, b in ((0, 13), (13, 37), (37, 57), (57, 80))
            ]
        )
    if len(values) < 4:
        return None
    return np.mean(values, axis=0)


def distinctive_links(tracks, groups, joins, owners, profiles):
    """Return reciprocal matches of anonymous chains with two unusual kit cues.

    For a single match, compare each confirmed pair to the median kit for its
    side. Ignore black and colors common to the floor. Require two distinct
    body regions, a margin over the runner-up and a unique best match in
    both directions. The output still has to pass assemble and video review.
    """
    pool = defaultdict(list)
    confirmed = set(map(tuple, joins))
    for group in groups:
        if any(i in owners for i in group):
            continue
        pairs = [(a, b) for a, b in pairwise(group) if (a, b) in confirmed]
        if len(pairs) != 1:
            continue
        a, b = pairs[0]
        if profiles.get(a) is None or profiles.get(b) is None:
            continue
        pool[tracks[a]['team'], tracks[a]['role']].append((group, (profiles[a] + profiles[b]) / 2))
    links = []
    for batch in pool.values():
        if len(batch) < 4:
            continue
        data = np.stack([f for _, f in batch])
        rare = np.maximum(0, data - np.median(data, axis=0))
        rare[:, :, [0, 3, 4]] = 0
        best = {}
        for i, v in enumerate(rare):
            support = np.minimum(v, rare)
            scores = support.sum((1, 2))
            scores[i] = -1
            j, k = np.argsort(scores)[-2:][::-1]
            if scores[j] >= 0.5 and scores[j] - scores[k] >= 0.15 and (support[j].sum(1) >= 0.1).sum() >= 2:
                best[i] = int(j)
        for i, j in best.items():
            if j <= i or best.get(j) != i:
                continue
            left, right = sorted((batch[i][0], batch[j][0]), key=lambda row: tracks[row[0]]['intervals'][0][0])
            if tracks[left[-1]]['intervals'][-1][1] <= tracks[right[0]]['intervals'][0][0]:
                links.append((left[-1], right[0]))
    return sorted(links)


@dataclass(frozen=True)
class ChainPlan:
    chains: tuple[tuple[int, ...], ...]
    links: tuple[tuple[int, int], ...]
    bridges: tuple[tuple[int, int], ...]
    transfers: tuple[Transfer, ...]


def plan_identity_chains(review, boxes, owners, parents, profiles, *, protected=()):
    """Build a review-only plan from one match snapshot.

    owners includes exclusions (None). parents is the immediate machine split
    lineage, not split_from. protected must include unresolved review episodes
    and other immutable fragments. The caller verifies the roster and revision
    before applying a plan. The method does not modify the input snapshot.
    """
    t = {item['track_id']: item for item in review['tracks']}
    groups = [tuple(row['track_ids']) for row in review.get('groups', [])]
    joins = list(map(tuple, review.get('manual_group_joins', [])))
    existing = {edge for group in groups for edge in pairwise(group)}
    if not set(joins) <= existing:
        raise ValueError('Missing confirmed edge')
    lock = set(protected) | {row['track_id'] for row in review.get('manual_teams', [])}
    auto = set()
    for history in review.get('manual_hybrid', {}).values():
        auto.update(map(int, history['auto']))
        lock.update(history.get('review', []))
        lock.update(i for examples in history['examples'].values() for i in examples)
    lock.update(i for i in t if i not in boxes or i in owners and not owners[i])
    checks = dict(protected=lock, breaks=review.get('manual_group_breaks', []))
    candidates = propose_extensions(t, boxes, owners, joins, parents, **checks)
    membership = {i: group for group in groups for i in group}
    pair_at = {i: pair for pair in joins for i in pair}
    screened = []
    for edge in candidates:
        anchor, tip = edge if edge[0] in pair_at else edge[::-1]
        previous = membership.get(tip)
        if previous:
            # Extending a pair also imports the old automatic group's far end.
            # Do not silently include an opponent or a simultaneous free track.
            end = previous[-1] if tip == previous[0] else previous[0]
            refs = pair_at[anchor]
            if any(profiles.get(i) is None for i in (end, *refs)):
                continue
            if min(np.abs(profiles[end][1] - profiles[i][1]).sum() / 2 for i in refs) > 0.55:
                continue
            if not set(previous).intersection(owners) and any(
                t[i]['intervals'][-1][1] > t[j]['intervals'][0][0] for i, j in pairwise(previous)
            ):
                continue
        screened.append(edge)
    extended = assemble(groups, screened, t, owners, **checks)
    rare = distinctive_links(t, extended, joins, owners, profiles)
    final = assemble(extended, rare, t, owners, **checks)
    added = {e for group in final for e in pairwise(group)} - existing
    costs = {
        (link['from'], link['to']): link['cost'] for row in review.get('groups', []) for link in row.get('links', [])
    }
    costs.update({edge: 0.0 for edge in added if edge not in rare})
    moves = plan_transfers(t, boxes, owners, final, joins, parents, automatic=auto, costs=costs, **checks)
    return ChainPlan(
        tuple(group for group in final if group not in groups),
        tuple(sorted(added)),
        tuple(sorted(set(rare) & added)),
        tuple(moves),
    )
