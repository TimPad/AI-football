"""CSRT-first continuation proposals. Inputs are scoped to a single match."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np

from aifootball.analytics.appearance_chains import outfit, overlaps, raw_id, veto
from aifootball.analytics.motion_links import mutual, score


@dataclass(frozen=True)
class Support:
    distance: float | None
    kit: float
    boots: float
    stability: float

    def reject(self, radius=1.0):
        """Secondary evidence only. A failed tracker never counts as a zero error."""
        if self.distance is None or not 0 <= self.distance <= radius:
            return 'distance'
        if not (self.kit >= 0.8 and self.boots >= 0.5):
            return 'outfit'
        if not self.stability >= 0.7:
            return 'change'
        return None


def boundary_support(measurement, left, right):
    """Use ordered V23 gallery crops, not the whole-track average, to check a gap."""
    distances = [measurement[direction][1] for direction in ('fwd', 'rev')]
    distance = min((d for d in distances if d is not None and isfinite(d) and d >= 0), default=None)
    if left is None or right is None or min(len(left), len(right)) < 3:
        return Support(distance, 0, 0, 0)

    def edges(frames):
        # The three kit blocks in outfit() have equal norm. Compare the shirt separately.
        first, last = outfit(frames[:3]), outfit(frames[-3:])
        a, b = np.split(first[0], 3)[0], np.split(last[0], 3)[0]
        return first, last, float(3 * (a @ b))

    _, (a, u), s = edges(left)
    (b, v), _, t = edges(right)
    return Support(distance, float(a @ b), float(u @ v), min(s, t))


def candidates(rows, cutoff):
    """Score all alternatives before filtering known identities or reserving CSRT winners."""
    if len({r['g'] for r in rows}) > 1 or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Expected unique pairs in a single match')

    def winners(*methods):
        values = score(rows, methods)
        mask = mutual(rows, values) & (values >= cutoff)
        return {r['key'] for r, keep in zip(rows, mask, strict=True) if keep}

    primary = winners('CSRT')
    secondary = winners('IMM') - primary
    # Incoming and outgoing slots are distinct. A -> B -> C is a valid chain.
    occupied = {(k, r[k]) for r in rows if r['key'] in primary for k in ('a', 'b')}
    rivals = {r['key'] for r in rows if r['key'] in secondary and any((k, r[k]) in occupied for k in ('a', 'b'))}
    return primary, winners('IMM', 'CSRT'), secondary - rivals, rivals


def chain_conflicts(rows, review, owners, protected, *, duplicate=None):
    """Veto an ambiguous component as a whole, before filtering individual weak links."""
    tracks = {t['track_id']: t for t in review['tracks']}
    groups = {i: gr['track_ids'] for gr in review['groups'] for i in gr['track_ids']}
    blocked = set(protected) | {i for i, owner in owners.items() if not owner}
    blocked.update(i for pair in review.get('manual_group_breaks', ()) for i in pair)
    owners = {i: p for i, p in owners.items() if p}
    graph = defaultdict(set)
    edge_keys = defaultdict(set)
    for row in rows:
        a, b = row['a'], row['b']
        graph[a].add(b)
        graph[b].add(a)
        edge_keys[a].add(row['key'])
        for i in (a, b):
            for member in groups.get(i, ()):
                graph[i].add(member)
                graph[member].add(i)

    conflicts = {}
    assigned = defaultdict(list)
    unseen = set(graph)
    while unseen:
        todo = [unseen.pop()]
        chain = set()
        while todo:
            i = todo.pop()
            chain.add(i)
            todo.extend(graph[i] & unseen)
            unseen.difference_update(graph[i])
        keys = set().union(*(edge_keys[i] for i in chain))
        ids = {owners[i] for i in chain if owners.get(i)}
        player = next(iter(ids), None)
        if len(ids) > 1:
            reason = 'conflict'
        elif len({raw_id(tracks[i]) for i in chain}) != len(chain):
            reason = 'split'
        elif len({tracks[i]['role'] for i in chain}) > 1:
            reason = 'role'
        else:
            reason = veto(chain, tracks, owners, player, protected=blocked)
            # Only anonymous, already grouped tracks can share duplicate detections.
            # Never excuse a new overlap between groups or a collision with an owner.
            if reason == 'overlap' and not ids and duplicate is not None:
                collisions = [(i, j) for i, j in combinations(sorted(chain), 2) if overlaps(tracks[i], tracks[j])]
                if collisions and all(j in groups.get(i, ()) and duplicate(i, j) for i, j in collisions):
                    reason = None
        if reason:
            conflicts.update(dict.fromkeys(keys, reason))
        elif player:
            assigned[player].append((keys, chain - owners.keys()))

    for components in assigned.values():
        for (ka, a), (kb, b) in combinations(components, 2):
            if any(overlaps(tracks[i], tracks[j]) for i in a for j in b):
                conflicts.update(dict.fromkeys(ka | kb, 'overlap'))
    return conflicts


def cascade(rows, snapshot, support, cutoff):
    """Return read-only proposals plus diagnostic variants. Never reassign a known track."""
    primary, joint, extra, rivals = candidates(rows, cutoff)
    eligible = {r['key'] for r in rows if r['label'] in ('anchor', 'free')}
    selected = (primary | extra) & eligible
    conflicts = chain_conflicts(
        [r for r in rows if r['key'] in selected],
        snapshot['run']['tracks'],
        {int(i): a['player_id'] for i, a in snapshot['ass'].items()},
        snapshot['protected'],
    )
    # Preserve the CSRT reference. Only new edges may extend conflict-free chains.
    held = {k: 'rival' for k in rivals}
    held.update({k: reason for k, reason in conflicts.items() if k in extra})
    verified = set()
    tight = set()
    for r in rows:
        k = r['key']
        if k not in extra or k in held:
            continue
        evidence = support(r)
        reason = evidence.reject()
        if reason:
            held[k] = reason
        else:
            verified.add(k)
            if not evidence.reject(0.5):
                tight.add(k)
    variants = dict(
        csrt=primary,
        mean=joint,
        union=primary | extra | rivals,
        cascade=primary | (extra - conflicts.keys()),
        tight=primary | tight,
        guarded=primary | verified,
    )
    controls = {r['key'] for r in rows if r['label'] in ('yes', 'no')}
    return (
        {name: keys & eligible for name, keys in variants.items()},
        {name: keys & controls for name, keys in variants.items()},
        {k: reason for k, reason in held.items() if k in eligible},
    )
