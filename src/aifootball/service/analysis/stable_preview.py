"""V29. Compare confirmed examples with two scales of unlabelled track neighbourhoods."""

from collections import defaultdict

import numpy as np

from .chain_preview import ChainMatcher, _duration
from .hybrid import MARGIN, THRESHOLD, clashes


def clipped_fraction(boxes, width, height, border=3):
    """Fraction of visible detections at a frame boundary. Missing detections supply no evidence."""
    if width <= 2 * border or height <= 2 * border:
        raise ValueError('Invalid video dimensions')
    result = {}
    for i, series in boxes.items():
        if not len(series):
            continue
        coords = np.asarray(series)[:, 1:5]
        x, y, r, u = coords.T
        clean = (x > border) & (r < width - border) & (y > border) & (u < height - border) & (r > x) & (u > y)
        result[i] = 1 - float(clean.mean())
    return result


def diffusion(similarity, quality, k, steps):
    """Compare distributions over nearby tracks after short walks, with a restart at every step."""
    weights = similarity.copy()
    np.fill_diagonal(weights, 0)
    weights[:, quality == 0] = 0
    best = np.argsort(-weights, axis=1, kind='stable')[:, :k]
    walk = np.zeros_like(weights)
    np.put_along_axis(walk, best, np.take_along_axis(weights, best, axis=1) ** 5, axis=1)
    walk *= quality[None, :]
    walk /= walk.sum(axis=1, keepdims=True).clip(min=1e-10)
    hits = walk
    for _ in range(steps - 1):
        hits = 0.2 * walk + 0.8 * (walk @ hits)
    unit = hits / np.linalg.norm(hits, axis=1, keepdims=True).clip(min=1e-10)
    return unit @ unit.T


def pair_support(matrix, refs):
    """Strongest two out of three. No privileged position for the first example."""
    values = matrix[:, refs]
    return (values.sum(2) - values.min(2)) / 2


class StableMatcher(ChainMatcher):
    def __init__(self, tracks, bank, space, clipped, *, protected=()):
        super().__init__(tracks, bank, space, protected=protected)
        self.start = np.array([tracks[i]['intervals'][0][0] for i in self.ids])
        self.end = np.array([tracks[i]['intervals'][-1][-1] for i in self.ids])
        self.cut = np.array([clipped.get(i, 1.0) for i in self.ids])
        if not np.all((self.cut >= 0) & (self.cut <= 1)):
            raise ValueError('Invalid clipped fraction')
        self.visible = np.array([_duration(tracks[i]) for i in self.ids]) * (1 - self.cut)
        quality = np.array([1.0 if i in self.clean else 0.4 if self.check[i] == 'sparse' else 0.0 for i in self.ids])
        quality[self.cut > 0.85] = 0.0
        # Prefer representatives supported throughout the match, not only near one anchor.
        density = (self.affinity**4) @ (np.minimum(1.0, self.visible / 8) * (quality > 0))
        self.centrality = density / max(1e-10, density.max(initial=0.0))
        self.local = diffusion(self.affinity, quality, 12, 2)
        self.wide = diffusion(self.affinity, quality, 50, 3)
        # Compare with geometry in the original frames, not just interval intersections.
        pairs = [(self.pos[i], self.pos[j]) for i, j in space.separate if i in self.pos and j in self.pos]
        self.separated = np.asarray(pairs + [(j, i) for i, j in pairs], dtype=int).reshape(-1, 2).T
        peers = self.affinity.copy()
        np.fill_diagonal(peers, 0)
        peers[:, [i not in self.clean or i in self.twins for i in self.ids]] = 0
        self.peers = np.argsort(-peers, axis=1, kind='stable')[:, :12]
        self.has_peers = (peers > 0).sum(axis=1) >= 12

    def suggest(self, anchors):
        """For a short reference require both proposed views to independently agree."""
        proposals = super().suggest(anchors)
        checked = {}
        for owner, ids in proposals.items():
            ref, u, v = (self.pos[i] for i in ids)
            if self.visible[ref] >= 5 or self.affinity[u, v] >= 0.90:
                checked[owner] = ids
        return checked

    def _pair_bonus(self, left, right):
        return 0.10 * (self.centrality[left] + self.centrality[right])

    def _candidate_mask(self, ref, eligible):
        # A brief view is only a useful additional example near the verified observation.
        return eligible & (self.cut < 0.60) & ((self.visible >= 5) | (abs(self.start - self.start[ref]) < 90))

    def _consensus(self, refs):
        direct = pair_support(self.affinity, refs)
        local = pair_support(self.local, refs)
        wide = pair_support(self.wide, refs)
        combined = (direct + local + 2 * wide) / 4
        winner = combined.argmax(1)
        best = combined.max(1)
        gap = best - np.partition(combined, -2, axis=1)[:, -2]
        agree = (direct.argmax(1) == winner) & (wide.argmax(1) == winner) & (local.argmax(1) == winner)
        # Sparse profiles and brief runs of appearances are poor evidence outside the observed shift.
        support = np.bincount(winner[(gap > MARGIN) & (self.visible >= 6)], minlength=len(refs))
        compact = (support < 12) | ((np.ptp(self.start[refs], axis=1) < 300) & (support < 24))
        outside = (self.end < self.start[refs].min(1)[winner] - 60) | (self.start > self.end[refs].max(1)[winner] + 60)
        sparse = np.array([self.check[i] == 'sparse' for i in self.ids])
        defer = (
            (self.cut > 0.85)
            | ((self.cut > 0.5) & (self.visible < 4))
            | (outside & (((self.visible < 6) & compact[winner]) | (sparse & (self.visible < 1))))
        )
        # Lower absolute support is acceptable only for a clear, corroborated lead.
        confident = (
            ((best >= THRESHOLD) & (gap >= 0.25))
            | ((best > 0.5) & (gap > MARGIN) & (self.visible > 4))
            | ((best > 0.55) & (gap > 0.35))
            | ((best > 0.40) & (gap > 0.30) & (local.max(1) - np.partition(local, -2, axis=1)[:, -2] > 0.18))
        )
        # Each peer independently compares against confirmed examples. Never recycle accepted IDs.
        unanimous = self.has_peers & (winner[self.peers] == winner[:, None]).all(1)
        backed = unanimous & (self.visible > 5) & (gap > 0.10) & (best > 0.24)
        recover = (agree & confident & (self.visible >= 1.5)) | backed
        # A second box in another location may be the better owner of this profile.
        i, j = self.separated
        rival = combined[j, winner[i]]
        contested = (rival > THRESHOLD) & (best[j] - rival < MARGIN) & (best[i] - rival < MARGIN)
        recover[i[contested]] = False
        return winner, gap, defer, recover

    def stabilize(self, preview, proposals, audit, groups):
        """Guard V28 proposals and recover only unresolved candidates. No recursive voting."""
        triples = preview['examples']
        players = sorted(triples)
        anchors = {i: o for o, ids in triples.items() for i in ids}
        refs = np.array([[self.pos[i] for i in triples[o]] for o in players])
        winner, gap, defer, confident = self._consensus(refs)
        leaders = {i: players[winner[j]] for j, i in enumerate(self.ids)}
        result = {}
        changes = {}
        for i, o in proposals.items():
            j = self.pos[i]
            if defer[j]:
                changes[i] = 'visibility_or_time'
            elif leaders[i] != o or gap[j] < 0.05:
                changes[i] = 'disagreement'
            else:
                result[i] = o
        # A protected fragment, duplicate box or chain conflict can never be released by a walk.
        locked = {
            i
            for row in audit
            if row['status'] in ('conflict', 'protected', 'time') and row.get('reason') != 'weak_and_ambiguous'
            for i in row['ids']
        }
        allowed = {row['track_id'] for row in preview['review'] if row['reason'] in ('weak', 'close')}
        free = allowed - self.twins - self.protected - proposals.keys() - locked
        occupied = defaultdict(list)
        for i, o in (anchors | result).items():
            occupied[o].append(i)
        frozen = {i: g for g in groups for i in g}
        for j in sorted(np.flatnonzero(confident & ~defer), key=lambda j: (-gap[j], self.ids[j])):
            i = self.ids[j]
            if i not in free or self.check[i] == 'mixed':
                continue
            o = leaders[i]
            if any(anchors.get(t, leaders.get(t)) != o or proposals.get(t, o) != o for t in frozen.get(i, ())):
                continue
            if any(clashes(self.tracks[i], self.tracks[t]) for t in occupied[o]):
                continue
            result[i] = o
            occupied[o].append(i)
            changes[i] = 'recovered'
        return result, changes

    def resolve(self, preview, groups):
        groups = list(groups)
        proposed, audit = super().resolve(preview, groups)
        return self.stabilize(preview, proposed, audit, groups)
