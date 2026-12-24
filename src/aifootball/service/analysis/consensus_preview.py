"""V30. Rank three-example suggestions using time, appearance and simultaneous observations."""

from collections import defaultdict

import numpy as np

from .chain_preview import ChainMatcher
from .hybrid import OVERLAP, clashes
from .stable_preview import StableMatcher, pair_support

MIN_EVIDENCE = 1.90


def shift_graph(affinity, gap, conflict, eligible):
    """Short walks on reciprocal, time-weighted neighbours. No assignments as inputs."""
    if not len(affinity):
        return np.zeros_like(affinity, dtype=float)
    score = affinity + 0.25 * np.exp(-gap / 60)
    valid = ~conflict & eligible[None, :] & (affinity > 0)
    np.fill_diagonal(valid, False)
    score[~valid] = -np.inf
    neighbours = np.argsort(-score, axis=1, kind='stable')[:, :40]
    best = np.take_along_axis(score, neighbours, axis=1)
    weights = np.exp(10 * (best - np.maximum(0, best.max(1, keepdims=True))))
    edges = np.zeros_like(affinity, dtype=float)
    np.put_along_axis(edges, neighbours, weights, axis=1)
    edges /= edges.sum(1, keepdims=True).clip(min=1e-10)
    edges = np.sqrt(edges * (0.1 * edges + 0.9 * edges.T))
    edges /= edges.sum(1, keepdims=True).clip(min=1e-10)
    paths = edges
    for _ in range(3):
        paths = 0.1 * edges + 0.9 * (edges @ paths)
    paths = paths / np.linalg.norm(paths, axis=1, keepdims=True).clip(min=1e-10)
    return paths @ paths.T


def stable_lead(similarity, refs):
    """The weakest pair of winner examples must beat the strongest pair of every rival."""
    votes = similarity[:, refs]
    pair = pair_support(similarity, refs)
    winner = pair.argmax(1)
    idx = np.arange(len(pair))
    best = pair[idx, winner]
    competitor = np.arange(len(refs))[None, :] != winner[:, None]
    second = np.where(competitor, pair, -np.inf).max(1)
    weakest = np.sort(votes[idx, winner], axis=1)[:, :2].mean(1)
    rival = np.where(competitor, votes.max(2), -np.inf).max(1)
    return pair, winner, best, second, rival, weakest > second


class ConsensusMatcher(StableMatcher):
    """Use V29's exact suggestion and confirmation workflow. Only the final decision changes."""

    def __init__(self, tracks, bank, space, clipped, *, protected=()):
        super().__init__(tracks, bank, space, clipped, protected=protected)
        starts = self.start
        separation = np.maximum(starts[:, None] - self.end, starts - self.end[:, None])
        # Check actual subintervals when a track has gaps.
        conflict = separation < -OVERLAP
        np.fill_diagonal(conflict, False)
        for i, j in zip(*np.where(np.triu(conflict, 1)), strict=True):
            conflict[i, j] = conflict[j, i] = clashes(tracks[self.ids[i]], tracks[self.ids[j]])
        self.conflict = conflict
        self.competitors = np.where(conflict)
        self.eligible = np.array([i in self.clean and i not in self.twins for i in self.ids], dtype=bool) & (
            self.cut < 0.65
        )
        gap = np.maximum(0, separation)
        self.shift = shift_graph(self.affinity, gap, conflict, self.eligible)
        # Exclude self-votes and simultaneous detections in both time windows.
        self.nearby = np.exp(-gap / 25) * ~conflict
        np.fill_diagonal(self.nearby, 0)
        self.neighbours = self.nearby**2.5 * self.affinity**4 * (self.eligible & (self.visible > 3))

    def _profile_scores(self, refs):
        # Internal consistency, cross-player confusion and the usual team-wide margin.
        within = self.shift[refs[:, :, None], refs[:, None, :]]
        left, right = np.triu_indices(3, 1)
        cohesion = within[:, left, right].mean(1)
        between = self.local[refs[:, None, :, None], refs[None, :, None, :]].max((2, 3))
        np.fill_diagonal(between, 0)
        ambiguity = between.max(1)
        top = np.partition(pair_support(self.wide, refs)[self.eligible], -2, axis=1)
        usual = np.quantile(top[:, -1] - top[:, -2], 0.30) if len(top) else 0.5
        return cohesion, ambiguity, np.clip(usual, 0.10, 0.50)

    def _evidence(self, refs, previous):
        pair, leader, best, second, rival, steady = stable_lead(self.shift, refs)
        i, j = self.competitors
        gap = best - second
        contested = np.zeros(len(leader), dtype=bool)
        other = pair[j, leader[i]]
        contested[i[(other > best[i] - 0.025) & (other > best[j] - 0.035)]] = True
        rival_gap = np.zeros(len(leader))
        same = leader[i] == leader[j]
        np.maximum.at(rival_gap, i[same], gap[j[same]])
        risk = np.minimum(1, rival_gap / np.maximum(best, 0.001))
        # One pass from the frozen triples. No proposed assignment becomes a new example.
        votes = np.eye(len(refs))[leader]
        idx = np.arange(len(leader))
        support = (self.nearby @ (votes * best[:, None] ** 2 * (gap > 0.2)[:, None]))[idx, leader]
        local = self.neighbours @ (votes * np.minimum(1, gap[:, None] / 0.5))
        agreement = local[idx, leader] / (local.sum(1) + 0.04)
        coherence, confusion, usual = self._profile_scores(refs)
        direct = self.affinity[idx[:, None], refs[leader]].mean(1)
        prior = np.array([previous.get(t) == p for t, p in zip(self.ids, leader, strict=True)])
        # A V29 proposal carries less weight if the reference sets resemble each other.
        bonus = np.where(confusion[leader] < 0.40, 0.30, 0.08)
        isolated = (confusion[leader] < 0.12) & (rival < 0.09) & (gap > 0.20) & (direct > 0.50)
        # This is a ranking score, not a probability.
        evidence = (
            0.85 * best
            - second
            + 0.70 * direct
            - 0.30 * rival
            + 0.55 * np.minimum(1, support)
            + 0.25 * np.minimum(1, self.visible / 3)
            + 0.60 * (coherence[leader] - confusion[leader])
            - 0.20 * risk
            + agreement
            - usual
            + prior * (bonus + 0.55 * isolated)
        )
        clear = (self.cut <= 0.85) & ((self.cut <= 0.5) | (self.visible >= 4))
        return leader, evidence, steady & clear & (~contested | prior)

    def resolve(self, preview, groups):
        """Keep vetoes, confirmed seeds and exclusions. Never substitute a second choice."""
        groups = list(groups)
        proposed, audit = ChainMatcher.resolve(self, preview, groups)
        prior, _ = self.stabilize(preview, proposed, audit, groups)
        triples = preview['examples']
        players = sorted(triples)
        refs = np.array([[self.pos[i] for i in triples[o]] for o in players])
        columns = {o: k for k, o in enumerate(players)}
        winner, score, eligible = self._evidence(refs, {i: columns[o] for i, o in prior.items()})
        fixed = {i: o for o, ids in triples.items() for i in ids}
        leaders = {i: players[winner[j]] for j, i in enumerate(self.ids)} | fixed
        # A group can be unusable solely because one member is an example or is
        # under review. Retain independently accepted members only when V29 and
        # the new vote agree. Never propagate an identity through that group.
        independent = {row['track_id'] for row in preview['accepted']} & prior.keys()
        locked = {
            i
            for row in audit
            if row['status'] in ('conflict', 'protected', 'time') and row.get('reason') != 'weak_and_ambiguous'
            for i in row['ids']
            if row['status'] != 'protected' or i not in independent
        }
        free = {r['track_id'] for r in preview['review'] if r['reason'] in ('weak', 'close')} | proposed.keys()
        free -= locked | self.twins | self.protected | fixed.keys()
        disputed = {i for ids in groups if len({leaders.get(t) for t in ids}) > 1 for i in ids}
        # Independently accepted rows may survive a broken group, but must never
        # contradict an actual confirmed example in it.
        for ids in groups:
            owners = {fixed[i] for i in ids if i in fixed}
            if owners:
                free.difference_update(i for i in ids if owners != {leaders.get(i)})
        occupied = defaultdict(list)
        for i, o in fixed.items():
            occupied[o].append(i)
        result = {}
        for j in sorted(np.flatnonzero(eligible & (score >= MIN_EVIDENCE)), key=lambda j: (-score[j], self.ids[j])):
            i = self.ids[j]
            owner = leaders[i]
            if i not in free or self.check[i] == 'mixed' or proposed.get(i, owner) != owner:
                continue
            if prior.get(i, owner) != owner or (i in disputed and i not in prior):
                continue
            if any(clashes(self.tracks[i], self.tracks[t]) for t in occupied[owner]):
                continue
            result[i] = owner
            occupied[owner].append(i)
        edits = {i: 'deferred' for i in prior.keys() - result.keys()}
        edits.update(dict.fromkeys(result.keys() - prior.keys(), 'recovered'))
        return result, edits
