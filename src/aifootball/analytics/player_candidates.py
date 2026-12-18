"""Experimental, match-local player suggestions. Never relabel observations or assign metrics.

Inputs are time-ordered crop embeddings of separate fragments and UUIDs of reviewed
examples. Only reviewed examples can enter the gallery. No propagation along a chain.
"""

from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

import numpy as np


@dataclass(frozen=True)
class Fragment:
    track_id: int
    team: str
    start: float
    end: float
    frames: np.ndarray

    def overlaps(self, other: 'Fragment') -> bool:
        # Even one shared observation can be two players. Endpoints are inclusive.
        return max(self.start, other.start) <= min(self.end, other.end)


@dataclass(frozen=True)
class Suggestion:
    candidate: UUID | None
    reason: str
    similarity: float | None = None
    margin: float | None = None


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-9)


def _valid(fragment):
    x = fragment.frames
    return (
        x.ndim == 2
        and len(x) >= 6
        and np.isfinite(x).all()
        and (np.linalg.norm(x, axis=1) > 1e-9).all()
        and np.isfinite([fragment.start, fragment.end]).all()
        and fragment.start < fragment.end
    )


def suggest_players(
    fragments: list[Fragment], confirmed: dict[int, UUID], roster: dict[UUID, str]
) -> dict[int, Suggestion]:
    """Suggest one roster UUID or abstain for each unconfirmed fragment of a single match.

    The check uses both teams as rivals. A kit disagreement vetoes the winner
    rather than granting the track to a weaker, same-team alternative.
    """
    by_id = {f.track_id: f for f in fragments}
    if (
        len(by_id) != len(fragments)
        or not confirmed.keys() <= by_id.keys()
        or not roster.keys() >= set(confirmed.values())
    ):
        raise ValueError('Check fragment IDs and confirmed roster membership')
    if not all(isinstance(p, UUID) and t in ('A', 'B') for p, t in roster.items()):
        raise ValueError('A roster requires player UUIDs and match teams A/B')
    anchors = defaultdict(list)
    for tid, pid in sorted(confirmed.items()):
        f = by_id[tid]
        if f.team != roster[pid] or not _valid(f) or any(f.overlaps(g) for g in anchors[pid]):
            raise ValueError('Inconsistent reviewed fragments')
        anchors[pid].append(f)
    players = sorted(p for p, items in anchors.items() if len(items) >= 3)
    query = [f for f in fragments if f.track_id not in confirmed]
    if len(players) < 2:
        return {f.track_id: Suggestion(None, 'gallery') for f in query}

    # Equal weight per player and example, irrespective of how long a track lasts.
    examples = [[_unit(f.frames) for f in anchors[p]] for p in players]
    centre = np.mean([np.mean([x.mean(0) for x in group], axis=0) for group in examples], axis=0)
    gallery = [np.stack([_unit(_unit(x - centre).mean(0)) for x in group]) for group in examples]
    profiles = np.stack([_unit(g.mean(0)) for g in gallery])

    # Withhold a profile if one reviewed example prefers a different UUID
    # when compared only to its other examples. Keep it as a rival for all
    # queries, so withholding cannot force a new match to a runner-up.
    conflicts = set()
    for i, group in enumerate(gallery):
        same = (group * _unit(group.sum(0) - group)).sum(1)
        rival = (group @ np.delete(profiles, i, axis=0).T).max(1)
        if np.any(same <= rival):
            conflicts.add(players[i])
    incomplete = {roster[p] for p in roster if p not in players}

    def classify(f):
        if not _valid(f):
            return Suggestion(None, 'frames')
        if f.team in incomplete or f.team not in ('A', 'B') or sum(roster[p] == f.team for p in players) < 2:
            return Suggestion(None, 'gallery')
        frames = _unit(_unit(f.frames) - centre)
        vector = _unit(frames.mean(0))
        scores = profiles @ vector
        top = int(scores.argmax())
        score = float(scores[top])
        margin = score - float(np.partition(scores, -2)[-2])
        person = players[top]
        if score < 0.70 or margin < 0.25:
            return Suggestion(None, 'ambiguous', score, margin)
        if f.team != roster[person]:
            return Suggestion(None, 'team', score, margin)
        if person in conflicts:
            return Suggestion(None, 'reference_conflict', score, margin)
        if np.count_nonzero(gallery[top] @ vector >= 0.50) < 2:
            return Suggestion(None, 'support', score, margin)
        # A good average can conceal a different player at one end.
        slices = np.stack([_unit(chunk.mean(0)) for chunk in np.array_split(frames, 3)])
        local = slices @ profiles.T
        other = np.delete(local, top, axis=1).max(axis=1)
        if np.any(local[:, top] < 0.45) or np.any(local[:, top] <= other):
            return Suggestion(None, 'inconsistent', score, margin)
        if any(f.overlaps(g) for g in anchors[person]):
            return Suggestion(None, 'confirmed_overlap', score, margin)
        return Suggestion(person, 'review', score, margin)

    results = {f.track_id: classify(f) for f in query}
    # Reject both competitors, independently of their input order and track IDs.
    proposed = defaultdict(list)
    for tid, result in results.items():
        if result.candidate is not None:
            proposed[result.candidate].append(by_id[tid])
    for group in proposed.values():
        for f in group:
            if any(f.track_id != g.track_id and f.overlaps(g) for g in group):
                result = results[f.track_id]
                results[f.track_id] = Suggestion(None, 'proposal_overlap', result.similarity, result.margin)
    return results


def matching_suggestions(
    fragments: list[Fragment],
    first: dict[int, UUID],
    last: dict[int, UUID],
    roster: dict[UUID, str],
) -> dict[int, Suggestion]:
    """Keep only queries that two disjoint sets of references attribute to the same UUID."""
    if first.keys() & last.keys() or set(first.values()) != set(last.values()):
        raise ValueError('Use separate references for the same roster')
    left = suggest_players(fragments, first, roster)
    right = suggest_players(fragments, last, roster)
    agreed = {}
    for tid in sorted(left.keys() & right.keys()):
        a, b = left[tid], right[tid]
        if a.candidate is None or a.candidate != b.candidate:
            agreed[tid] = Suggestion(None, 'unresolved')
        else:
            agreed[tid] = Suggestion(a.candidate, 'review', min(a.similarity, b.similarity), min(a.margin, b.margin))
    return agreed
