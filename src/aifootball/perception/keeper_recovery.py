"""V46: recover automatic keeper labels after all decisions about identity.

Use a frozen bank from both ends of this match. The assignment units are
whole tracks (or all parts of an edit), never individual observations.
"""

from bisect import bisect_left
from dataclasses import dataclass
from math import sqrt

import numpy as np
import polars as pl

from aifootball.perception.keeper_roles import _apply_labels, _observations, _paths

_MIN_CLEAN = 10
_VOTES = 3


def _references(paths):
    """Exclude unconventional shirts from the midfield controls.

    A keeper who often joins the attack would otherwise vote against other
    observations of himself. Require a positive and a negative class per side.
    """
    refs, shirts = [], []
    for team in 'AB':
        field = [p for p in paths if p.team == team and p.outfield and not p.endpoints]
        if len(field) < _VOTES:
            return None
        shirt = np.median([p.kit[0] for p in field], axis=0)
        typical = [p for p in field if np.linalg.norm(p.kit[0] - shirt, axis=1).mean() <= 14]
        keepers = [
            p
            for p in paths
            if p.role == 'goalkeeper' and p.team == p.defense == team and p.reliable and not p.endpoints
        ]
        if min(len(typical), len(keepers)) < _VOTES:
            return None
        shirts.append(shirt)
        refs.extend(typical + keepers)
    return _Bank(refs, np.stack(shirts))


class _Bank:
    def __init__(self, refs, shirts):
        self.refs = refs
        self.shirts = shirts
        self.kit = np.stack([q.kit for q in refs])
        self.vectors = np.stack([q.embedding for q in refs])
        self.labels = np.array([q.team if q.role == 'goalkeeper' else 'field' for q in refs])

    def evaluate(self, p):
        color = np.linalg.norm(self.kit - p.kit, axis=3).mean(axis=2)
        cosine = np.einsum('ij,j->i', self.vectors, p.embedding)
        # Bare legs and long trousers make the lower patch less stable.
        cost = color[:, 0] + 0.45 * color[:, 1] + 75 * (1 - cosine)
        usable = np.array([p.separate(ref) for ref in self.refs]) & np.isfinite(cost)
        votes, shirt, chroma = {}, {}, {}
        uv = p.kit[0, :, 1:].mean(axis=0)
        for label in ('A', 'B', 'field'):
            candidates = np.flatnonzero(usable & (self.labels == label))
            selected = []
            for i in candidates[np.argsort(cost[candidates], kind='stable')]:
                if all(self.refs[i].separate(self.refs[j]) for j in selected):
                    selected.append(i)
                    if len(selected) == _VOTES:
                        break
            if len(selected) < _VOTES:
                return None
            votes[label] = [
                dict(
                    track=self.refs[i].id,
                    cost=float(cost[i]),
                    cosine=float(cosine[i]),
                    shirt=float(color[i, 0]),
                    shorts=float(color[i, 1]),
                )
                for i in selected
            ]
            # A separate shirt-only check, independent of shorts and ReID.
            shirt[label] = float(np.sort(color[candidates, 0])[:_VOTES].mean())
            chroma[label] = float(np.median(np.linalg.norm(self.kit[selected, 0, :, 1:].mean(axis=1) - uv, axis=1)))
        team, rival = sorted('AB', key=lambda t: votes[t][1]['cost'])
        best = votes[team][0]['cost']
        return dict(
            proposal=team,
            votes=votes,
            shirt_distance=shirt[team],
            shirt_margin=shirt['field'] - shirt[team],
            field_margin=votes['field'][0]['cost'] - best,
            rival_margin=votes[rival][0]['cost'] - best,
            field_distance=float(np.linalg.norm(self.shirts - p.kit[0], axis=2).mean(axis=1).min()),
            chroma_error=chroma[team],
            saturation=float(np.linalg.norm(uv - 128)),
        )


class _Positions:
    """Compare depth with teammates in the same frame, including after half-time."""

    def __init__(self, rows, venue, ends, observations):
        x, _, active = observations
        self.length = venue.length_m
        self.ts = rows['ts'].to_numpy()
        frames, frame = np.unique(rows['frame_id'].to_numpy(), return_inverse=True)
        self.occluded = rows['visibility'].to_numpy() == 'occluded'
        self.clean = rows['visibility'].to_numpy() == 'clean'
        self.active = active
        self.interior = np.ones(len(rows), bool)
        if venue.frame_width and {'x1', 'x2'} <= set(rows.columns):
            self.interior = (rows['x1'].to_numpy() > 3) & (rows['x2'].to_numpy() < venue.frame_width - 3)
        left = np.full(len(rows), ends.left == 'A')
        if ends.change is not None:
            left[self.ts >= ends.change] ^= True
        self.depth, self.last = {}, {}
        field = active & (rows['role'].to_numpy() == 'player')
        for team in 'AB':
            depth = np.where(left == (team == 'A'), x, self.length - x)
            used = field & (rows['team'].to_numpy() == team)
            nearest = np.full(len(frames), np.inf)
            np.minimum.at(nearest, frame[used], depth[used])
            self.depth[team] = depth
            support = np.bincount(frame[used], minlength=len(frames))[frame] > used.astype(int)
            self.last[team] = support & (depth <= nearest[frame] + 1.25)
        ids = rows['track_id'].to_numpy()
        ix = np.lexsort((frame, self.ts, ids))
        self.groups = {int(ids[z[0]]): z for z in np.split(ix, np.flatnonzero(np.diff(ids[ix])) + 1)}

    def profile(self, p, team):
        group = self.groups[p.id]
        z = group[self.active[group]]
        depth = self.depth[team][z]
        # An isolated occluded box across a detection gap can be a passer-by.
        islands = np.split(group, np.flatnonzero(np.diff(self.ts[group]) > 0.15) + 1)
        return dict(
            last_share=float(self.last[team][z].mean()),
            half_share=float(np.mean(depth < self.length * 0.55)),
            depth_m=float(np.median(depth)),
            unclipped=int((self.clean[z] & self.interior[z]).sum()),
            isolated=any(len(part) <= 3 and self.occluded[part].all() for part in islands),
        )


def _classify(p, e):
    """Vetoes first, then independent appearance and position confirmation."""
    t = e['proposal']
    own = e['votes'][t]
    similarity = own[0]['cosine']
    lead, margin = e['field_margin'], e['shirt_margin']
    last = e['last_share']
    if (
        e['isolated'] and (margin < 4 or e['rival_margin'] < 15 or (p.team != t and p.zone >= 0.5 and p.front < 0.5))
    ) or (p.endpoints and not p.central):
        return 'uncertain_segment'
    if e['half_share'] < 0.85 or (p.defense != t and not (p.defense is None and p.midfield >= 0.75 and last >= 0.8)):
        return 'uncertain_end'
    # Close-ups provide no teammate comparison. A long observation at the
    # goal and a clear shirt match are required in that case.
    at_goal = p.core_s >= 2 and margin >= 15 and lead >= 20
    if last < 0.55 and p.front < 0.6 and not at_goal and (p.team != t or lead < 15):
        return 'outfield_position'
    if e['depth_m'] > 7 and (e['unclipped'] < 3 or (last < 0.8 and lead < 12)):
        return 'weak_excursion'
    if e['field_distance'] < 16 or lead < 6 or e['rival_margin'] < 15:
        return 'competing_kit'
    if e['shirt_distance'] > 16 or (e['chroma_error'] > 10 and not (p.core_s >= 1 and similarity >= 0.9 and lead > 18)):
        return 'uncertain_shirt'
    # A distant keeper can have unreliable shorts and ReID when cropped.
    # Require consistent depth and agreement on the shirt across references.
    if (
        p.defense == t
        and last >= 0.9
        and margin >= 10
        and e['chroma_error'] < 6
        and e['saturation'] >= 10
        and similarity > 0.72
        and own[2]['cost'] < 45
    ):
        return 'deepest_player'
    distinct = margin >= 4
    if (
        e['saturation'] >= 8
        and own[1]['cost'] < 36
        and similarity > 0.76
        and (distinct or (lead >= 10 and last >= 0.9 and e['rival_margin'] >= 25))
    ):
        return 'keeper_consensus'
    if p.defense == t and distinct:
        if (
            margin >= 16
            and e['saturation'] > 20
            and lead > 18
            and e['rival_margin'] > 20
            and p.team == t
            and p.samples >= 6
            and similarity > 0.65
        ):
            return 'distinct_shirt'
        if own[1]['cost'] < 25 and similarity > 0.87 and p.core_s >= 1:
            return 'goal_line'
    return 'weak_evidence'


@dataclass(frozen=True)
class _Interval:
    start: float
    end: float
    ids: tuple[int, ...]
    weight: float


def _schedule(options):
    """Maximum evidence without overlaps. Identical endpoints also collide."""
    ordered = sorted(options, key=lambda a: (a.end, a.start, a.ids))
    ends = [a.end for a in ordered]
    best, previous = [0.0], []
    for i, a in enumerate(ordered):
        k = bisect_left(ends, a.start, hi=i)
        score = best[k] + a.weight
        previous.append(k if score > best[i] else None)
        best.append(max(score, best[i]))
    chosen = set()
    n = len(ordered)
    while n:
        k = previous[n - 1]
        if k is None:
            n -= 1
        else:
            chosen.update(ordered[n - 1].ids)
            n = k
    return chosen


def _assign(rows, paths, events, motion):
    busy = {'A': [], 'B': []}
    incumbents = (
        rows.filter(pl.col('role') == 'goalkeeper', pl.col('team').is_in(['A', 'B']))
        .group_by('team', 'track_id')
        .agg(pl.col('ts').min().alias('start'), pl.col('ts').max().alias('end'))
    )
    for team, tid, start, end in incumbents.iter_rows():
        busy[team].append((start, end, tid))
    groups = {}
    locked = set()
    for m in motion:
        if m['reason'] == 'accepted':
            continue
        ids = tuple(sorted({m['root'], *m.get('tracks', []), *(edge['target'] for edge in m.get('edges', []))}))
        if m['reason'] != 'edit' or len(ids) < 2 or any(i in groups for i in ids):
            locked.update(ids)
        groups.update(dict.fromkeys(ids, ids))
    proposals = {
        i
        for i, e in events.items()
        if e['reason'] in {'keeper_consensus', 'distinct_shirt', 'goal_line', 'deepest_player'}
    }
    options = {'A': [], 'B': []}
    for ids in sorted({groups.get(i, (i,)) for i in proposals}):
        candidates = [events[i] for i in ids if i in proposals]
        team = candidates[0]['proposal']
        parts = [paths[i] for i in ids if i in proposals]
        if not locked.isdisjoint(ids) or (
            len(ids) > 1
            and (
                len(parts) != len(ids)
                or any(
                    not q.reliable
                    or q.team != team
                    or events[q.id]['proposal'] != team
                    or q.front < 0.7
                    or q.zone < 0.7
                    or any(not q.separate(r) for r in parts if q.id != r.id)
                    for q in parts
                )
            )
        ):
            for e in candidates:
                e.update(reason='protected_identity', group=ids)
            continue
        start, end = min(q.start for q in parts), max(q.end for q in parts)
        conflicts = sorted(i for a, b, i in busy[team] if start <= b and end >= a)
        if conflicts:
            for e in candidates:
                e.update(reason='occupied_goal', conflicts=conflicts)
            continue
        weight = sum(sqrt(q.observations) / (1 + events[q.id]['votes'][team][1]['cost'] / 30) for q in parts)
        options[team].append(_Interval(start, end, ids, weight))
        for e in candidates:
            e.update(group=ids, weight=weight)
    updates = {}
    for team, choices in options.items():
        selected = _schedule(choices)
        for a in choices:
            for i in a.ids:
                if i in selected:
                    events[i].update(role='goalkeeper', team=team, changed=True)
                    updates[i] = events[i]
                else:
                    events[i].update(reason='competing_interval')
    return updates


def recover_keepers(rows, venue, features, kit, registration, motion, keeper_roles):
    if rows.is_empty() or features is None or kit is None or registration is None or venue.H is None:
        return rows, []
    observations = _observations(rows, venue, registration)
    ends, paths = _paths(rows, venue, features, kit, registration, min_clean=_MIN_CLEAN, observations=observations)
    mixed = {e['track_id'] for e in keeper_roles if e['reason'] == 'mixed_endpoints'}
    bank = _references([p for p in paths if p.id not in mixed])
    if bank is None:
        return rows, []
    reserved = mixed | {e['track_id'] for e in keeper_roles if e['original_role'] == 'goalkeeper'}
    positions = _Positions(rows, venue, ends, observations)
    events = {}
    for p in paths:
        if p.role != 'player':
            continue
        e = events[p.id] = dict(
            track_id=p.id,
            start_s=p.start,
            end_s=p.end,
            original_team=p.team,
            team=p.team,
            role=p.role,
            changed=False,
            clean=p.observations,
            samples=p.samples,
            defense=p.defense,
            front_share=p.front,
            zone_share=p.zone,
            core_s=p.core_s,
        )
        if p.id in reserved:
            e.update(reason='prior_veto')
        elif ends.change is not None and p.start < ends.change <= p.end:
            e.update(reason='change_of_ends')
        elif p.samples < 2 or p.embedding is None or not np.isfinite(p.kit).all():
            e.update(reason='insufficient_samples')
        elif (scores := bank.evaluate(p)) is None:
            e.update(reason='insufficient_references')
        else:
            e.update(scores)
            e.update(positions.profile(p, e['proposal']))
            e.update(reason=_classify(p, e))
    updates = _assign(rows, {p.id: p for p in paths}, events, motion)
    return _apply_labels(rows, updates), list(events.values())
