"""Reconcile automatic labels using frozen, source-disjoint evidence."""

from collections import Counter, defaultdict

import numpy as np

from aifootball.perception.identity_teams import GOAL_ZONE_M, GOALKEEPER_MIN_S

TEAMS = ('A', 'B')
MIN_REFERENCES = 4
NEIGHBORS = 9


class LabelEvidence:
    """One vote per independent trajectory. Repairs never enter this gallery."""

    def __init__(self, view, seq, sources, tracks, venue, inferred):
        self.sources = sources
        self.venue = venue
        self.interior = {}
        self.inferred = set()
        self.references = []
        self.team_sources = {t: [] for t in TEAMS}
        vectors = []
        for tid, z in seq.items():
            track = tracks[tid]
            y = view.xy[z, 1]
            self.interior[tid] = int(np.sum((y >= 1.2) & (y <= venue.width_m - 1.2)))
            if any(k in inferred for k in np.unique(view.frag[z])):
                self.inferred.add(tid)
                continue
            if track.role == 'player' and track.team in TEAMS:
                label = track.team
            elif track.role == 'referee':
                label = 'referee'
            else:
                continue
            clean = z[view.clean[z]]
            if len(clean) < 20 or view.ts[clean[-1]] - view.ts[clean[0]] < 2:
                continue
            _, samples = view.features.take(clean)
            if len(samples) < 6:
                continue
            mean = samples.mean(axis=0)
            norm = np.linalg.norm(mean)
            if norm >= 0.65:
                if label in TEAMS:
                    self.team_sources[label].append(sources[tid])
                self.references.append((tid, label))
                vectors.append(mean / norm)
        self.gallery = np.asarray(vectors)

    def votes(self, vector, exclude):
        used = set(exclude)
        votes = Counter()
        if self.references:
            scores = self.gallery @ vector
            for k in np.argsort(-scores, kind='stable'):
                if scores[k] < 0.65:
                    break
                tid, label = self.references[k]
                if used.isdisjoint(self.sources[tid]):
                    used.update(self.sources[tid])
                    votes[label] += 1
                    if votes.total() == NEIGHBORS:
                        break
        return votes

    def _keeper(self, e, a, b, sim):
        keeper, other = (a, b) if a.role == 'goalkeeper' else (b, a)
        if (
            other.role not in ('player', 'unknown')
            or keeper.team not in TEAMS
            or keeper.track_id in self.inferred
            or keeper.t1 - keeper.t0 < GOALKEEPER_MIN_S
            or other.t1 - other.t0 >= GOALKEEPER_MIN_S
        ):
            return 'keeper_anchor'
        # A keeper's kit can match the opposition. The established defending
        # side, not a field-shirt classifier, supplies the team.
        xs = [a.p1[0], b.p0[0]]
        depth = min(max(xs), self.venue.length_m - min(xs))
        e['goal_depth_m'] = float(depth)
        if (
            depth > 0.4 * self.venue.length_m
            or max(xs) - min(xs) > GOAL_ZONE_M
            or sim < (0.90 if depth > 2 * GOAL_ZONE_M else 0.82)
        ):
            return 'keeper_evidence'
        e.update(role='goalkeeper', team=keeper.team, anchor=keeper.track_id, evidence='goal_area')
        return None

    def resolve(self, e, a, b, left, right, sim):
        e.update(clean=[left.clean, right.clean], descriptors=[left.samples, right.samples])
        if min(left.clean, right.clean) < 3:
            return 'no_clean_sample'
        if sim is None:
            return 'no_reid'
        sim = float(np.clip(sim, -1, 1))
        e['reid_cosine'] = sim
        if 'goalkeeper' in (a.role, b.role):
            return self._keeper(e, a, b, sim)
        players = [t for t in (a, b) if t.role == 'player' and t.team in TEAMS]
        if not players or any(t.role not in ('player', 'unknown', 'referee') for t in (a, b)):
            return 'role_anchor'
        if sim < 0.76:
            return 'appearance'
        excluded = self.sources[a.track_id] | self.sources[b.track_id]
        if not all(any(excluded.isdisjoint(group) for group in refs) for refs in self.team_sources.values()):
            return 'few_references'
        votes = [self.votes(t.vector, excluded) for t in (left, right)]
        e['votes'] = [dict(v) for v in votes]
        if any(v.total() < MIN_REFERENCES for v in votes):
            return 'few_references'
        if any(v['referee'] * 3 >= v.total() for v in votes):
            return 'official'
        anchor = max(players, key=lambda t: (t.track_id not in self.inferred, t.t1 - t.t0))
        if 'referee' in (a.role, b.role):
            if (
                anchor.track_id in self.inferred
                or self.interior[anchor.track_id] < 10
                or max(a.p1[1], b.p0[1]) < 1.2
                or min(a.p1[1], b.p0[1]) > self.venue.width_m - 1.2
                or sim < 0.82
                or any(v[anchor.team] * 4 < 3 * v.total() for v in votes)
            ):
                return 'official'
        total = votes[0] + votes[1]
        winner = max(TEAMS, key=total.__getitem__)
        if winner not in {t.team for t in players}:
            return 'team_conflict'
        if all(v[winner] * 2 > v.total() for v in votes) and total[winner] >= 0.65 * total.total():
            evidence = 'consensus'
        elif (
            len(players) == 2
            and anchor.team == winner
            and anchor.track_id not in self.inferred
            and anchor.t1 - anchor.t0 >= max(8, 3 * min(t.t1 - t.t0 for t in players))
            and total[winner] > total.total() / 2
            and all(v[winner] * 3 >= v.total() for v in votes)
            and sim >= 0.82
        ):
            evidence = 'long_anchor'
            e['anchor'] = anchor.track_id
        else:
            # An inferred, very short fragment may be bracketed by two
            # agreeing tracks. This is provisional until BOTH edges pass.
            short = min(players, key=lambda t: t.t1 - t.t0)
            if (
                len(players) != 2
                or short.track_id not in self.inferred
                or short.t1 - short.t0 >= 1
                or anchor.track_id in self.inferred
                or anchor.t1 - anchor.t0 < 8
                or votes[int(anchor is b)][anchor.team] * 2 <= votes[int(anchor is b)].total()
            ):
                return 'team_uncertain'
            e.update(bridge=short.track_id, anchor=anchor.track_id)
            winner = anchor.team
            evidence = 'two_anchors'
        e.update(role='player', team=winner, evidence=evidence)
        return None


def consistent_labels(graph):
    """Do not propagate incompatible corrections through a shared middle path."""
    labels = defaultdict(set)
    for (i, j), e in graph.items():
        for k in (i, j):
            labels[k].add((e['role'], e['team']))
    for (i, j), e in list(graph.items()):
        if len(labels[i]) > 1 or len(labels[j]) > 1:
            e['reason'] = 'label_conflict'
            del graph[i, j]


def check_bridges(candidates, view, seq, sources):
    """Require two unique edges and compare the two outer tips directly."""
    bridges = defaultdict(list)
    for e in candidates.values():
        if 'bridge' in e:
            bridges[e['bridge']].append(e)
    for tid, edges in bridges.items():
        incoming = [e for e in edges if e['right_id'] == tid]
        outgoing = [e for e in edges if e['left_id'] == tid]
        if len(incoming) == len(outgoing) == 1:
            a, b = incoming[0]['anchor'], outgoing[0]['anchor']
            left, right = view.tip(seq[a], -1), view.tip(seq[b], 1)
            sim = float(left.vector @ right.vector)
            lab = float(np.linalg.norm(np.median(left.colors, 0) - np.median(right.colors, 0)))
            if (
                sources[a].isdisjoint(sources[b])
                and sim >= 0.8
                and lab <= 16
                and all(e['lab'] <= 16 and not e.get('motion_tiebreak') for e in edges)
            ):
                for e in edges:
                    e.update(outer_cosine=sim, outer_lab=lab)
                continue
        for e in edges:
            e['reason'] = 'team_uncertain'
    for pair, e in list(candidates.items()):
        if e['reason'] != 'candidate':
            del candidates[pair]
