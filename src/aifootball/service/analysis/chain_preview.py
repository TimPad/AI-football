"""Read-only V28. Propose triples, then score chains against separately confirmed examples."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .hybrid import MARGIN, SECOND_EXAMPLE, STRONG_EXAMPLE, THRESHOLD, clashes, rank_examples, track_key


def _source(track):
    return track.get('split_from') or track['track_id']


def _duration(track):
    return sum(b - a for a, b in track['intervals'])


def frozen_chains(previous, tracks):
    """Keep complete pre-annotation chains with the same source, team, role and exact boundaries."""
    old = {t['track_id']: track_key(t) for t in previous['tracks']}
    same = {i for i, t in tracks.items() if old.get(i) == track_key(t)}
    return [
        tuple(g['track_ids']) for g in previous['groups'] if len(g['track_ids']) >= 2 and set(g['track_ids']) <= same
    ]


class ChainMatcher:
    """One video, one side. Inputs contain no assignments or post-review group membership."""

    def __init__(self, tracks, bank, space, *, protected=()):
        if len({t['team'] for t in tracks.values()}) != 1 or any(
            t['track_id'] != i or not t['team'] or t['role'] not in ('player', 'goalkeeper') for i, t in tracks.items()
        ):
            raise ValueError('Expected players from one team')
        self.tracks = tracks
        lookup, scores, checks = bank
        if checks is None:
            raise ValueError('Example quality checks are required')
        self.protected = set(protected)
        self.twins = {i for row in space.overlaps for i in row['track_ids']}
        keys = {
            i: lookup[k] for i, t in sorted(tracks.items()) if (k := track_key(t)) in lookup and i not in self.protected
        }
        self.ids = list(keys)
        self.pos = {i: j for j, i in enumerate(keys)}
        self.check = {i: checks[j] for i, j in keys.items()}
        self.clean = {i for i in keys if not self.check[i]}
        indices = list(keys.values())
        self.direct = scores[np.ix_(indices, indices)].astype(float)
        np.fill_diagonal(self.direct, 1.0)
        vectors = self.direct / np.linalg.norm(self.direct, axis=1, keepdims=True)
        self.cosine = vectors @ vectors.T
        self.affinity = (self.direct + self.cosine) * 0.5

    def _distinct(self, ids):
        return len({_source(self.tracks[i]) for i in ids}) == len(ids) and not any(
            clashes(self.tracks[a], self.tracks[b]) for a, b in combinations(ids, 2)
        )

    def first_examples(self, verified):
        """Pick the longest usable reference in each explicitly verified player gallery."""
        refs = {}
        for player, ids in verified.items():
            valid = self.clean.intersection(ids)
            if not valid:
                raise ValueError('Missing clean reference')
            refs[player] = min(valid, key=lambda i: (-_duration(self.tracks[i]), i))
        return refs

    def _candidate_mask(self, ref, eligible):
        return eligible

    def suggest(self, anchors):
        """One verified track per UUID. Return only complete triples for human confirmation."""
        if len(anchors) < 2 or len(set(anchors.values())) != len(anchors) or not set(anchors.values()) <= self.clean:
            raise ValueError('Need distinct, clean anchors for at least two players')
        players = sorted(anchors)
        anchor_rows = [self.pos[anchors[o]] for o in players]
        sim = self.affinity[:, anchor_rows]
        sources = Counter(_source(t) for t in self.tracks.values())
        free = self.clean - set(anchors.values()) - self.twins
        eligible = np.array([i in free and sources[_source(self.tracks[i])] == 1 for i in self.ids])
        triples = {}
        for k, owner in enumerate(players):
            ref = anchor_rows[k]
            gap = sim[:, k] - np.delete(sim, k, axis=1).max(1)
            candidates = np.flatnonzero(
                self._candidate_mask(ref, eligible) & (self.direct[:, ref] >= STRONG_EXAMPLE) & (gap >= MARGIN)
            )
            # Bound work for long matches and break ties deterministically.
            pool = sorted(candidates, key=lambda j: (-sim[j, k] - 0.3 * gap[j], self.ids[j]))[:64]
            pairs = [
                (u, v)
                for u, v in combinations(pool, 2)
                if self.affinity[u, v] >= 0.80 and self._distinct([anchors[owner], self.ids[u], self.ids[v]])
            ]
            if not pairs:
                continue
            nearby = np.flatnonzero((gap > 0) & (sim[:, k] > 0.5))
            pair = self._best_pair(pairs, ref, nearby, sim[:, k], gap)
            triples[owner] = [anchors[owner], *sorted(self.ids[j] for j in pair)]
        return triples

    def _pair_bonus(self, left, right):
        return 0.0

    def _best_pair(self, pairs, ref, nearby, match, gap):
        """Reward coverage by two different views, pair agreement and separation from competitors."""
        values = []
        for start in range(0, len(pairs), 128):
            batch = pairs[start : start + 128]
            u, v = np.asarray(batch).T
            a = self.direct[nearby, None, ref]
            b = self.direct[np.ix_(nearby, u)]
            c = self.direct[np.ix_(nearby, v)]
            reach = ((a + b + c - np.minimum(np.minimum(a, b), c)) / 2).mean(axis=0)
            trust = 0.4 * np.minimum(match[u], match[v]) + 0.3 * self.affinity[u, v] + 0.3 * np.minimum(gap[u], gap[v])
            duration = np.array(
                [
                    min(1, _duration(self.tracks[self.ids[j]]) / 15, _duration(self.tracks[self.ids[l]]) / 15)
                    for j, l in batch
                ]
            )
            values.extend(reach + 0.30 * trust + 0.08 * duration + self._pair_bonus(u, v))
        return pairs[int(np.argmax(values))]

    def _bundles(self, groups, free):
        """Keep reviewed links separate from automatically built, non-transitive appearance groups."""
        seen = set()
        for ids in groups:
            if len(ids) < 2 or len(set(ids)) != len(ids) or set(ids) & seen or not set(ids) <= self.tracks.keys():
                raise ValueError('Invalid or overlapping chains')
            seen.update(ids)
            yield tuple(ids), 'frozen'
        # Reciprocal neighbours. Require every cross-edge, not just a path via a third fragment.
        eligible = sorted(free - seen)
        if len(eligible) < 2:
            return
        rows = [self.pos[i] for i in eligible]
        score = self.affinity[np.ix_(rows, rows)]
        np.fill_diagonal(score, 0.0)
        best = np.argsort(-score, axis=1, kind='stable')[:, :5]
        mutual = np.zeros_like(score, dtype=bool)
        np.put_along_axis(mutual, best, True, axis=1)
        links = np.argwhere(np.triu(mutual & mutual.T & (score >= STRONG_EXAMPLE), 1))
        components = {i: (i,) for i in eligible}
        for a, b in sorted(links, key=lambda pair: -score[tuple(pair)]):
            left = components[eligible[a]]
            right = components[eligible[b]]
            if left == right or not self._distinct(left + right):
                continue
            if min(self.affinity[self.pos[i], self.pos[j]] for i in left for j in right) < THRESHOLD:
                continue
            for i in left + right:
                components[i] = left + right
        for ids in sorted(set(components.values())):
            if len(ids) > 1:
                yield ids, 'appearance'

    def resolve(self, preview, groups):
        """Consume the organizer preview computed with confirmed triples only, never its hidden answers."""
        triples = preview['examples']
        players = sorted(triples)
        anchors = {i: o for o, ids in triples.items() for i in ids}
        if (
            len(players) < 2
            or len(anchors) != 3 * len(players)
            or not anchors.keys() <= self.clean
            or any(len(ids) != 3 or not self._distinct(ids) for ids in triples.values())
        ):
            raise ValueError('Expected confirmed triples')
        if (
            preview['automatic']
            or preview['saved']
            or {o: set(v) for o, v in preview['available'].items()} != {o: set(v) for o, v in triples.items()}
        ):
            raise ValueError('Use an isolated preview with only the confirmed examples')
        base = {r['track_id']: r['player_id'] for r in preview['accepted']}
        reasons = {r['track_id']: r['reason'] for r in preview['review']}
        if (
            base.keys() & reasons.keys()
            or (base.keys() | reasons.keys()) != self.tracks.keys() - anchors.keys()
            or not set(base.values()) <= set(players)
        ):
            raise ValueError('Preview and team tracks must match')
        valid = {i for i in self.ids if self.check[i] != 'mixed'} - self.twins
        allowed = valid - {i for i, r in reasons.items() if r not in ('weak', 'close')}
        original = {i: o for i, o in base.items() if i in allowed}
        result = dict(original)
        indices = np.array([[self.pos[i] for i in triples[o]] for o in players])
        matrix = self.direct.copy()
        np.fill_diagonal(matrix, 0.0)
        combined, _, second = rank_examples(matrix, indices)
        profile = np.median(self.cosine[:, indices], axis=2)
        evidence = 0.5 * (combined + profile)
        proposed = []
        audit = []
        for ids, kind in self._bundles(groups, allowed - anchors.keys()):
            row = dict(ids=ids, kind=kind, status='protected')
            audit.append(row)
            if not set(ids) <= allowed or not self._distinct(ids):
                continue
            fixed = {anchors[i] for i in ids if i in anchors}
            votes = {original[i] for i in ids if i in original} | fixed
            rows = [self.pos[i] for i in ids]
            features = evidence[rows]
            totals = features.mean(0)
            leader, other = totals.argsort()[-2:][::-1]
            owner = players[leader]
            row['strength'] = float(totals[leader])
            # A contradiction vetoes the whole chain. Never outvote a confirmed example.
            competing = np.delete(features, leader, axis=1).max(1)
            weak = totals[leader] < THRESHOLD
            ambiguous = totals[leader] - totals[other] < MARGIN
            conflict = (
                len(votes) > 1 or (votes and owner not in votes) or np.any(competing - features[:, leader] >= MARGIN)
            )
            if conflict or (weak and ambiguous):
                row['status'] = 'conflict'
                if not conflict:
                    row['reason'] = 'weak_and_ambiguous'
                for i in ids:
                    result.pop(i, None)
                continue
            if (
                weak
                or ambiguous
                or min(features[:, leader]) < SECOND_EXAMPLE
                or max(second[rows, leader]) < SECOND_EXAMPLE
            ):
                row['status'] = 'weak'
                continue
            additions = [i for i in ids if i not in anchors and i not in result]
            if not additions:
                row['status'] = 'covered'
                continue
            proposed.append((row['strength'], additions, owner, row))
        occupied = defaultdict(list)
        for i, o in (anchors | result).items():
            occupied[o].append(i)
        for _, ids, o, row in sorted(proposed, key=lambda v: (-v[0], v[1])):
            if any(clashes(self.tracks[i], self.tracks[j]) for i in ids for j in occupied[o]):
                row['status'] = 'time'
                continue
            result.update(dict.fromkeys(ids, o))
            occupied[o].extend(ids)
            row.update(status='extended', added=ids)
        return result, audit
