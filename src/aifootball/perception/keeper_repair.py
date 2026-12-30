"""V44. Resolve a change of identity inside an automatic goalkeeper track.

Test exchanges on a frozen set of paths. A missing detection is never a feature
sample. A short gap can hide a two-way exchange, while a crowded goalmouth can
require a permutation of several continuations, including a duplicate box.
"""

from dataclasses import dataclass, replace
from itertools import combinations, permutations

import numpy as np
import polars as pl

from aifootball.perception.continuity import _valid
from aifootball.perception.motion_repair import _at_bench, _Camera, _meters
from aifootball.perception.switch_repair import _materialize, _Paths
from aifootball.state.quality import POSITION_TOLERANCE_M
from aifootball.state.smooth import MAX_GAP_S


@dataclass(frozen=True)
class _Profile:
    kit: np.ndarray
    embedding: np.ndarray
    samples: int
    chroma: np.ndarray


def _match(a, b):
    distances = np.linalg.norm(a.kit - b.kit, axis=2).mean(axis=1)
    return dict(
        shirt=float(distances[0]),
        shorts=float(distances[1]),
        cosine=float(a.embedding @ b.embedding),
        samples=[a.samples, b.samples],
    )


def _distance(pair):
    return pair['shirt'] + pair['shorts']


def _coverage(boxes, others):
    """Fraction of the smaller box obscured at the same instant."""
    lo = np.maximum(boxes[:, :2], others[:, :2])
    hi = np.minimum(boxes[:, 2:], others[:, 2:])
    common = np.prod((hi - lo).clip(0), axis=1)
    sizes = [np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (boxes, others)]
    return common / np.maximum(1, np.minimum(*sizes))


@dataclass
class _Change:
    event: dict
    # Source ID -> sorted observations that move to a new owner.
    moves: dict[int, tuple[int, np.ndarray]]
    score: float


class _Court(_Paths):
    def __init__(self, rows, venue, features, kit, registration, motion):
        order = rows['_sample'].to_numpy()
        # Earlier passes may suppress duplicate detections. _sample now selects
        # a subset of the original bank, not necessarily a full permutation.
        selected = replace(features, index=features.index[order])
        super().__init__(rows, _meters(venue, rows.select('foot_x', 'foot_y').to_numpy()), selected)
        self.rows = rows
        self.v = venue
        self.kit = kit[order]
        self.camera = _Camera(registration, venue)
        self.inside = rows['in_pitch'].fill_null(False).to_numpy()
        self.team = rows['team'].to_numpy()
        self.role = rows['role'].to_numpy()
        self.clean &= self.inside
        # Both the aliases that survived V43 and the motion corrections (which
        # may refer to interpolated feet by ID) are immutable.
        self.reserved = {int(e['root']) for e in motion}
        self.reserved.update(int(k) for e in motion for k in e.get('tracks', ()))
        self.reserved.update(int(edge['target']) for e in motion for edge in e['edges'])
        self.limit = min(venue.max_gap_s, MAX_GAP_S)
        self.previous = {}
        by_source = {}
        for k, z in self.seq.items():
            by_source.setdefault(int(self.raw[z[-1]]), []).append(k)
        for k, z in self.seq.items():
            old = [
                other
                for other in by_source.get(int(self.raw[z[0]]), [])
                if 0 < self.ts[z[0]] - self.ts[self.seq[other][-1]] <= 0.08
            ]
            if len(old) == 1:
                self.previous[k] = old[0]

    def profile(self, indices, before):
        if not len(indices):
            return None
        z = indices[::-1] if before else indices
        z = z[:540]
        # Reach past a prolonged wall/penalty occlusion. Stop at a shot or
        # extended disappearance; never average the contact itself.
        gaps = np.flatnonzero(abs(np.diff(self.ts[z])) > self.limit)
        if len(gaps):
            z = z[: gaps[0] + 1]
        q = z[self.clean[z] & (abs(self.ts[z] - self.ts[z[0]]) <= 9)][:72]
        if len(q) < 6:
            return None
        _, vectors = self.features.take(q)
        if len(vectors) < 2:
            return None
        embedding = vectors.mean(axis=0)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return _Profile(
            np.median(self.kit[q], axis=0), embedding / norm, len(vectors), self.kit[q, 0, :, 1:].mean(axis=1)
        )

    def near(self, i, j):
        """Automatic, active participants near the contact, in calibrated meters."""
        lo, hi = np.searchsorted(self.ts, [self.ts[i] - 0.2, self.ts[j] + 0.2])
        ix = np.arange(lo, hi)
        close = np.linalg.norm(self.xy[ix] - self.xy[i], axis=1) < 2.7
        return [
            int(k)
            for k in np.unique(self.ids[ix[close & self.inside[ix]]])
            if k != self.ids[i]
            and k not in self.reserved
            and self.team[self.seq[k][0]] is not None
            and self.role[self.seq[k][0]] in ('player', 'goalkeeper')
        ]

    def step(self, i, j):
        dt = float(self.ts[j] - self.ts[i])
        if not (0 < dt <= self.limit and self.frame[i] < self.frame[j] and self.inside[i] and self.inside[j]):
            return None
        d = float(np.linalg.norm(self.xy[i] - self.xy[j]))
        if not d <= self.v.max_physical_speed * dt + POSITION_TOLERANCE_M or _at_bench(self.v, self.xy[[i, j]]):
            return None
        return dict(
            source=int(self.ids[i]),
            target=int(self.ids[j]),
            frames=[int(self.frame[i]), int(self.frame[j])],
            gap_s=dt,
            distance_m=d,
        )

    def field_team(self, a, b, at, profiles, event):
        """Correct a false automatic goalkeeper label only with independent team evidence.

        All four segments must match two other simultaneous outfield players,
        and be separated from *every* observed player on the opposing team.
        No subject is allowed to be its own reference.
        """
        own, other = self.team[self.seq[b][0]], self.team[self.seq[a][0]]
        if self.role[self.seq[b][0]] != 'player' or min(len(p.chroma) for p in profiles) < 36:
            return False
        gallery = {own: {}, other: {}}
        window = {}
        sources = {}
        participants = set(self.raw[self.seq[a]]) | set(self.raw[self.seq[b]])
        lo, hi = np.searchsorted(self.ts, [at - 1, at + 1])
        for k in np.unique(self.ids[lo:hi]):
            z = self.seq[k]
            team = self.team[z[0]]
            if k in (a, b) or team not in gallery or self.role[z[0]] != 'player':
                continue
            q = z[self.clean[z] & (abs(self.ts[z] - at) < 9)]
            if len(q) >= 32 and participants.isdisjoint(self.raw[z]):
                gallery[team][int(k)] = np.median(self.kit[q, 0], axis=0)
                window[k] = set(self.frame[z[(z >= lo) & (z < hi)]])
                sources[k] = set(self.raw[z])
        if min(map(len, gallery.values())) < 2:
            return False
        # Two fragments of one player must never provide both votes.
        pairs = {
            t: [
                (u, v)
                for u, v in combinations(entries, 2)
                if not window[u].isdisjoint(window[v]) and sources[u].isdisjoint(sources[v])
            ]
            for t, entries in gallery.items()
        }
        if not pairs[own] or not pairs[other]:
            return False
        distances = []
        for p in profiles:
            same, rivals = [
                {k: float(np.linalg.norm(p.kit[0] - shirt, axis=1).mean()) for k, shirt in gallery[t].items()}
                for t in (own, other)
            ]
            distances.append([min(max(same[u], same[v]) for u, v in pairs[own]), min(rivals.values())])
        event.update(peer_teams={t: list(entries) for t, entries in gallery.items()}, peer_distances=distances)
        if not all(d <= 18 and r - d >= 15 for d, r in distances):
            return False
        # Resolve the identity separately from the team. Test both directions
        # in chroma space to discount changes of brightness with camera motion.
        votes = []
        for i, p in enumerate(profiles):
            old, new = [
                np.linalg.norm(p.chroma - np.median(profiles[j].chroma, axis=0), axis=1) for j in (i ^ 2, i ^ 3)
            ]
            votes.append(float(np.mean(new + 2 < old)))
        event['chroma_votes'] = votes
        return min(votes) >= 0.65

    def reciprocal(self, a, b, pos, event):
        """Try both exits at a gap, keeping whichever side has reliable owners."""
        z, w = self.seq[a], self.seq[b]
        i, j = z[pos - 1 : pos + 1]
        # A synchronized cut at the first return preserves observations up to
        # the occlusion. If that step is infeasible use the closest viable cut.
        lo, hi = np.searchsorted(self.ts[w], self.ts[[i, j]])
        if lo == 0 or hi >= len(w) or self.ts[w[hi]] > self.ts[j] + 0.25:
            return
        split = None
        for n in range(hi, max(lo - 1, 0), -1):
            if self.step(i, w[n]) and self.step(w[n - 1], j):
                split = n
                break
        if split is None:
            return
        l, r = w[split - 1 : split + 1]
        if abs(self.ts[j] - self.ts[r]) > 0.25 or min(self.ts[z[-1]], self.ts[w[-1]]) - self.ts[j] < 0.5:
            return
        # A cropped foot can move the estimated separation even during
        # visible contact. No exception to the two physical step gates above.
        overlap = self.frame[i] == self.frame[l] and _coverage(self.box[[i]], self.box[[l]])[0] > 0.3
        if np.linalg.norm(self.xy[j] - self.xy[r]) > 2 or (not overlap and np.linalg.norm(self.xy[i] - self.xy[l]) > 2):
            return
        za = z[max(0, pos - 45) : pos + 45]
        wb = w[max(0, split - 45) : split + 45]
        _, u, v = np.intersect1d(self.frame[za], self.frame[wb], return_indices=True)
        contact = (self.ts[za[u]] >= self.ts[i] - 0.45) & (self.ts[za[u]] <= self.ts[j] + 0.45)
        if not contact.any():
            return
        event['coverage'] = float(_coverage(self.box[za[u[contact]]], self.box[wb[v[contact]]]).max())
        if event['coverage'] < 0.3:
            return
        left, right = z[:pos], w[:split]
        prefix = False
        prior = None
        shared_gap = (
            self.team[i] != self.team[l]
            and overlap
            and abs(self.ts[j] - self.ts[r]) <= 0.08
            and self.ts[j] - self.ts[i] >= 0.3
        )
        if self.team[i] != self.team[l] and not shared_gap:
            # Never exchange two established teams. Only a brief, mislabeled
            # start *inside* a raw track can be reclaimed by its own prefix.
            prior = self.previous.get(b)
            if (
                prior is None
                or prior in self.reserved
                or prior == a
                or self.role[self.seq[prior][-1]] not in ('player', 'goalkeeper')
                or self.ts[j] - self.ts[self.seq[prior][0]] > 3
                or np.unique(self.frag[self.seq[prior]]).size != 1
                or np.any(self.raw[self.seq[prior]] != self.raw[right[0]])
                or max(self.ts[j] - self.ts[z[0]], self.ts[j] - self.ts[w[0]]) > 1.2
                or min(self.ts[z[-1]], self.ts[w[-1]]) - self.ts[j] < 3
                or self.team[self.seq[prior][-1]] != self.team[j]
                or not self.step(self.seq[prior][-1], right[0])
            ):
                return
            right = np.r_[self.seq[prior], right]
            prefix = True
        elif self.role[i] == self.role[l]:
            prefix = len(left) + len(right) < len(z) + len(w) - len(left) - len(right)
        profiles = [
            self.profile(seq, past) for seq, past in [(left, True), (right, True), (z[pos:], False), (w[split:], False)]
        ]
        if any(p is None for p in profiles):
            return
        x, y, c, d = profiles
        ac, bd, ad, bc = (_match(u, v) for u, v in [(x, c), (y, d), (x, d), (y, c)])
        gains = [ad['cosine'] - ac['cosine'], bc['cosine'] - bd['cosine']]
        shirt_gain = ac['shirt'] + bd['shirt'] - ad['shirt'] - bc['shirt']
        event.update(
            at=float(self.ts[i]),
            frames=self.frame[[i, l, j, r]].tolist(),
            original=[ac, bd],
            alternative=[ad, bc],
            reid_gain=gains,
            shirt_gain=shirt_gain,
            prior=prior,
        )
        if shared_gap:
            event['mode'] = 'field_pair'
            if not self.field_team(a, b, self.ts[i], profiles, event):
                event['reason'] = 'team_conflict'
                return
            if not (
                min(gains) > 0.01
                and min(ad['cosine'], bc['cosine']) >= 0.85
                and min(_distance(ac) - _distance(ad), _distance(bd) - _distance(bc)) > 2
                and min(p.samples for p in profiles) >= 8
            ):
                return
            event['field_owner'] = a
            event['verified_team'] = self.team[l]
        elif prior is not None:
            # Distinct shirt colors on both sides, with the original raw
            # predecessor supporting the new long-term team assignment.
            if not (
                min(ac['shirt'], bd['shirt']) >= 40
                and max(ad['shirt'], bc['shirt']) <= 20
                and min(ad['cosine'], bc['cosine']) >= 0.74
                and bc['cosine'] >= 0.86
                and sum(gains) > 0.1
            ):
                return
        elif not (
            min(gains) > 0.005
            and sum(gains) > 0.09
            and min(ad['cosine'], bc['cosine']) >= 0.77
            and shirt_gain > 6
            and max(ad['shirt'], bc['shirt']) < 18
            and max(_distance(ac), _distance(bd)) >= 26
        ):
            return
        moves = {a: (b, z[:pos]), b: (a, w[:split])} if prefix else {a: (b, z[pos:]), b: (a, w[split:])}
        if prior is not None:
            moves[prior] = (a, self.seq[prior])
        event.update(mode='raw_prefix' if prior is not None else event['mode'], prefix=prefix, tracks=sorted(moves))
        return _Change(event, moves, sum(gains) + shirt_gain / 100)

    def crowd(self, k, pos, event):
        """A goalkeeper leaps out of a pile-up. Search closed exchange cycles.

        K takes the exit of B, B takes C, and D recovers the false exit of K.
        In a simple rotation C == D. In the presence of a duplicate, C's
        overlapping prefix and the residual boxes of D must also fit together.
        """
        z = self.seq[k]
        head, tail = z[:pos], z[pos:]
        i, j = head[-1], tail[0]
        if self.clean[i] and self.clean[j]:
            return
        before, after = self.profile(head, True), self.profile(tail, False)
        if before is None or after is None:
            return
        direct = _match(before, after)
        if _distance(direct) < 35 or direct['cosine'] > 0.82:
            return
        event.update(original=[direct], at=float(self.ts[i]), frames=self.frame[[i, j]].tolist())
        links = {}
        for candidate in self.near(i, j):
            w = self.seq[candidate]
            if self.team[w[0]] != self.team[i] or self.role[w[0]] != 'player':
                continue
            n = np.searchsorted(self.ts[w], self.ts[j])
            if not 0 < n < len(w) or self.ts[w[n]] - self.ts[w[n - 1]] > self.limit:
                continue
            pre, post = w[:n], w[n:]
            links[candidate] = (pre, post, self.profile(pre, True), self.profile(post, False))
        proposals = []
        for b, d in permutations(links, 2):
            b0, b1, pb, qb = links[b]
            d0, d1, pd, _ = links[d]
            if pb is None or qb is None or pd is None or not self.step(i, b1[0]) or not self.step(d0[-1], j):
                continue
            ab, da = _match(before, qb), _match(pd, after)
            if not (
                ab['cosine'] >= 0.76
                and da['cosine'] >= 0.80
                and min(ab['cosine'], da['cosine']) > direct['cosine'] + 0.06
                and max(_distance(ab), _distance(da)) < min(26, 0.65 * _distance(direct))
            ):
                continue
            for c, (_, exit_c, _, qc) in links.items():
                if c == b or qc is None or not self.step(b0[-1], exit_c[0]):
                    continue
                bc = _match(pb, qc)
                bb = _match(pb, qb)
                if _distance(bc) > 19 or bc['cosine'] < 0.62 or _distance(bb) - _distance(bc) < 15:
                    continue
                moves = {k: (d, tail), b: (k, b1), c: (b, exit_c)}
                extra = {}
                if c != d:
                    prefix = links[c][0]
                    residue = self.duplicate(head, prefix, d1, tail, b1)
                    if residue is None:
                        continue
                    moves[d] = (c, residue)
                    extra['residual_frames'] = self.frame[residue].tolist()
                cost = sum(_distance(m) / 60 + 1 - m['cosine'] for m in (ab, bc, da))
                proposals.append(
                    _Change(
                        dict(
                            event,
                            mode='crowd',
                            tracks=sorted(moves),
                            alternative=[ab, bc, da],
                            cycle=[k, b, c, d],
                            cost=cost,
                            **extra,
                        ),
                        moves,
                        1 / (1 + cost),
                    )
                )
        if len(proposals) > 1:
            event['reason'] = 'ambiguous_cycle'
            return
        if proposals:
            return proposals[0]

    def duplicate(self, head, prefix, short, tail, exit_b):
        # Keep a weak extra track only if it duplicates the keeper on entry
        # and overlaps its new exit. Never use a full player's path as filler.
        if self.clean[prefix].mean() > 0.2 or self.ts[prefix[-1]] - self.ts[prefix[0]] > 4:
            return
        _, a, b = np.intersect1d(self.frame[head], self.frame[prefix], return_indices=True)
        if len(a) < 5 or np.mean(_coverage(self.box[head[a]], self.box[prefix[b]]) > 0.65) < 0.5:
            return
        # The field player can still be correctly observed in holes in the
        # keeper's new sequence. Preserve these frames, in chronological order.
        n = np.searchsorted(self.ts[short], self.ts[tail[0]] + 0.2)
        rest = short[n:]
        if not 1 <= len(rest) <= 2 or self.clean[rest].any() or self.ts[rest[-1]] - self.ts[tail[0]] > 0.8:
            return
        if not self.step(prefix[-1], rest[0]) or np.intersect1d(self.frame[short[:n]], self.frame[tail]).size:
            return
        _, a, b = np.intersect1d(self.frame[rest], self.frame[exit_b], return_indices=True)
        if len(a) != len(rest):
            return
        small, other = self.box[rest[a]], self.box[exit_b[b]]
        overlap = _coverage(small, other)
        # A cropped strip of the shorts can stick out below both occluded
        # torsos. Require a substantially smaller, weak detection in that case.
        area = np.prod(small[:, 2:] - small[:, :2], axis=1)
        full = np.prod(other[:, 2:] - other[:, :2], axis=1)
        partial = (area < 0.25 * full) & (self.rows['conf'].to_numpy()[rest[a]] < 0.5) & (overlap > 0.3)
        if np.all((overlap > 0.65) | partial):
            return rest

    def propose(self, journal):
        for k, z in self.seq.items():
            if k in self.reserved or self.role[z[0]] != 'goalkeeper' or self.team[z[0]] is None or len(z) < 12:
                continue
            gaps = np.diff(self.ts[z])
            jump = (
                np.linalg.norm(np.diff(self.xy[z], axis=0), axis=1)
                > gaps * self.v.max_physical_speed + POSITION_TOLERANCE_M
            )
            for n in np.flatnonzero(((gaps >= 0.2) | jump) & (gaps > 0) & (gaps <= self.limit)):
                i, j = z[n : n + 2]
                if not (self.inside[i] and self.inside[j] and np.isfinite(self.xy[[i, j]]).all()):
                    continue
                if min(self.xy[i, 0], self.v.length_m - self.xy[i, 0]) > self.v.length_m / 4:
                    continue
                if gaps[n] >= 0.2:
                    for b in self.near(i, j):
                        e = dict(mode='reciprocal', tracks=[k, b], reason='weak_evidence')
                        proposal = self.reciprocal(k, b, n + 1, e)
                        if 'at' in e:
                            journal.append(e)
                        if proposal:
                            yield proposal
                if jump[n]:
                    e = dict(
                        mode='crowd',
                        tracks=[k],
                        reason='weak_evidence',
                        jump_m=float(np.linalg.norm(self.xy[i] - self.xy[j])),
                    )
                    proposal = self.crowd(k, n + 1, e)
                    if 'at' in e:
                        journal.append(proposal.event if proposal else e)
                    if proposal:
                        yield proposal

    def validate(self, paths, event, previous):
        edges = []
        for owner, z in paths.items():
            if not len(z):
                continue
            if np.any(np.diff(self.ts[z]) <= 0) or np.any(np.diff(self.frame[z]) <= 0):
                return 'overlap'
            for m in np.flatnonzero((np.diff(self.ids[z]) != 0) | (np.diff(self.rank[z]) != 1)):
                i, j = z[m : m + 2]
                edge = self.step(i, j)
                if not edge:
                    return 'speed_or_bench'
                edge['owner'] = owner
                if not self.camera.continuous(self.frame[[i, j]], self.ts[[i, j]], edge, False):
                    return 'camera_cut'
                if previous[i] != previous[j]:
                    edges.append(edge)
        event['edges'] = edges
        trial = pl.concat(
            [self.rows[z].with_columns(track_id=pl.lit(k, dtype=pl.Int32)) for k, z in paths.items() if len(z)]
        )
        if not _valid(trial, self.v):
            return 'projection'
        return 'accepted'

    def apply(self, proposals):
        ids = self.ids.copy()
        paths = self.seq.copy()
        touched = set()
        field_teams = {}
        taken = np.zeros(len(ids), bool)
        for proposal in sorted(proposals, key=lambda x: (-x.score, x.event['at'], x.event['tracks'])):
            e, moves = proposal.event, proposal.moves
            tracks = e['tracks']
            if set(tracks).intersection(field_teams) or ('field_owner' in e and touched.intersection(tracks)):
                e['reason'] = 'competing_cut'
                continue
            if any(taken[z].any() or np.any(ids[z] != k) for k, (_, z) in moves.items()):
                e['reason'] = 'competing_cut'
                continue
            current = np.concatenate([paths[k] for k in tracks])
            proposal_ids = ids.copy()
            for dest, z in moves.values():
                proposal_ids[z] = dest
            changed = {k: np.sort(current[proposal_ids[current] == k]) for k in tracks}
            e['reason'] = self.validate(changed, e, ids)
            if e['reason'] != 'accepted':
                continue
            e['moves'] = [
                dict(
                    source=k, owner=dest, first=int(self.frame[z[0]]), last=int(self.frame[z[-1]]), observations=len(z)
                )
                for k, (dest, z) in sorted(moves.items())
            ]
            for _, z in moves.values():
                taken[z] = True
            touched.update(tracks)
            if 'field_owner' in e:
                field_teams[e['field_owner']] = e['verified_team']
            ids = proposal_ids
            paths.update(changed)
        if not touched:
            return self.rows
        # Preserve the owner's existing automatic team and role. A clean
        # majority on the borrowed exit cannot implicitly change the owner.
        for k in touched:
            if not len(paths[k]):
                paths.pop(k)
        out = _materialize(self, self.rows, paths, ids, touched)
        owners = {k: int(self.seq[k][0]) for k in touched}
        teams, roles = out['team'].to_numpy().copy(), out['role'].to_numpy().copy()
        for k, i in owners.items():
            if k in paths:
                teams[paths[k]], roles[paths[k]] = self.team[i], self.role[i]
                if k in field_teams:
                    teams[paths[k]], roles[paths[k]] = field_teams[k], 'player'
        return out.with_columns(team=pl.Series(teams, dtype=pl.String), role=pl.Series(roles, dtype=pl.String))


def repair_keepers(rows, venue, features, kit, registration, motion):
    """Return all observations once, plus the evidence for each decision."""
    if (
        rows.is_empty()
        or features is None
        or kit is None
        or registration is None
        or venue.H is None
        or not venue.frame_width
        or not venue.frame_height
    ):
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    view = _Court(rows, venue, features, kit, registration, motion)
    journal = []
    proposals = list(view.propose(journal))
    return view.apply(proposals).sort('frame_id', 'track_id'), journal
