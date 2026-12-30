"""V47: resolve keeper occupancy at observation boundaries, after association.

All evidence comes from the same frozen V46 pass. An interval is a role,
never a new track, a new motion edge or a roster assignment.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.keeper_recovery import _references
from aifootball.perception.keeper_roles import _observations, _paths


@dataclass(frozen=True)
class _Query:
    start: float
    end: float
    source: set
    kit: np.ndarray
    embedding: np.ndarray

    def separate(self, other):
        return other.separate(self)


@dataclass
class _Proposal:
    rows: np.ndarray
    team: str
    reason: str
    scores: dict
    displaced: np.ndarray | None = None


def _change_point(features, colors):
    """Two contiguous populations, each supported by four independent crops.

    The between-group sum of squares favours a persistent change over a
    single bad frame. The two sides still need opposite gallery decisions.
    """
    n = len(features)
    cuts = np.arange(4, n - 3)
    if not len(cuts):
        return None
    samples = np.column_stack((features, colors.reshape(n, -1) / 130))
    total = np.cumsum(samples, axis=0, dtype=np.float64)
    residual = total[cuts - 1] - cuts[:, None] * total[-1] / n
    score = np.sum(residual**2, axis=1) / (cuts * (n - cuts))
    return int(cuts[score.argmax()])


class _Timeline:
    def __init__(self, rows, venue, features, kit, registration, observations, ends, bank):
        self.features, self.kit, self.ends, self.bank = features, kit, ends, bank
        self.ids = rows['track_id'].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.ts = rows['ts'].to_numpy()
        self.raw = rows['raw_track_id'].to_numpy()
        self.role = rows['role'].to_numpy()
        self.team = rows['team'].to_numpy()
        self.samples = rows['_sample'].to_numpy()
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy()
        x, y, _ = observations
        self.xy = np.column_stack((x, y))
        self.right = x >= venue.length_m / 2
        self.distance = np.hypot(np.minimum(x, venue.length_m - x), y - venue.width_m / 2)
        good = registration.filter(pl.col('status') == 'ok')['frame_id'].to_numpy()
        self.valid = (
            rows['in_pitch'].fill_null(False).to_numpy() & np.isin(self.frame, good) & np.isfinite(self.distance)
        )
        self.clean = self.valid & (rows['visibility'].to_numpy() == 'clean')
        self.occluded = rows['visibility'].to_numpy() == 'occluded'
        order = np.lexsort((self.frame, self.ts, self.ids))
        self.groups = {int(self.ids[z[0]]): z for z in np.split(order, np.flatnonzero(np.diff(self.ids[order])) + 1)}
        self.crossings = []
        self.protected = set()
        self.busy = {}
        for t in 'AB':
            used = np.flatnonzero((self.role == 'goalkeeper') & (self.team == t))
            self.busy[t] = dict(zip(self.frame[used], used, strict=True))

    def evidence(self, z):
        """Exclude the entire source ID, including any disjoint raw parts."""
        q = z[self.clean[z]]
        ix = self.samples[q]
        _, vectors = self.features.take(ix)
        if not len(vectors):
            return None
        mean = vectors.mean(axis=0)
        norm = np.linalg.norm(mean)
        color = np.median(self.kit[ix], axis=0)
        if not np.isfinite(color).all() or not np.isfinite(norm) or norm < 1e-6:
            return None
        full = self.groups[int(self.ids[z[0]])]
        query = _Query(self.ts[full[0]], self.ts[full[-1]], set(self.raw[full]), color, mean / norm)
        scores = self.bank.evaluate(query)
        if scores:
            scores.update(clean=len(q), samples=len(vectors))
        return scores

    def defense(self, z):
        valid = z[self.valid[z]]
        if not len(valid):
            return None
        right = self.right[valid]
        if 0.05 < right.mean() < 0.95:
            return None
        return self.ends.team(bool(right.mean() >= 0.5), self.ts[z[0]], self.ts[z[-1]])

    def mixed(self, z):
        q = z[self.clean[z]]
        keys, vectors = self.features.take(self.samples[q])
        cut = _change_point(vectors, self.kit[keys])
        if cut is None:
            return None
        # The feature bank can be sparse and its keys need not be chronological.
        support = q[np.isin(self.samples[q], keys)]
        a = z[self.ts[z] <= self.ts[support[cut - 1]]]
        b = z[self.ts[z] >= self.ts[support[cut]]]
        first, second = self.evidence(a), self.evidence(b)
        if not first or not second:
            return None
        for part, keeper, field in ((a, first, second), (b, second, first)):
            team = keeper['proposal']
            votes = keeper['votes'][team]
            if (
                field['field_margin'] > -7
                or keeper['field_margin'] < 7
                or keeper['rival_margin'] < 15
                or votes[1]['cost'] > 20
                or votes[0]['cosine'] < 0.95
                or self.defense(part) != team
                or (self.distance[part] < 4).mean() < 0.5
            ):
                continue
            # A brief raw piece at the cut can itself straddle the exchange.
            edge = part[-1] if part is a else part[0]
            raw = self.raw[edge]
            if np.any(self.raw[b if part is a else a] == raw):
                trimmed = part[self.raw[part] != raw]
                if len(trimmed) >= 0.85 * len(part):
                    part = trimmed
            if part is b:
                # A goalkeeper running back can change scale well after
                # contact. Extend towards the contact in supported blocks.
                for stop in range(cut, 3, -4):
                    block = support[stop - 4 : stop]
                    if self.distance[block].max() > 5.2 or self.ts[block[-1]] - self.ts[block[0]] > 2:
                        break
                    local = self.evidence(block)
                    if (
                        not local
                        or local['proposal'] != team
                        or local['field_margin'] < 5
                        or local['votes'][team][1]['cost'] > 32
                    ):
                        break
                    part = z[self.ts[z] >= self.ts[block[0]]]
            keeper.update(other_margin=field['field_margin'], other_samples=field['samples'])
            return _Proposal(part, team, 'separated_roles', keeper)
        return None

    def short(self, z):
        # Even one clean vector may corroborate a very distinctive uniform
        # at the defended goal. Require three independent positive votes.
        if (
            len(z) < 6
            or self.ts[z[-1]] - self.ts[z[0]] > 2.5
            or np.mean(self.valid[z] & (self.distance[z] < 3.4)) < 0.85
        ):
            return None
        team = self.defense(z)
        if not team or not (e := self.evidence(z)) or e['proposal'] != team:
            return None
        votes = e['votes'][team]
        if (
            e['saturation'] >= 18
            and e['shirt_margin'] >= 15
            and e['chroma_error'] <= 6
            and e['field_margin'] >= 25
            and e['rival_margin'] >= 25
            and votes[1]['cost'] <= 32
            and votes[0]['cosine'] > 0.8
        ):
            return _Proposal(z, team, 'short_at_goal', e)
        return None

    def covered(self, z):
        """Resolve a fully hidden glimpse only between two geometric anchors.

        An occluded prefix of an established keeper stops at a gap. A second
        box is still at the keeper's position after the foreground player
        has moved away. No appearance from the occlusion is used.
        """
        if not 3 <= len(z) <= 10 or not self.occluded[z].all() or not self.valid[z].all() or self.distance[z].max() > 3:
            return None
        team = self.defense(z)
        if not team:
            return None
        rival = np.array([self.busy[team].get(f, -1) for f in self.frame[z]])
        if np.any(rival < 0) or len(np.unique(self.ids[rival])) != 1:
            return None
        incumbent = self.groups[int(self.ids[rival[0]])]
        n = int(np.searchsorted(self.ts[incumbent], self.ts[z[-1]], side='right'))
        prefix = incumbent[:n]
        if (
            n >= len(incumbent)
            or not self.occluded[prefix].all()
            or self.ts[z[-1]] - self.ts[prefix[0]] > 0.4
            or not 0.15 < self.ts[incumbent[n]] - self.ts[z[-1]] <= 0.4
        ):
            return None
        after = incumbent[n:]
        confirmed = after[self.clean[after]]
        if len(confirmed) < 12 or self.ts[confirmed[5]] - self.ts[z[-1]] > 1:
            return None
        e = self.evidence(after)
        if not e or e['proposal'] != team or e['field_margin'] < 18 or e['rival_margin'] < 18:
            return None
        anchor = np.median(self.xy[confirmed[:6]], axis=0)
        dist = np.linalg.norm(self.xy[z] - anchor, axis=1)
        old = np.linalg.norm(self.xy[rival] - anchor, axis=1)
        if dist.max() > 0.55 or np.min(old - dist) < 0.35:
            return None
        # A separate path must bracket this exact gap. Its early clean
        # observations must independently support the same keeper.
        for other in self.crossings:
            left = other[self.ts[other] < self.ts[z[0]]]
            right = other[self.ts[other] > self.ts[z[-1]]]
            if not len(left) or not len(right) or len(left) + len(right) != len(other):
                continue
            if self.ts[z[0]] - self.ts[left[-1]] > 0.1 or self.ts[right[0]] - self.ts[z[-1]] > 0.1:
                continue
            prior = left[self.clean[left]]
            if len(prior) < 6 or self.ts[z[0]] - self.ts[prior[-1]] > 1:
                continue
            before = self.evidence(left)
            if not before or before['proposal'] != team or before['field_margin'] < 18:
                continue
            if np.linalg.norm(np.median(self.xy[prior[-6:]], axis=0) - anchor) > 1:
                continue
            e.update(
                anchor_before=int(self.ids[left[-1]]),
                anchor_after=int(self.ids[rival[0]]),
                distance_m=float(dist.max()),
                advantage_m=float(np.min(old - dist)),
                query_clean=0,
            )
            return _Proposal(z, team, 'bracketed_contact', e, rival)
        return None

    def candidate(self, z, path, prior):
        role = self.role[z[0]]
        if role == 'unknown':
            return self.short(z) or self.covered(z)
        if role != 'player' or not path:
            return None
        if path.zone >= 0.35 and path.core_s >= 1 and path.samples >= 8:
            if split := self.mixed(z):
                return split
        if prior.get('reason') in ('occupied_goal', 'competing_interval') and path.zone >= 0.5:
            team = prior['proposal']
            if self.defense(z) == team:
                # A few clean field crops after a long occlusion can
                # disappear in the full-track median. Keep the last clean
                # keeper anchor as the boundary in that case.
                q = z[self.clean[z]]
                positions, _ = self.features.take(self.samples[q])
                support = q[np.isin(self.samples[q], positions)]
                if len(support) >= 4 and self.ts[support[-2]] - self.ts[support[-3]] > 0.4:
                    end = self.evidence(support[-2:])
                    if end and end['field_margin'] < -8:
                        z = z[self.ts[z] <= self.ts[support[-3]]]
                return _Proposal(z, team, 'free_interval', prior.copy())
        # Dark uniforms also occur on the field. Only a clear joint win
        # with sustained presence in the goal mouth can disambiguate them.
        if path.front >= 0.6 and path.core_s >= 1 and path.samples >= 6 and path.defense == path.team:
            e = self.evidence(z)
            if e and e['proposal'] == path.team and e['field_margin'] >= 10 and e['rival_margin'] >= 20:
                votes = e['votes'][path.team]
                if votes[1]['cost'] < 12 and votes[0]['cosine'] > 0.93:
                    return _Proposal(z, path.team, 'close_reid', e)
        return None

    def tail(self, proposal, conflicts):
        """Release only a terminal role after an independently verified switch."""
        if not len(conflicts) or len(np.unique(self.ids[conflicts])) != 1:
            return None
        old = self.groups[int(self.ids[conflicts[0]])]
        z = proposal.rows
        if self.ts[old[-1]] > self.ts[z[-1]] or self.ts[z[0]] - self.ts[old[0]] < 3:
            return None
        if proposal.scores['field_margin'] < 20 or proposal.scores['rival_margin'] < 20:
            return None
        # Distinct people with simultaneous, spatially separate observations.
        joined = z[np.isin(self.frame[z], self.frame[conflicts])]
        if len(joined) < 5 or np.median(np.linalg.norm(self.xy[joined] - self.xy[conflicts], axis=1)) < 1.25:
            return None
        overlap = old[self.ts[old] >= self.ts[z[0]]]
        tail = old[self.ts[old] >= self.ts[z[0]] - 1]
        earlier = old[self.ts[old] < self.ts[z[0]] - 1]
        scores = [self.evidence(a) for a in (earlier, tail, overlap)]
        if any(not e or e['samples'] < 2 for e in scores):
            return None
        a, b, c = scores
        if (
            a['proposal'] == proposal.team
            and a['field_margin'] > 12
            and max(b['field_margin'], c['field_margin']) < -10
        ):
            proposal.scores.update(incumbent_margins=[e['field_margin'] for e in scores])
            return overlap
        return None

    def containment(self, rows, others):
        a, b = self.box[rows], self.box[others]
        overlap = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
        area = np.minimum((a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1))
        return overlap / np.maximum(1, area)

    def unconfirmed_field(self, proposal, take, blocked):
        """A blocked keeper candidate is not evidence for a second outfielder.

        Restrict abstention to the same raw path as an accepted interval.
        A clean stretch may contain a real exchange, so it needs independent
        confirmation of the keeper before we drop the field label.
        """
        z = proposal.rows
        indices = np.flatnonzero(~np.isin(z, take))
        if not len(indices):
            return None
        parts = []
        supported = np.unique(self.raw[take])
        for ix in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            part = z[ix]
            if not np.isin(self.raw[part], supported).all():
                continue
            overlap = ix[blocked[ix] >= 0]
            nested = (
                len(overlap)
                and self.ts[part[-1]] - self.ts[part[0]] <= 0.25
                and np.median(self.containment(z[overlap], blocked[overlap])) > 0.9
            )
            # One clean crop beside a nested box cannot identify a second player.
            if self.clean[part].sum() > int(nested):
                e = self.evidence(part)
                if not e or e['proposal'] != proposal.team or e['field_margin'] < 10 or e['rival_margin'] < 15:
                    continue
            parts.append(part)
        return np.concatenate(parts) if parts else None

    def assign(self, proposals):
        role, team = self.role.copy(), self.team.copy()
        log = []
        for proposal in sorted(proposals, key=lambda a: (-a.scores['field_margin'], int(self.ids[a.rows[0]]))):
            z, t = proposal.rows, proposal.team
            occupied = self.busy[t]
            blocked = np.array([occupied.get(f, -1) for f in self.frame[z]])
            conflicts = blocked[blocked >= 0]
            event = dict(
                track_id=int(self.ids[z[0]]),
                proposal=t,
                reason=proposal.reason,
                changed=False,
                conflicts=sorted({int(j) for j in self.ids[conflicts]}),
                intervals=[],
                evidence={
                    k: proposal.scores[k]
                    for k in (
                        'votes',
                        'field_margin',
                        'rival_margin',
                        'clean',
                        'samples',
                        'other_margin',
                        'anchor_before',
                        'anchor_after',
                        'query_clean',
                        'distance_m',
                        'advantage_m',
                    )
                    if k in proposal.scores
                },
            )
            log.append(event)
            released = proposal.displaced
            if released is None and len(conflicts) and np.all(self.role[conflicts] == 'goalkeeper'):
                released = self.tail(proposal, conflicts)
                if released is not None:
                    event.update(reason='terminal_exchange', incumbent_margins=proposal.scores['incumbent_margins'])
            # All or nothing on an exchange. An earlier, stronger proposal
            # may already have taken one of the disputed frames.
            if released is not None and (
                int(self.ids[released[0]]) in self.protected
                or not np.isin(conflicts, released).all()
                or any(occupied.get(self.frame[i]) != i for i in released)
            ):
                event.update(reason='protected_incumbent')
                continue
            free = blocked < 0
            if released is not None:
                free |= np.isin(blocked, released)
            # Do not extend through the unobserved far edge of an occlusion.
            visible = z[self.clean[z]]
            if len(visible) and proposal.reason != 'short_at_goal':
                free &= (self.ts[z] >= self.ts[visible[0]] - 0.16) & (self.ts[z] <= self.ts[visible[-1]] + 0.16)
            chunks = np.split(z, np.flatnonzero(np.diff(self.ts[z]) > 0.15) + 1)
            for part in (chunks[0], chunks[-1]):
                if len(part) <= 3 and self.occluded[part].all() and len(part) < len(z):
                    free[np.isin(z, part)] = False
            take = z[free]
            if proposal.reason == 'short_at_goal' and len(conflicts) > len(z) / 2:
                # A nested view can fill missed *detections* only. The
                # established track retains every measured observation.
                adjacent = z[blocked >= 0]
                if np.median(self.containment(adjacent, conflicts)) > 0.9 and self.clean[take].any():
                    event.update(reason='nested_view')
                else:
                    take = take[:0]
            elif proposal.reason != 'bracketed_contact':
                runs = np.split(
                    take, np.flatnonzero((np.diff(self.ts[take]) > 0.4) | (np.diff(np.flatnonzero(free)) > 1)) + 1
                )
                take = np.concatenate([a for a in runs if len(a) >= 5 and self.clean[a].any()] or [take[:0]])
            if not len(take):
                event.update(reason='no_supported_interval')
                continue
            if released is not None:
                # The incumbent keeps every measured frame for which the
                # candidate has no accepted replacement, including the
                # shoulders of a contested prefix or tail.
                released = released[np.isin(self.frame[released], self.frame[take])]
                if not len(released):
                    event.update(reason='no_replacement')
                    continue
                role[released] = 'unknown'
                team[released] = None
                self.protected.add(int(self.ids[released[0]]))
                for frame in self.frame[released]:
                    occupied.pop(frame, None)
            role[take] = 'goalkeeper'
            team[take] = t
            occupied.update(zip(self.frame[take], take, strict=True))
            event.update(changed=True, observations=len(take))
            uncertain = self.unconfirmed_field(proposal, take, blocked) if proposal.reason == 'free_interval' else None
            if uncertain is not None:
                role[uncertain] = 'unknown'
                team[uncertain] = None
                event['unconfirmed_field'] = len(uncertain)
            for selected in (take, released, uncertain):
                if selected is None:
                    continue
                tid = int(self.ids[selected[0]])
                group = self.groups[tid]
                idx = np.flatnonzero(np.isin(group, selected))
                for run in np.split(group[idx], np.flatnonzero(np.diff(idx) > 1) + 1):
                    event['intervals'].append(
                        dict(
                            action='abstain'
                            if selected is uncertain
                            else 'release'
                            if selected is released
                            else 'assign',
                            track_id=tid,
                            first=int(self.frame[run[0]]),
                            last=int(self.frame[run[-1]]),
                            observations=len(run),
                            old_team=self.team[run[0]],
                            old_role=self.role[run[0]],
                            team=team[run[0]],
                            role=role[run[0]],
                        )
                    )
        # A leading None makes Polars infer Object from a NumPy object array.
        return pl.Series('role', role, dtype=pl.String), pl.Series('team', team.tolist(), dtype=pl.String), log


def refine_keeper_intervals(rows, venue, features, kit, registration, motion, keeper_roles, recovery):
    if rows.is_empty() or features is None or kit is None or registration is None or venue.H is None:
        return rows, []
    obs = _observations(rows, venue, registration)
    ends, paths = _paths(rows, venue, features, kit, registration, min_clean=10, observations=obs)
    mixed = {e['track_id'] for e in keeper_roles if e['reason'] == 'mixed_endpoints'}
    bank = _references([p for p in paths if p.id not in mixed])
    if not bank:
        return rows, []
    ctx = _Timeline(rows, venue, features, kit, registration, obs, ends, bank)
    ctx.crossings = [ctx.groups[i] for i in sorted(mixed) if i in ctx.groups]
    reserved = {int(t) for e in motion if e['reason'] != 'accepted' for t in (e['root'], *e.get('tracks', []))}
    ctx.protected = reserved.copy()
    reserved.update(e['track_id'] for e in keeper_roles if e['original_role'] == 'goalkeeper')
    by_id = {p.id: p for p in paths}
    previous = {e['track_id']: e for e in recovery}
    proposals = []
    for i, z in ctx.groups.items():
        if i not in reserved and (proposal := ctx.candidate(z, by_id.get(i), previous.get(i, {}))):
            proposals.append(proposal)
    if not proposals:
        return rows, []
    role, team, log = ctx.assign(proposals)
    return rows.with_columns(role, team), log
