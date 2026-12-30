"""V49: attach automatic roles to existing observations, after all identity edits.

Read from one immutable timeline. New assignments cannot vote in the gallery
or serve as temporal anchors. The only exception to incumbent priority is a
verified jump onto a duplicate field box, with a stationary keeper still there.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.keeper_intervals import _Timeline
from aifootball.perception.keeper_recovery import _references
from aifootball.perception.keeper_roles import _observations, _paths


@dataclass
class _Claim:
    rows: np.ndarray
    team: str
    reason: str
    evidence: dict


def _stationary(points, center, radius):
    return np.percentile(np.linalg.norm(points - center, axis=1), 90) <= radius


def _appearance(e, team):
    own = e['votes'][team]
    other = e['votes']['B' if team == 'A' else 'A']
    return dict(
        samples=e['samples'],
        cosine=own[0]['cosine'],
        cost=own[1]['cost'],
        field_margin=e['votes']['field'][0]['cost'] - own[0]['cost'],
        rival_margin=other[0]['cost'] - own[0]['cost'],
        references=[s['track'] for s in own],
    )


class _Context:
    def __init__(self, ctx, reserved):
        self.c = ctx
        self.reserved = reserved
        self.anchors = {}
        for team in 'AB':
            z = np.flatnonzero(ctx.clean & (ctx.role == 'goalkeeper') & (ctx.team == team))
            z = z[~np.isin(ctx.ids[z], sorted(reserved))]
            self.anchors[team] = z[np.lexsort((ctx.ids[z], ctx.frame[z], ctx.ts[z]))]
        self.aspect = (ctx.box[:, 2] - ctx.box[:, 0]) / np.maximum(ctx.box[:, 3] - ctx.box[:, 1], 1)

    def similarity(self, a, b):
        def centroid(z):
            _, vectors = self.c.features.take(self.c.samples[z])
            if not len(vectors):
                return None
            mean = vectors.mean(axis=0)
            norm = np.linalg.norm(mean)
            return mean / norm if np.isfinite(norm) and norm > 1e-6 else None

        x, y = centroid(a), centroid(b)
        return float(x @ y) if x is not None and y is not None else 0.0

    def neighbors(self, z, team):
        c = self.c
        refs = self.anchors[team]
        start, end = c.ts[z[0]], c.ts[z[-1]]
        left = np.searchsorted(c.ts[refs], start)
        right = np.searchsorted(c.ts[refs], end, side='right')
        result = {}
        for key, edge, ref in [
            ('before', z[0], refs[max(0, left - 25) : left][::-1]),
            ('after', z[-1], refs[right : right + 25]),
        ]:
            if not len(ref):
                continue
            j = ref[0]
            gap = float(abs(c.ts[j] - c.ts[edge]))
            if gap > 8 or c.ends.team(False, min(start, c.ts[j]), max(end, c.ts[j])) is None:
                continue
            ref = ref[(c.ids[ref] == c.ids[j]) & (abs(c.ts[ref] - c.ts[j]) <= 2)]
            d = float(np.linalg.norm(c.xy[j] - c.xy[edge]))
            if np.isfinite(d):
                result[key] = dict(
                    track=int(c.ids[j]), gap_s=gap, distance_m=d, cosine=self.similarity(z[c.clean[z]], ref)
                )
        return result

    def classify(self, z, team, defended, dist, e):
        c = self.c
        sides = self.neighbors(z, team)
        metrics = dict(distance_m=dist, anchors=sides)
        if e:
            metrics.update(_appearance(e, team))

        def claim(reason):
            return _Claim(z, team, reason, metrics)

        both = len(sides) == 2
        if not defended:
            # Through midfield, both adjacent keepers must agree on team,
            # appearance and physically reachable endpoints.
            if (
                e
                and both
                and metrics['samples'] >= 10
                and metrics['cosine'] > 0.9
                and metrics['field_margin'] >= 15
                and metrics['rival_margin'] >= 25
                and all(
                    a['cosine'] > 0.8 and a['gap_s'] <= 5 and a['distance_m'] <= 0.6 + 6 * a['gap_s']
                    for a in sides.values()
                )
            ):
                return claim('midfield_return')
            return None
        if (
            c.role[z[0]] == 'unknown'
            and c.valid[z].all()
            and c.ts[z[-1]] - c.ts[z[0]] <= 2
            and c.distance[z].max() < 3
            and both
            and all(a['distance_m'] <= 0.8 and a['gap_s'] <= 1 for a in sides.values())
            and (not e or (metrics['field_margin'] > 10 and metrics['rival_margin'] >= 0))
        ):
            return claim('bracketed_goal')
        if not e:
            return None
        samples, sim, cost = metrics['samples'], metrics['cosine'], metrics['cost']
        field, rival = metrics['field_margin'], metrics['rival_margin']
        if dist < 3.5 and samples >= 3 and sim > 0.85 and field >= 15 and rival >= -3 and cost <= 38:
            return claim('distinct_kit')
        if (
            dist < 2.5
            and sim > 0.8
            and field >= 6
            and rival >= -6
            and any(a['distance_m'] <= 0.2 and a['gap_s'] <= 0.2 and a['cosine'] > 0.88 for a in sides.values())
        ):
            return claim('adjacent_keeper')
        if (
            dist < 5.5
            and np.median(self.aspect[z]) > 1.15
            and samples >= 5
            and field > 4
            and sim > 0.8
            and rival > 10
            and any(a['distance_m'] < 1 and a['gap_s'] <= 2 for a in sides.values())
        ):
            return claim('low_pose')
        if dist >= 5.5 or sim <= 0.9 or rival <= 30 or cost > 20:
            return None
        # Similar dark uniforms: require persistent support, or close
        # agreement with a known keeper next to a short observation.
        dt = np.diff(c.ts[z])
        seconds = dt[(dt > 0) & (dt <= 0.16)].sum()
        if samples >= 25 and seconds >= 7 and field > -2:
            metrics['observed_s'] = float(seconds)
            return claim('sustained_presence')
        if (
            dist < 3
            and samples >= 3
            and field > 4
            and cost < 17
            and any(a['distance_m'] < 0.5 and a['gap_s'] <= 3 and a['cosine'] > 0.9 for a in sides.values())
        ):
            return claim('local_match')
        return None

    def supported(self, z):
        """Limit a hidden edge to its last stable footpoint.

        A run with no clean samples needs a supported run on *both* sides
        and must stay near an adjacent measurement on its own raw path.
        A short interruption does not itself justify extending the role.
        """
        c = self.c
        ts = c.ts[z]
        cuts = np.flatnonzero((np.diff(ts) > 0.15) | (np.diff(c.raw[z]) != 0)) + 1
        supported = np.zeros(len(z), bool)
        for part in np.split(np.arange(len(z)), cuts):
            visible = part[c.clean[z[part]]]
            if not len(visible):
                continue
            end = part[-1] + 1
            if end < len(z) and c.raw[z[end - 1]] != c.raw[z[end]] and ts[end] - ts[end - 1] <= 0.15:
                anchor = visible[-1]
                rest = part[part > anchor]
                near = np.linalg.norm(c.xy[z[rest]] - c.xy[z[anchor]], axis=1) <= 0.6
                stable = c.valid[z[rest]] & near & (ts[rest] - ts[anchor] <= 1.0)
                end = anchor + 1 + int(np.logical_and.accumulate(stable).sum())
            supported[part[0] : end] = True
        missing = np.flatnonzero(~supported)
        if not len(missing):
            return z
        for part in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
            left, right = part[0] - 1, part[-1] + 1
            if (
                left < 0
                or right >= len(z)
                or ts[right] - ts[left] > 2
                or not c.valid[z[part]].all()
                or np.max(np.diff(ts[left : right + 1])) > 0.5
            ):
                continue
            for edge in (z[left], z[right]):
                if (
                    np.all(c.raw[z[part]] == c.raw[edge])
                    and np.max(np.linalg.norm(c.xy[z[part]] - c.xy[edge], axis=1)) <= 0.6
                ):
                    supported[part] = True
                    break
        return z[supported]

    def candidates(self):
        c = self.c
        claims = []
        hidden = []
        for i, z in c.groups.items():
            if (
                i in self.reserved
                or len(z) < 10
                or c.role[z[0]] not in ('player', 'unknown')
                or c.valid[z].sum() < 10
                or not np.isfinite(c.distance[z]).all()
            ):
                continue
            dist = float(np.median(c.distance[z]))
            defended = c.defense(z)
            if defended and dist >= 5.5:
                continue
            if c.ts[z[-1]] - c.ts[z[0]] > 2 and c.valid[z].mean() < 0.35:
                continue
            if (
                c.role[z[0]] == 'unknown'
                and dist < 5.5
                and np.median(self.aspect[z]) > 1.15
                and c.occluded[z].mean() > 0.8
                and defended
            ):
                hidden.append((z, defended))
                continue
            if not defended and (dist < 8 or len(z) < 40):
                continue
            e = c.evidence(z)
            team = defended or (e and e['proposal'])
            if not team:
                continue
            blocked = np.array([c.busy[team].get(f, -1) for f in c.frame[z]])
            shared = blocked >= 0
            if shared.mean() > 0.65:
                continue
            if shared.mean() > 0.1 and np.median(c.containment(z[shared], blocked[shared])) < 0.9:
                # A cut to a field player followed by persistent competition:
                # only the earlier run may be considered, on its own evidence.
                cuts = np.flatnonzero(np.diff(c.ts[z]) > 0.15) + 1
                if not len(cuts) or cuts[0] < 25 or shared[: cuts[0]].any():
                    continue
                prefix = z[: cuts[0]]
                after = z[cuts[0] : cuts[1] if len(cuts) > 1 else len(z)]
                head, tail = c.evidence(prefix), c.evidence(after)
                if (
                    head
                    and tail
                    and c.defense(prefix) == head['proposal'] == team
                    and head['field_margin'] > 25
                    and head['rival_margin'] > 20
                    and head['samples'] >= 6
                    and np.median(c.distance[prefix]) < 3
                    and tail['field_margin'] < -10
                ):
                    claims.append(
                        _Claim(
                            prefix,
                            team,
                            'before_contact',
                            dict(**_appearance(head, team), following_margin=tail['field_margin']),
                        )
                    )
                continue
            if not (proposal := self.classify(z, team, defended, dist, e)):
                continue
            if proposal.reason != 'bracketed_goal':
                proposal.rows = self.supported(z)
            if len(proposal.rows) >= 5:
                claims.append(proposal)
        # One hop only. An obscured, recumbent player must stay at the
        # same spot as an independently attributed fall. No crop is used.
        falls = [a for a in claims if a.reason == 'low_pose']
        for z, team in hidden:
            for a in falls:
                if a.team != team:
                    continue
                gap = c.ts[z[0]] - c.ts[a.rows[-1]]
                center = np.median(c.xy[a.rows[-10:]], axis=0)
                if (
                    0 < gap <= 1.5
                    and not any(f in c.busy[team] for f in c.frame[a.rows])
                    and c.ts[z[-1]] - c.ts[z[0]] <= 12
                    and c.valid[z].all()
                    and _stationary(c.xy[z], center, 0.6)
                    and not any(f in c.busy[team] for f in c.frame[z])
                ):
                    claims.append(
                        _Claim(
                            z, team, 'stationary_continuation', dict(previous=int(c.ids[a.rows[-1]]), gap_s=float(gap))
                        )
                    )
                    break
        return claims

    def handoffs(self):
        """A contact can carry a keeper ID onto a taller, departing player.

        Require a duplicate player box on both frames immediately after
        the jump, and two independent views back at the original stop.
        """
        c = self.c
        height = c.box[:, 3] - c.box[:, 1]
        for i, z in c.groups.items():
            if i in self.reserved or len(z) < 20 or c.role[z[0]] != 'goalkeeper':
                continue
            team = c.team[z[0]]
            jumps = (
                np.flatnonzero(
                    (height[z[1:]] > 1.55 * height[z[:-1]])
                    & (np.diff(c.ts[z]) <= 0.1)
                    & c.occluded[z[1:]]
                    & c.occluded[z[:-1]]
                )
                + 1
            )
            for cut in jumps:
                prior, tail = z[:cut], z[cut:]
                if (
                    team not in ('A', 'B')
                    or len(tail) < 4
                    or c.ts[tail[-1]] - c.ts[tail[0]] > 5
                    or c.distance[prior[-1]] > 3
                    or not c.valid[tail[0]]
                    or not c.valid[prior[-1]]
                ):
                    continue
                if np.any(np.diff(c.ts[tail]) > 0.15) or c.ends.team(False, c.ts[prior[-1]], c.ts[tail[-1]]) is None:
                    continue
                ref = prior[c.clean[prior] & (c.ts[tail[0]] - c.ts[prior] <= 2.5)]
                if len(ref) < 12:
                    continue
                center = np.median(c.xy[ref], axis=0)
                if (
                    not _stationary(c.xy[ref], center, 0.4)
                    or np.linalg.norm(c.xy[prior[-1]] - center) > 0.5
                    or not np.all(np.linalg.norm(c.xy[tail] - center, axis=1) > 0.85)
                ):
                    continue
                players = np.flatnonzero((c.role == 'player') & (c.team == team) & np.isin(c.frame, c.frame[tail[:2]]))
                if not len(players):
                    continue
                matched = tail[(c.frame[players] == c.frame[tail[1]]).astype(int)]
                duplicates = players[c.containment(matched, players) > 0.85]
                if (
                    len(duplicates) != 2
                    or len(set(c.ids[duplicates])) != 1
                    or len(set(c.frame[duplicates])) != 2
                    or int(c.ids[duplicates[0]]) in self.reserved
                ):
                    continue
                group = c.groups[int(c.ids[duplicates[0]])]
                if len(group) < 10 or group[-1] not in duplicates or not c.clean[group].any():
                    continue
                candidates = []
                for j, q in c.groups.items():
                    if (
                        j in self.reserved
                        or len(q) < 10
                        or c.role[q[0]] not in ('player', 'unknown')
                        or not c.ts[tail[0]] <= c.ts[q[0]] <= c.ts[tail[-1]]
                        or c.ts[q[-1]] > c.ts[tail[-1]] + 1
                        or c.defense(q) != team
                        or not _stationary(c.xy[q], center, 0.5)
                    ):
                        continue
                    if any(f in c.busy[team] and c.busy[team][f] not in tail for f in c.frame[q]):
                        continue
                    visible = q[c.clean[q]]
                    if len(visible) < 4 or not (e := c.evidence(q)):
                        continue
                    scores = _appearance(e, team)
                    cos = self.similarity(visible, ref)
                    if cos > 0.8 and scores['field_margin'] >= 5 and scores['rival_margin'] >= 20:
                        scores['prior_cosine'] = cos
                        scores.update(
                            previous=i,
                            field_track=int(c.ids[group[0]]),
                            height_ratio=float(height[tail[0]] / max(1, height[prior[-1]])),
                            cut_frame=int(c.frame[tail[0]]),
                            prior_clean=len(ref),
                            displacement_m=float(np.linalg.norm(c.xy[tail[0]] - center)),
                            return_m=float(np.median(np.linalg.norm(c.xy[q] - center, axis=1))),
                        )
                        candidates.append(_Claim(q, team, 'contact_return', scores))
                candidates.sort(key=lambda a: c.ts[a.rows[0]])
                if (
                    len(candidates) < 2
                    or max(a.evidence['prior_cosine'] for a in candidates) < 0.9
                    or any(
                        not 0 < c.ts[b.rows[0]] - c.ts[a.rows[-1]] <= 0.5 for a, b in zip(candidates, candidates[1:])
                    )
                    or sum(np.isin(c.frame[tail], np.concatenate([c.frame[a.rows] for a in candidates])))
                    < len(tail) * 0.6
                ):
                    continue
                yield tail, candidates
                break

    def apply(self, claims):
        c = self.c
        role, team = c.role.copy(), c.team.copy()
        log = []
        busy = {k: v.copy() for k, v in c.busy.items()}

        def record(event, z, action, new_role, t):
            if not len(z):
                return
            role[z], team[z] = new_role, t
            tid = int(c.ids[z[0]])
            full = c.groups[tid]
            ix = np.flatnonzero(np.isin(full, z))
            for part in np.split(full[ix], np.flatnonzero(np.diff(ix) > 1) + 1):
                event['intervals'].append(
                    dict(
                        track_id=tid,
                        action=action,
                        first=int(c.frame[part[0]]),
                        last=int(c.frame[part[-1]]),
                        observations=len(part),
                        old_role=c.role[part[0]],
                        old_team=c.team[part[0]],
                        role=new_role,
                        team=t,
                    )
                )

        def assign(a, rows):
            event = dict(
                track_id=int(c.ids[a.rows[0]]),
                team=a.team,
                reason=a.reason,
                evidence=a.evidence,
                observations=len(rows),
                changed=bool(len(rows)),
                intervals=[],
            )
            record(event, rows, 'assign', 'goalkeeper', a.team)
            busy[a.team].update(zip(c.frame[rows], rows, strict=True))
            log.append(event)
            return event

        taken = set()
        for tail, replacements in self.handoffs():
            occupied = busy[replacements[0].team]
            replacement_ids = {int(c.ids[a.rows[0]]) for a in replacements}
            overlaps = {occupied[f] for a in replacements for f in c.frame[a.rows] if f in occupied}
            if (
                taken & replacement_ids
                or not overlaps.issubset(set(tail))
                or any(occupied.get(c.frame[k]) != k for k in tail)
            ):
                continue
            taken.update(replacement_ids)
            for k in tail:
                del occupied[c.frame[k]]
            event = assign(replacements[0], replacements[0].rows)
            record(event, tail[:2], 'duplicate', 'unknown', None)
            record(event, tail[2:], 'field', 'player', replacements[0].team)
            for a in replacements[1:]:
                assign(a, a.rows)

        # Reserve all directly supported intervals before checking one-hop continuations.
        completed = set()
        for a in sorted(
            claims, key=lambda a: (a.reason == 'stationary_continuation', -len(a.rows), int(c.ids[a.rows[0]]))
        ):
            z = a.rows
            if int(c.ids[z[0]]) in taken:
                continue
            if a.reason == 'stationary_continuation' and a.evidence['previous'] not in completed:
                continue
            occupied = busy[a.team]
            conflict = np.array([occupied.get(f, -1) for f in c.frame[z]])
            shared = conflict >= 0
            free = ~shared
            event = assign(a, z[free])
            if not shared.any():
                completed.add(int(c.ids[z[0]]))
            if shared.any():
                event['occupied'] = int(shared.sum())
                # Do not report two players for a nested view of one keeper.
                event['conflicts'] = sorted(map(int, set(c.ids[conflict[shared]])))
                x, y = z[shared], conflict[shared]
                height = c.box[:, 3] - c.box[:, 1]
                nested = (
                    (c.containment(x, y) > 0.9)
                    & (np.linalg.norm(c.xy[x] - c.xy[y], axis=1) < 0.35)
                    & (abs(c.box[x, 1] - c.box[y, 1]) < 0.05 * np.minimum(height[x], height[y]))
                )
                duplicate = z[shared][nested]
                if len(duplicate) and c.role[duplicate[0]] == 'player' and free.any():
                    record(event, duplicate, 'duplicate', 'unknown', None)
        if not log:
            return None, log
        return (pl.Series('role', role, dtype=pl.String), pl.Series('team', team.tolist(), dtype=pl.String)), log


def resolve_keeper_context(rows, venue, features, kit, registration, motion, keeper_roles):
    if rows.is_empty() or features is None or kit is None or registration is None or venue.H is None:
        return rows, []
    obs = _observations(rows, venue, registration)
    ends, paths = _paths(rows, venue, features, kit, registration, min_clean=10, observations=obs)
    if not ends:
        return rows, []
    c = _Timeline(rows, venue, features, kit, registration, obs, ends, None)
    reserved = {int(t) for e in motion if e['reason'] != 'accepted' for t in (e['root'], *e.get('tracks', []))}
    reserved.update(e['track_id'] for e in keeper_roles if e['reason'] == 'mixed_endpoints')
    reserved.update(i for i, z in c.groups.items() if len(set(c.role[z])) != 1 or len(set(c.team[z])) != 1)
    if sum(map(len, c.busy.values())) != np.count_nonzero(c.role == 'goalkeeper'):
        return rows, []
    c.bank = _references([a for a in paths if a.id not in reserved])
    if not c.bank:
        return rows, []
    ctx = _Context(c, reserved)
    labels, log = ctx.apply(ctx.candidates())
    return (rows.with_columns(*labels) if labels else rows), log
