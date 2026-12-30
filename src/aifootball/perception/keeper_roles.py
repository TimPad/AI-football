"""V45: revise automatic roles without feeding them back into association.

A goalkeeper defends one end, in a kit that recurs near that goal. Neither
a shirt colour nor the duration of a stop near goal suffices by itself.
All proposals use the same frozen, post-contact paths and clean samples.
"""

from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from aifootball.perception.motion_repair import _meters

_WINDOW_S = 30
_MIN_WINDOWS = 6
_MIN_CLEAN_QUERY = 24


@dataclass(frozen=True)
class _Ends:
    left: str
    change: float | None = None

    def team(self, right, start, end):
        if self.change is not None:
            if start < self.change <= end:
                return None
            if start >= self.change:
                right = not right
        return ('B' if self.left == 'A' else 'A') if right else self.left


def _supported(votes):
    if len(votes) < _MIN_WINDOWS or abs(votes.mean()) < 0.6:
        return False
    return np.mean(votes * np.sign(votes.mean()) > 0) >= 0.6


def _ends(rows, x, active):
    """Fit zero or one sustained exchange of ends, even in a cut recording.

    Compare both teams in *the same frame*. A pan toward an attack would bias
    two independent medians. Cap the influence of a single one-sided attack.
    """
    field = rows.with_columns(_x=pl.Series(x)).filter(pl.Series(active), pl.col('role') == 'player')
    votes = (
        field.group_by('frame_id')
        .agg(
            pl.col('ts').first(),
            *[pl.col('_x').filter(pl.col('team') == team).mean().alias(team) for team in 'AB'],
            *[(pl.col('team') == team).sum().alias('n' + team) for team in 'AB'],
        )
        .filter(pl.col('nA') >= 2, pl.col('nB') >= 2)
        .group_by((pl.col('ts') // _WINDOW_S).alias('window'))
        .agg((pl.col('B') - pl.col('A')).median().alias('delta'), pl.len())
        .filter(pl.col('len') >= 60)
        .sort('window')
    )
    a = votes['delta'].to_numpy().clip(-5, 5)
    change = None
    if len(a) >= 2 * _MIN_WINDOWS:
        cuts = np.arange(_MIN_WINDOWS, len(a) - _MIN_WINDOWS + 1)
        scores = np.abs(2 * np.cumsum(a)[cuts - 1] - a.sum())
        k = int(cuts[scores.argmax()])
        early, late = a[:k], a[k:]
        if _supported(early) and _supported(late) and early.mean() * late.mean() < 0:
            bounds = votes['window'].to_numpy()
            change = float((bounds[k - 1] + 1 + bounds[k]) * _WINDOW_S / 2)
            a = early
    if not _supported(a):
        return None
    return _Ends('A' if a.mean() > 0 else 'B', change)


@dataclass
class _Path:
    id: int
    team: str
    role: str
    start: float
    end: float
    source: set
    defense: str | None
    side: str
    seconds: float
    zone: float
    front: float
    core_s: float
    line_s: float
    midfield: float
    observations: int
    samples: int
    kit: np.ndarray | None
    embedding: np.ndarray | None
    endpoints: tuple = ()

    @property
    def reliable(self):
        return self.observations >= 36 and self.samples >= 10 and self.embedding is not None

    @property
    def anchor(self):
        return (
            self.reliable
            and self.defense is not None
            and self.core_s >= 4
            and self.line_s >= 1.8
            and self.zone >= 0.86
            and self.front >= 0.7
        )

    @property
    def outfield(self):
        return self.reliable and self.role == 'player' and self.midfield >= 0.5 and self.seconds >= 6

    @property
    def candidate(self):
        # A short glimpse has to be predominantly on the goal line. A keeper
        # who has been observed there for longer may also have left the box.
        return self.reliable and (
            (self.front >= 0.68 and self.zone >= 0.8 and self.core_s >= 1.6)
            or (self.front >= 0.5 and self.zone >= 0.6 and self.core_s >= 5)
        )

    @property
    def central(self):
        return self.front >= 0.9 and self.zone >= 0.95

    @property
    def brief(self):
        # A glimpse may query the gallery, never supply a reference for it.
        return (
            self.observations >= _MIN_CLEAN_QUERY
            and self.samples >= 6
            and self.embedding is not None
            and self.central
            and self.core_s >= max(0.9, 0.75 * self.seconds)
        )

    @property
    def active(self):
        return self.reliable and self.core_s >= 3 and self.front >= 0.6 and self.zone >= 0.7

    @property
    def on_line(self):
        return self.reliable and self.core_s >= 3 and self.front >= 0.55 and self.zone >= 0.9 and self.line_s >= 0.8

    def separate(self, other):
        return (self.end < other.start or self.start > other.end) and self.source.isdisjoint(other.source)


def _duration(dt, mask):
    return float(dt[mask[:-1] & mask[1:]].sum())


def _endpoints(ts, ix, kit, features):
    """Keep separate profiles if both appearance cues change at the ends."""
    if len(ix) < 36 or ts[-1] - ts[0] <= 3:
        return ()
    profiles = []
    for z in (ix[ts <= ts[0] + 1.5], ix[ts >= ts[-1] - 1.5]):
        _, vectors = features.take(z)
        if len(z) < 18 or len(vectors) < 3:
            return ()
        mean = vectors.mean(axis=0)
        norm = np.linalg.norm(mean)
        if not np.isfinite(norm) or norm < 1e-6:
            return ()
        profiles.append((np.median(kit[z], axis=0), mean / norm))
    (c1, a), (c2, b) = profiles
    if a @ b >= 0.8 or np.linalg.norm(c1 - c2, axis=2).mean(axis=1).min() <= 26:
        return ()
    return tuple(profiles)


def _observations(rows, venue, registration):
    frames = rows['frame_id'].to_numpy()
    team = rows['team'].to_numpy()
    role = rows['role'].to_numpy()
    x, y = _meters(venue, rows.select('foot_x', 'foot_y').to_numpy()).T
    good = registration.filter(pl.col('status') == 'ok')['frame_id'].to_numpy()
    active = (
        rows['in_pitch'].fill_null(False).to_numpy()
        & np.isin(frames, good)
        & np.isin(role, ['goalkeeper', 'player'])
        & np.isin(team, ['A', 'B'])
        & np.isfinite(x)
        & np.isfinite(y)
    )
    return x, y, active


def _paths(rows, venue, features, kit, registration, *, min_clean=_MIN_CLEAN_QUERY, observations=None):
    ids = rows['track_id'].to_numpy()
    frames = rows['frame_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    team = rows['team'].to_numpy()
    role = rows['role'].to_numpy()
    raw = rows['raw_track_id'].to_numpy()
    samples = rows['_sample'].to_numpy()
    x, y, active = observations if observations is not None else _observations(rows, venue, registration)
    ends = _ends(rows, x, active)
    if ends is None:
        return None, []
    right = x >= venue.length_m / 2
    depth = np.minimum(x, venue.length_m - x)
    lateral = np.abs(y - venue.width_m / 2)
    distance = np.hypot(depth, lateral)
    # Calculate proximity independently for each end, even on a wide shot.
    _, bucket = np.unique(frames.astype(np.int64) * 2 + right, return_inverse=True)
    nearest = np.full(int(bucket.max()) + 1, np.inf)
    np.minimum.at(nearest, bucket[active], distance[active])
    zone = (depth < 6) & (lateral < 4.5)
    front = zone & (distance <= nearest[bucket] + 0.38)
    clean = rows['visibility'].to_numpy() == 'clean'
    results = []
    order = np.lexsort((frames, ts, ids))
    for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        first = group[0]
        z = group[active[group]]
        if not len(z) or (role[first] != 'goalkeeper' and len(z) < min_clean):
            continue
        dt = np.diff(ts[z])
        # Do not credit unseen time between detections or across cuts.
        dt = np.where((dt > 0) & (dt <= 0.16), dt, 0)

        start, end = float(ts[group[0]]), float(ts[group[-1]])
        q = z[clean[z]]
        if len(q) < min_clean and role[first] != 'goalkeeper':
            continue
        # A long trajectory cannot crowd out the votes of other players.
        ix = samples[q]
        _, vectors = features.take(ix)
        emb = None
        if len(vectors):
            mean = vectors.mean(axis=0)
            norm = np.linalg.norm(mean)
            if np.isfinite(norm) and norm > 1e-6:
                emb = mean / norm
        side = bool(right[z].mean() >= 0.5)
        defense = ends.team(side, start, end) if np.mean(right[z] == side) >= 0.95 else None
        results.append(
            _Path(
                int(ids[first]),
                team[first],
                role[first],
                start,
                end,
                set(raw[group]),
                defense,
                'R' if side else 'L',
                float(dt.sum()),
                float(zone[z].mean()),
                float(front[z].mean()),
                _duration(dt, front[z] & (distance[z] < 3.4)),
                _duration(dt, front[z] & (distance[z] < 2)),
                float(np.mean(depth[z] > 9)),
                len(q),
                len(vectors),
                np.median(kit[ix], axis=0) if len(ix) else None,
                emb,
                _endpoints(ts[q], ix, kit, features) if zone[z].mean() >= 0.6 else (),
            )
        )
    return ends, results


class _Gallery:
    """Independent paths only. Neither candidate nor prior automatic role is a vote."""

    def __init__(self, paths):
        self.paths = [p for p in paths if p.anchor or p.outfield]
        if self.paths:
            self.kit = np.stack([p.kit for p in self.paths])
            self.vectors = np.stack([p.embedding for p in self.paths])

    def evidence(self, p):
        if not self.paths or not (p.reliable or (p.role == 'player' and p.brief)):
            return [], []
        colors = np.linalg.norm(self.kit - p.kit, axis=3).mean(axis=2)
        cosine = np.einsum('ij,j->i', self.vectors, p.embedding)
        # ReID dissimilarity of 0.1 costs approximately one kit-colour step.
        costs = colors[:, 0] + 0.65 * colors[:, 1] + 110 * (1 - cosine)
        goals = []
        goal_refs = []
        field = []
        seen = set()
        for i in np.argsort(costs, kind='stable'):
            ref = self.paths[i]
            if not p.separate(ref) or not seen.isdisjoint(ref.source):
                continue
            if ref.anchor and ref.defense == p.defense and len(goals) < 3:
                # Two simultaneous tracks can be duplicate views of a keeper.
                if any(not ref.separate(other) for other in goal_refs):
                    continue
                goal_refs.append(ref)
                bank = goals
            elif ref.outfield and len(field) < 3:
                bank = field
            else:
                continue
            seen.update(ref.source)
            bank.append(
                dict(
                    track=ref.id,
                    team=ref.defense if ref.anchor else ref.team,
                    cost=float(costs[i]),
                    shirt=float(colors[i, 0]),
                    shorts=float(colors[i, 1]),
                    cosine=float(cosine[i]),
                )
            )
            if len(goals) == 3 and len(field) == 3:
                break
        return goals, field


def _field_team(p, field):
    # A single nearest neighbour cannot overturn a team's identity.
    if (
        len(field) == 3
        and len({r['team'] for r in field}) == 1
        and field[-1]['cost'] < 28
        and field[0]['cosine'] > 0.86
    ):
        return field[0]['team']
    return p.team


def _classify(p, goals, field):
    """Return a role change only if both the position and the kit support it."""
    if p.role == 'goalkeeper':
        if p.end - p.start < 0.2 and p.zone == 0 and not p.reliable:
            return 'unknown', None, 'isolated_fragment'
        if len(goals) >= 2:
            best = goals[0]['cost']
            if best < 30 and p.front >= 0.45:
                return 'goalkeeper', p.defense, 'defended_end'
            # Avoid converting a substitute in an unfamiliar kit just because
            # their appearance was absent from the earlier goalkeeper gallery.
            field_match = bool(field and field[0]['cost'] + 8 < best and field[0]['cosine'] >= 0.76)
            matches_field_team = field_match and (
                field[0]['team'] == p.team or _field_team(p, field) == field[0]['team']
            )
            if (best >= 25 and p.front < 0.35 and field_match) or (best >= 45 and matches_field_team):
                return 'player', _field_team(p, field), 'outfield_evidence'
        return p.role, p.team, 'insufficient_evidence'
    # Recover short, previously missed keepers only with repeated, disjoint
    # references for the same defending team and no better outfield match.
    if len(goals) >= 2:

        def matches(first, second, cosine, margin):
            return (
                goals[0]['cost'] < first
                and goals[1]['cost'] < second
                and goals[0]['cosine'] > cosine
                and (not field or goals[0]['cost'] + margin < field[0]['cost'])
            )

        strong = matches(16, 21, 0.92, 5)
        sustained = p.front >= 0.68 and p.zone >= 0.8 and p.core_s >= 3 and matches(22, 28, 0.86, 3)
        if p.candidate and (strong or sustained):
            return 'goalkeeper', p.defense, 'repeated_keeper'
        # Lower priority for brief glimpses and excursions outside the box.
        # Require a bigger lead over field players as appearance gets weaker.
        if strong and (p.brief or p.active):
            return 'goalkeeper', p.defense, 'brief_keeper' if p.brief else 'active_keeper'
        if p.reliable and p.central and p.core_s >= 2 and matches(22, 28, 0.90, 5):
            return 'goalkeeper', p.defense, 'central_keeper'
        if p.on_line and matches(28, 30, 0.90, 12):
            return 'goalkeeper', p.defense, 'line_keeper'
    return p.role, p.team, 'insufficient_evidence'


def _endpoint_margins(p, gallery):
    """Positive for a keeper, negative for two better outfield matches."""
    margins = []
    for kit, vector in p.endpoints:
        goals, field = gallery.evidence(replace(p, kit=kit, embedding=vector))
        if not goals or len(field) < 2:
            return []
        goal = goals[0]['cost']
        cost = field[0]['cost'] if goal < field[0]['cost'] else field[1]['cost']
        margins.append(cost - goal)
    return margins


def _decide(ends, paths, reserved):
    gallery = _Gallery(paths)
    decisions = {}
    for p in paths:
        if p.id in reserved or not (p.role == 'goalkeeper' or p.candidate or p.brief or p.active or p.on_line):
            continue
        goals, field = gallery.evidence(p)
        if p.defense is None:
            role, team, reason = p.role, p.team, 'uncertain_end'
        else:
            role, team, reason = _classify(p, goals, field)
        margins = _endpoint_margins(p, gallery)
        if margins and min(margins) < -12 and max(margins) > 12:
            # Do not impose a single new role on a mixed path. Resolving the
            # identities would require a separately verified pair of exits.
            role, team, reason = p.role, p.team, 'mixed_endpoints'
        decisions[p.id] = dict(
            track_id=p.id,
            start_s=p.start,
            end_s=p.end,
            side=p.side,
            defense=p.defense,
            left_at_start=ends.left,
            change_s=ends.change,
            front_share=p.front,
            zone_share=p.zone,
            core_s=p.core_s,
            line_s=p.line_s,
            clean=p.observations,
            samples=p.samples,
            keepers=goals,
            field=field,
            endpoint_margins=margins,
            original_role=p.role,
            original_team=p.team,
            role=role,
            team=team,
            reason=reason,
        )
    return decisions


def _exclusive(rows, decisions):
    """No new simultaneous keepers, including a player lingering in the wall."""
    frames = rows['frame_id'].to_numpy()
    ids = rows['track_id'].to_numpy()
    by_id = {}
    ix = np.argsort(ids, kind='stable')
    for z in np.split(ix, np.flatnonzero(np.diff(ids[ix])) + 1):
        by_id[int(ids[z[0]])] = frames[z]
    current = dict(rows.filter(pl.col('role') == 'goalkeeper').select('track_id', 'team').unique().iter_rows())
    keepers = [e for e in decisions.values() if e['original_role'] == 'goalkeeper' and e['role'] == 'goalkeeper']
    # Resolve automatic wall labels only against a positively verified keeper.
    # An unverified incumbent cannot be used to relabel a second player.
    confirmed = {}
    for e in keepers:
        if e['reason'] == 'defended_end' and e['team'] == e['original_team']:
            confirmed.setdefault(e['team'], set()).update(by_id[e['track_id']])
    for e in keepers:
        if e['reason'] != 'insufficient_evidence' or e['defense'] != e['team']:
            continue
        z = by_id[e['track_id']]
        used = confirmed.get(e['team'], set())
        overlap = sum(int(i in used) for i in z) / len(z)
        if overlap:
            e['competing_share'] = overlap
        if overlap == 1 or (overlap >= 0.5 and e['front_share'] < 0.35):
            e.update(role='player', reason='simultaneous_keeper')

    # Decide changes of end together. A rejection can make the old team busy
    # again, so roll conflicts back to a fixed point before adding any paths.
    assignments = {
        i: decisions[i]['team'] if i in decisions else team
        for i, team in current.items()
        if i not in decisions or decisions[i]['role'] == 'goalkeeper'
    }
    while True:
        busy = {}
        conflicts = set()
        for i, team in assignments.items():
            used = busy.setdefault(team, {})
            for frame in by_id[i]:
                prior = used.setdefault(frame, i)
                if i != prior:
                    conflicts.update(k for k in (i, prior) if assignments[k] != current[k])
        if not conflicts:
            break
        for i in conflicts:
            assignments[i] = current[i]
            decisions[i].update(team=current[i], reason='conflicting_keeper')

    # Allocate the free observations in deterministic evidence order.
    claimed = {team: set(times) for team, times in busy.items()}
    new = [e for e in decisions.values() if e['original_role'] == 'player' and e['role'] == 'goalkeeper']

    def priority(e):
        return (e['reason'] != 'repeated_keeper', -e['core_s'], -e['front_share'], e['track_id'])

    for e in sorted(new, key=priority):
        z = by_id[e['track_id']]
        used = claimed.setdefault(e['team'], set())
        if used.isdisjoint(z):
            used.update(z)
        else:
            e.update(role='player', team=e['original_team'], reason='occupied_goal')


def resolve_goalkeepers(rows, venue, features, kit, registration, motion):
    """Return the input observations with revised team/role only, plus evidence."""
    if rows.is_empty() or features is None or kit is None or registration is None or venue.H is None:
        return rows, []
    ends, paths = _paths(rows, venue, features, kit, registration)
    if ends is None:
        return rows, []
    # Do not relabel one half of a visual identity across an unbridged edit.
    reserved = {int(t) for e in motion if e['reason'] != 'accepted' for t in (e['root'], *e.get('tracks', []))}
    decisions = _decide(ends, paths, reserved)
    _exclusive(rows, decisions)
    updates = {}
    for tid, e in decisions.items():
        e['changed'] = (e['team'], e['role']) != (e['original_team'], e['original_role'])
        if e['changed']:
            updates[tid] = e
    return _apply_labels(rows, updates), list(decisions.values())


def _apply_labels(rows, updates):
    if updates:
        rows = rows.with_columns(
            **{
                col: pl.col('track_id').replace_strict(
                    {k: e[col] for k, e in updates.items()}, default=pl.col(col), return_dtype=pl.String
                )
                for col in ('team', 'role')
            }
        )
    return rows
