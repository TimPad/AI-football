"""V48: extend a confirmed goalkeeper role into contiguous V47 abstentions.

No detections, association edges or projected coordinates are edited. The
reference kit and ownership map are frozen before any proposals are made.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.motion_repair import _meters


@dataclass(frozen=True)
class _Edge:
    track: int
    team: str
    first: int
    last: int
    margin: float


def _edges(intervals):
    for event in intervals:
        if not event['changed'] or event['reason'] != 'free_interval':
            continue
        evidence = event['evidence']
        margin = min(evidence['field_margin'], evidence['rival_margin'])
        if margin < 15 or evidence.get('samples', 0) < 3:
            continue
        for part in event['intervals']:
            if part['action'] == 'abstain' and part['track_id'] == event['track_id']:
                yield _Edge(event['track_id'], event['proposal'], part['first'], part['last'], margin)


class _Scene:
    def __init__(self, rows, venue, kit, registration, candidates):
        self.frame = rows['frame_id'].to_numpy()
        self.ts = rows['ts'].to_numpy()
        self.ids = rows['track_id'].to_numpy()
        self.raw = rows['raw_track_id'].to_numpy()
        self.role = rows['role'].to_numpy()
        self.team = rows['team'].to_numpy()
        self.unassigned = rows['team'].is_null().to_numpy() & (self.role == 'unknown')
        self.kit = kit
        self.sample = rows['_sample'].to_numpy()
        self.on_pitch = rows['in_pitch'].fill_null(False).to_numpy()
        self.clean = (rows['visibility'].to_numpy() == 'clean') & self.on_pitch
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy()
        self.xy = _meters(venue, rows.select('foot_x', 'foot_y').to_numpy())
        x, y = self.xy.T
        self.right = x > venue.length_m / 2
        self.goal = np.hypot(np.minimum(x, venue.length_m - x), y - venue.width_m / 2)
        good = registration.filter(pl.col('status') == 'ok')['frame_id'].to_numpy()
        self.valid = np.isin(self.frame, good) & np.isfinite(self.goal)
        self.clean &= self.valid
        self.owners = {}
        people = {e.track for e in candidates}
        for t in ('A', 'B'):
            keepers = np.flatnonzero((self.role == 'goalkeeper') & (self.team == t))
            people.update(self.ids[keepers])
            for i in keepers:
                key = (t, self.frame[i])
                # Never arbitrate an already ambiguous ownership slot.
                self.owners[key] = i if key not in self.owners else -1
        use = np.flatnonzero(np.isin(self.ids, list(people)))
        order = use[np.lexsort((self.frame[use], self.ts[use], self.ids[use]))]
        self.groups = {
            int(self.ids[z[0]]): z for z in np.split(order, np.flatnonzero(np.diff(self.ids[order])) + 1) if len(z)
        }

    def segments(self, z):
        """Stop propagation across a gap, a merged box or a change of raw path.

        The feet of a partially hidden keeper can move by metres when a
        detector crops the legs. Require a stable upper box in that case.
        """
        x1, top, x2, bottom = self.box[z].T
        w, h = x2 - x1, bottom - top
        scale = np.maximum(1, np.minimum(h[1:], h[:-1]))
        dt = np.diff(self.ts[z])
        dx = np.abs(np.diff((x1 + x2) / 2)) / scale
        dy = np.abs(np.diff(top)) / scale
        step = np.linalg.norm(np.diff(self.xy[z], axis=0), axis=1)
        clipped = ~(self.on_pitch[z[1:]] & self.on_pitch[z[:-1]])
        # A clipped foot has extra localization error. Bound it separately
        # from player movement and never use this to join two raw paths.
        upper = self.kit[self.sample[z], 0]
        shirt_step = np.linalg.norm(np.diff(upper, axis=0), axis=-1).mean(axis=-1)
        stable = clipped & (dx < 0.18) & (dy < 0.12) & (step < 2.5 + 10 * dt) & (shirt_step < 25)
        stable |= (dx < 0.1) & (dy < 0.08) & (step < 1.6)
        linked = (
            (dt > 0)
            & (dt <= 0.65)
            & (np.diff(self.raw[z]) == 0)
            & self.valid[z[1:]]
            & self.valid[z[:-1]]
            & (self.right[z[1:]] == self.right[z[:-1]])
            & (dx < 0.35 + 2.5 * dt)
            & (dy < 0.2 + 0.5 * dt)
            & (np.maximum(w[1:], w[:-1]) <= 1.65 * np.minimum(w[1:], w[:-1]))
            & (np.maximum(h[1:], h[:-1]) <= np.where(clipped & stable, 2.0, 1.5) * scale)
            & ((step <= 0.8 + 10 * dt) | stable)
            & ((dt <= 0.4) | (step < 0.8))
        )
        return np.split(z, np.flatnonzero(~linked) + 1)

    def errors(self, indices, shirt):
        # Local comparisons only. Occluded crops never become references.
        colors = self.kit[self.sample[indices], 0]
        return np.linalg.norm(colors - shirt, axis=-1).mean(axis=-1)

    def transfers(self, candidate, other, shirt, edge):
        """Only release a terminal run which has switched to the foreground.

        Coincident tops are common for nested duplicates. Even when one
        box contains the other, distinct upper edges and persistent kit
        disagreement can show that the nearer box is a different player.
        """
        if len(candidate) < 3 or edge.margin < 20:
            return set()
        old = self.groups[int(self.ids[other[0]])]
        if old[-1] != other[-1] or self.ts[candidate[-1]] - self.ts[candidate[0]] > 2:
            return set()
        prior = old[
            (self.ts[old] < self.ts[candidate[0]])
            & self.clean[old]
            & (self.role[old] == 'goalkeeper')
            & (self.team[old] == edge.team)
        ]
        if len(prior) < 6 or self.ts[candidate[0]] - self.ts[prior[-1]] > 2:
            return set()
        if np.median(self.errors(prior[-12:], shirt)) > 25:
            return set()
        height = self.box[candidate, 3] - self.box[candidate, 1]
        lower = self.box[other, 1] - self.box[candidate, 1] > 0.25 * height
        new_cost = self.errors(candidate, shirt)
        old_cost = self.errors(other, shirt)
        different = lower & (old_cost > 30) & (old_cost - new_cost > 10)
        # A leading duplicate stays with its original owner. Do not steal
        # only part of a suffix if the previous keeper returns.
        start = np.flatnonzero(~different)
        start = int(start[-1] + 1) if len(start) else 0
        q = candidate[start:]
        if (
            len(q) < 3
            or not self.on_pitch[q].all()
            or self.clean[other[start:]].any()
            or np.median(new_cost[start:]) > 20
        ):
            return set()
        if not np.array_equal(old[-len(q) :], other[start:]) or np.diff(self.ts[q]).max() > 0.2:
            return set()
        return set(q)

    def proposals(self, edge):
        group = self.groups.get(edge.track)
        if group is None:
            return
        target = (self.frame[group] >= edge.first) & (self.frame[group] <= edge.last)
        z = group[target & self.unassigned[group]]
        if not len(z):
            return
        anchors = group[self.clean[group] & (self.role[group] == 'goalkeeper') & (self.team[group] == edge.team)]
        for segment in self.segments(group):
            part = segment[np.isin(segment, z)]
            if not len(part):
                continue
            refs = segment[np.isin(segment, anchors)]
            if len(refs) < 6:
                for i in part:
                    yield self.record(edge, i, 'unsupported')
                continue
            center = np.median(self.ts[part])
            refs = refs[np.argsort(np.abs(self.ts[refs] - center), kind='stable')[:32]]
            shirt = np.median(self.kit[self.sample[refs], 0], axis=0)
            costs = self.errors(part, shirt)
            owners = np.array([self.owners.get((edge.team, self.frame[i]), -2) for i in part])
            allowed = self.valid[part] & (self.goal[part] <= 8) & (np.abs(self.ts[part] - self.ts[refs[0]]) <= 3)
            # Outside the pitch, keep the video label only if the upper
            # shirt still matches. This never introduces a pitch position.
            # A clipped shirt may expose little of the kit. Require a
            # sustained match in the same segment for these weaker views.
            near = self.ts[part]
            good = near[costs <= 20]
            support = np.searchsorted(good, near + 0.25, side='right') - np.searchsorted(good, near - 0.25)
            matching = (costs <= 20) | ((costs <= 30) & (support >= 3))
            allowed &= (self.on_pitch[part] | matching) & (costs <= 45)
            transfers = set()
            occupied = (owners >= 0) & allowed
            for rival in np.unique(self.ids[owners[occupied]]):
                selected = np.flatnonzero(occupied)
                selected = selected[self.ids[owners[selected]] == rival]
                transfers.update(self.transfers(part[selected], owners[selected], shirt, edge))
            for j, i in enumerate(part):
                owner = owners[j]
                if not allowed[j]:
                    reason = 'uncertain'
                elif owner == -2:
                    reason = 'extend'
                elif i in transfers:
                    reason = 'transfer'
                else:
                    reason = 'occupied'
                row = self.record(edge, i, reason)
                row.update(
                    anchor_frame=int(self.frame[refs[0]]),
                    shirt_error=float(costs[j]),
                    goal_distance_m=float(self.goal[i]),
                    clean_samples=len(refs),
                )
                if owner >= 0:
                    row.update(other_id=int(self.ids[owner]), other_error=float(self.errors([owner], shirt)[0]))
                yield row

    def record(self, edge, i, reason):
        return dict(
            track_id=edge.track,
            team=edge.team,
            frame=int(self.frame[i]),
            reason=reason,
            margin=edge.margin,
            on_pitch=bool(self.on_pitch[i]),
            index=int(i),
        )

    def apply(self, events):
        role, team = self.role.copy(), self.team.copy()
        slots = Counter((e['team'], e['frame']) for e in events if e['reason'] in ('extend', 'transfer'))
        # A contested frame vetoes the entire transfer on this old path.
        contested = {e['other_id'] for e in events if e['reason'] == 'transfer' and slots[e['team'], e['frame']] > 1}
        for e in events:
            i = e.pop('index')
            slot = e['team'], e['frame']
            e['changed'] = False
            if e['reason'] not in ('extend', 'transfer'):
                continue
            if slots[slot] != 1 or e.get('other_id') in contested:
                e['reason'] = 'competition'
                continue
            if e['reason'] == 'transfer':
                old = self.owners[slot]
                role[old], team[old] = 'unknown', None
            role[i], team[i] = 'goalkeeper', e['team']
            e['changed'] = True
        return pl.Series('role', role.tolist(), dtype=pl.String), pl.Series('team', team.tolist(), dtype=pl.String)


def recover_keeper_edges(rows, venue, kit, registration, intervals):
    """Read V47 decisions, resolve competing slots and return labels and a per-frame log."""
    if rows.is_empty() or kit is None or registration is None or venue.H is None:
        return rows, []
    candidates = sorted(_edges(intervals), key=lambda e: (e.track, e.first))
    if not candidates:
        return rows, []
    scene = _Scene(rows, venue, kit, registration, candidates)
    events = [entry for e in candidates for entry in scene.proposals(e)]
    role, team = scene.apply(events)
    return rows.with_columns(role, team), events
