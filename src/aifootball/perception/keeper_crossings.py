"""V51: check physical owners around interval role changes on frozen V50 data.

A role transition proposes a search window, never a cut. Each proposal must
account for every observation on every participating path exactly once.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from aifootball.perception.keeper_cluster import _same_top, resolve_cluster
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _Court, _coverage, _match
from aifootball.perception.motion_repair import _at_bench, _meters
from aifootball.perception.switch_repair import _reassign_fragments
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps


@dataclass
class _Plan:
    event: dict
    routes: dict = field(default_factory=dict)
    duplicates: list = field(default_factory=list)
    estimates: dict = field(default_factory=dict)

    def path(self, owner, team, role, *parts):
        self.routes[owner] = (team, role, np.concatenate(parts))

    def evidence(self, v, name, left, right, cosine, shirt, shorts):
        a, b = v.profile(left, True), v.profile(right, False)
        if a is None or b is None:
            return False
        m = _match(a, b)
        self.event['appearance'][name] = m
        return m['cosine'] >= cosine and m['shirt'] <= shirt and m['shorts'] <= shorts


def _split(v, z, frame):
    cut = np.searchsorted(v.frame[z], frame)
    return z[:cut], z[cut:]


def _other_rows(v, i):
    lo, hi = np.searchsorted(v.frame, [v.frame[i], v.frame[i] + 1])
    return np.r_[lo:i, i + 1 : hi]


def _duplicate_exit(v, e, plan):
    """The end of the fallen keeper track is a second view of a field player."""
    k, team = e['track_id'], e['team']
    z = v.seq[k]
    after = e['evidence'].get('anchors', {}).get('after', {}).get('track')
    tail = z[e['observations'] :]
    head = z[: e['observations']]
    if after not in v.seq or after == k or not 2 <= len(tail) <= 8 or v.clean[tail].any():
        return 'unsupported'
    new = v.seq[after]
    if (
        not _same(v, head, 'goalkeeper', team)
        or not _same(v, new, 'goalkeeper', team)
        or not _same(v, tail, 'player', team)
        or v.ts[tail[-1]] - v.ts[head[-1]] > 0.5
        or v.frame[new[0]] != v.frame[tail[-1]]
    ):
        return 'labels'
    other = []
    for i in tail:
        q = _other_rows(v, i)
        matches = q[_same_top(v.box[q], v.box[i : i + 1])]
        if len(matches) != 1:
            return 'ambiguous_duplicate'
        other.append(matches[0])
    if (
        not np.array_equal(v.ts[other], v.ts[tail])
        or np.any(v.raw[tail] != v.raw[head[-1]])
        or len(set(v.raw[other])) != 1
        or v.raw[other[0]] in v.raw[z]
        or not np.isin(v.role[other], ['player', 'unknown']).all()
        or not np.any((v.role[other] == 'player') & (v.team[other] == ('B' if team == 'A' else 'A')))
        or team in v.team[other]
    ):
        return 'conflict'
    plan.event.update(
        witnesses=np.unique(v.ids[other]).tolist(), coverage=_coverage(v.box[tail], v.box[other]).tolist()
    )
    if not plan.evidence(v, 'keeper', head, new, 0.83, 15, 25):
        return 'appearance'
    plan.path(k, team, 'goalkeeper', head, new)
    plan.duplicates.append(tail)
    return None


def _transfer(v, k, target, frames, plan):
    """A transfer of keeper labels can cover a hole in the other raw path."""
    a, b = v.seq[k], v.seq[target]
    head, tail = _split(v, a, min(frames))
    team = v.team[b[-1]]
    if (
        team not in ('A', 'B')
        or not len(head)
        or not np.array_equal(v.frame[tail], sorted(frames))
        or not _same(v, head, 'goalkeeper', team)
        or not _same(v, tail, 'unknown', None)
        or v.clean[tail].any()
        or np.any(v.raw[tail] != v.raw[head[-1]])
    ):
        return 'labels'
    if not plan.evidence(v, 'keeper', head, b, 0.84, 20, 20):
        return 'appearance'
    # The field player and the returning keeper share a raw tracker ID.
    candidates = [
        (int(t), z)
        for t, z in v.seq.items()
        if t not in (k, target) and v.frame[z[0]] < min(frames) and v.ts[tail[0]] - 0.3 <= v.ts[z[-1]]
    ]
    left = []
    for t, z in candidates:
        before, after = _split(v, z, min(frames))
        if (
            len(before)
            and v.raw[before[-1]] == v.raw[b[0]]
            and 0 < v.ts[tail[0]] - v.ts[before[-1]] <= 0.3
            and _same(v, z, 'player', v.team[z[0]])
            and v.team[z[0]] in ('A', 'B')
        ):
            left.append((t, before, after))
    if len(left) != 1:
        return 'field_ambiguous'
    field, before, after = left[0]
    if not len(after):
        return resolve_cluster(v, plan, head, b, before, tail)
    if (
        not _same(v, b, 'goalkeeper', team)
        or v.frame[b[0]] != v.frame[tail[0]]
        or v.raw[after[0]] != v.raw[tail[-1]]
        or not 0 < v.ts[after[0]] - v.ts[tail[-1]] <= 0.1
        or v.ts[tail[-1]] - v.ts[before[-1]] > 0.5
    ):
        return 'open_interval'
    if not plan.evidence(v, 'field', before, after, 0.84, 20, 22):
        return 'appearance'
    plan.path(k, team, 'goalkeeper', head, b)
    plan.path(field, v.team[before[0]], 'player', before, tail, after)
    return None


def _previous_exchange(v, plan, keeper, team):
    """Trace the same keeper back through a short split after a fall.

    Look for a single reciprocal continuation of the opponent. Keep wide
    mixed detections before separation on their existing paths.
    """
    t = int(v.ids[keeper[0]])
    if t not in v.previous:
        return False
    first = v.previous[t]
    z = v.seq[first]
    rival = v.team[z[0]]
    if rival not in ('A', 'B') or team == rival or not _same(v, z, 'player', rival):
        return False
    matches = []
    for n in range(3, min(12, len(z) - 6) + 1):
        a, b = z[:-n], z[-n:]
        if v.ts[b[0]] - v.ts[a[-1]] <= 0.06 or v.clean[b].any() or v.ts[b[-1]] - v.ts[b[0]] > 0.3:
            continue
        for i in _other_rows(v, b[0]):
            other = int(v.ids[i])
            if other == first or not _same(v, v.seq[other], 'player', rival):
                continue
            c, d = _split(v, v.seq[other], v.frame[i])
            if len(c) < 12 or len(d) < 12 or v.ts[i] - v.ts[c[-1]] > 0.08:
                continue
            if v.frame[c[-1]] <= v.frame[a[-1]] or v.clean[c[-1]] or _coverage(v.box[b[:1]], v.box[d[:1]])[0] < 0.15:
                continue
            candidate = _Plan(dict(appearance={}))
            if not candidate.evidence(v, 'opponent', a, d, 0.88, 20, 20) or not candidate.evidence(
                v, 'before_fall', c, keeper, 0.82, 25, 20
            ):
                continue
            matches.append((other, a, b, c, d, candidate.event['appearance']))
    if len(matches) != 1:
        return False
    other, a, b, c, d, appearance = matches[0]
    plan.event['appearance'].update(appearance)
    plan.path(first, rival, 'player', a, d)
    plan.event['earlier_cut'] = int(v.frame[b[0]])
    return other, np.r_[c, b, keeper]


def _exchange(v, e, plan):
    """Find reciprocal impossible steps near a delayed player -> keeper change."""
    t, team = e['track_id'], e['proposal']
    z = v.seq[t]
    gk = np.flatnonzero(v.role[z] == 'goalkeeper')
    if (
        team not in ('A', 'B')
        or not len(gk)
        or gk[0] < 12
        or not _same(v, z[: gk[0]], 'player', team)
        or not _same(v, z[gk[0] :], 'goalkeeper', team)
    ):
        return 'labels'
    matches = []
    for j in range(gk[0], max(10, gk[0] - 20), -1):
        if v.ts[z[gk[0]]] - v.ts[z[j]] > 0.5 or v.step(z[j - 1], z[j]) is not None:
            continue
        a, b = z[:j], z[j:]
        for i in _other_rows(v, b[0]):
            other = int(v.ids[i])
            c, d = _split(v, v.seq[other], v.frame[i])
            if not _same(v, v.seq[other], 'player', team) or min(len(c), len(d)) < 12:
                continue
            if (
                v.frame[c[-1]] != v.frame[a[-1]]
                or v.step(c[-1], i) is not None
                or v.ts[i] - v.ts[c[-1]] > 0.08
                or _coverage(v.box[a[-1:]], v.box[c[-1:]])[0] < 0.3
            ):
                continue
            matches.append((other, a, b, c, d))
    if len(matches) != 1:
        return 'no_unique_exchange'
    other, a, b, c, d = matches[0]
    plan.event.update(role_frame=int(v.frame[z[gk[0]]]), cut=int(v.frame[b[0]]))
    if not plan.evidence(v, 'field', a, d, 0.87, 18, 18):
        return 'appearance'
    # A running keeper may turn from a back view into a front view. Require
    # chromatic agreement, two impossible original steps and a clear gain
    # for the independently observed field player.
    if not plan.evidence(v, 'keeper', c, b, 0.55, 32, 28):
        return 'appearance'
    left, right = v.profile(c, True), v.profile(b, False)
    chroma = float(np.linalg.norm(np.median(left.chroma, axis=0) - np.median(right.chroma, axis=0)))
    direct = _match(v.profile(a, True), right)['cosine']
    plan.event.update(chroma=chroma, direct=direct)
    if chroma > 14 or direct + 0.15 > plan.event['appearance']['field']['cosine']:
        return 'weak_margin'
    plan.path(t, team, 'player', a, d)
    prior = _previous_exchange(v, plan, c, team)
    if prior:
        other, c = prior
    plan.path(other, team, 'goalkeeper', c, b)
    return None


def _sideline_step(v, q, j, edge):
    """Keep the original off-court flag. Check the entire excursion and
    the separate edge that projection sees when those observations vanish."""
    i, k = q[j : j + 2]
    if v.inside[i] or not v.inside[k]:
        return False
    left = np.flatnonzero(v.inside[q[:j]])
    if not len(left):
        return False
    run = q[left[-1] : j + 2]
    t, xy = v.ts[run], v.xy[run]
    y = 0 if xy[0, 1] < v.v.width_m / 2 else v.v.width_m
    if (
        t[-1] - t[0] > min(v.limit, 0.5)
        or np.any(np.diff(t) > 0.1)
        or not np.isfinite(xy).all()
        or np.any(np.abs(xy[:, 1] - y) > 0.45)
        or np.any((xy[:, 0] <= 0) | (xy[:, 0] >= v.v.length_m))
        or _at_bench(v.v, xy)
        or np.any(
            np.linalg.norm(np.diff(xy, axis=0), axis=1) > np.diff(t) * v.v.max_physical_speed + POSITION_TOLERANCE_M
        )
    ):
        return False
    measured = v.step(run[0], k)
    if measured is None or not v.camera.continuous(v.frame[run[[0, -1]]], t[[0, -1]], measured, False):
        return False
    edge['sideline'] = measured
    return True


def _validate(v, plan, *, allow_sideline=False, split_owner=None):
    rows = np.concatenate([q for _, _, q in plan.routes.values()] + plan.duplicates)
    touched = np.unique(v.ids[rows]).tolist()
    event = plan.event
    event['tracks'] = touched
    if not v.reserved.isdisjoint(touched):
        return 'protected'
    owners = set(touched)
    if split_owner is not None:
        if len(touched) != 1 or split_owner <= max(v.ids.max(), v.raw.max(), v.frag.max()):
            return 'invalid_split'
        owners.add(split_owner)
        if set(plan.routes) != owners or plan.duplicates:
            return 'invalid_split'
    if not set(plan.routes).issubset(owners) or not np.array_equal(
        np.sort(rows), np.sort(np.concatenate([v.seq[t] for t in touched]))
    ):
        return 'incomplete'
    for q in plan.duplicates:
        if np.unique(v.frame[q]).size != len(q):
            return 'overlap'
        for i in q:
            others = _other_rows(v, i)
            if not len(others) or not np.all(v.ts[others] == v.ts[i]):
                return 'asynchronous'
    trial = []
    estimated = set()
    for owner, (team, role, q) in plan.routes.items():
        if team not in ('A', 'B') or not len(q) or np.any(np.diff(v.frame[q]) <= 0) or np.any(np.diff(v.ts[q]) <= 0):
            return 'overlap'
        if role == 'goalkeeper':
            lo, hi = np.searchsorted(v.frame, [v.frame[q[0]], v.frame[q[-1]] + 1])
            active = (v.team[lo:hi] == team) & (v.role[lo:hi] == 'goalkeeper')
            if not np.isin(v.ids[lo:hi][active], touched).all():
                return 'occupied'
        local = v.rows[q]
        xy = v.xy[q].copy()
        inside = v.inside[q].copy()
        feet = local.select('foot_x', 'foot_y').to_numpy().copy()
        for pos, i in enumerate(q):
            if i not in plan.estimates:
                continue
            estimated.add(i)
            feet[pos] = plan.estimates[i]
            xy[pos] = _meters(v.v, feet[pos : pos + 1])[0]
            if not ((xy[pos] >= 0).all() and (xy[pos] <= [v.v.length_m, v.v.width_m]).all()):
                return 'outside'
            inside[pos] = True
            event['feet'].append(
                dict(
                    owner=owner,
                    frame=int(v.frame[i]),
                    after=feet[pos].tolist(),
                    before=[v.rows[k][int(i)] for k in ('foot_x', 'foot_y')],
                )
            )
        # Validate all new links, including both boundaries of an insertion
        # and both boundaries of every run of reconstructed feet.
        check = (v.ids[q[:-1]] != v.ids[q[1:]]) | (np.diff(v.rank[q]) != 1)
        if plan.estimates:
            mask = np.isin(q, list(plan.estimates))
            check |= mask[1:] | mask[:-1]
        for j in np.flatnonzero(check):
            i, k = q[j : j + 2]
            dt = float(v.ts[k] - v.ts[i])
            points = xy[j : j + 2]
            distance = float(np.linalg.norm(points[1] - points[0]))
            edge = dict(
                owner=owner,
                source=int(v.ids[i]),
                target=int(v.ids[k]),
                frames=v.frame[[i, k]].tolist(),
                gap_s=dt,
                distance_m=distance,
            )
            event['edges'].append(edge)
            if not 0 < dt <= v.limit or _at_bench(v.v, points):
                return 'outside_or_gap'
            if not inside[j : j + 2].all() and not (
                allow_sideline
                and event['mode'] == 'occluded_sideline'
                and role == 'player'
                and not plan.estimates
                and not plan.duplicates
                and _sideline_step(v, q, j, edge)
            ):
                return 'outside_or_gap'
            if not distance <= dt * v.v.max_physical_speed + POSITION_TOLERANCE_M:
                return 'speed'
            if not v.camera.continuous(v.frame[[i, k]], v.ts[[i, k]], edge, False):
                return 'camera'
        trial.append(
            local.with_columns(
                track_id=pl.lit(owner, dtype=pl.Int32),
                role=pl.lit(role),
                team=pl.lit(team),
                foot_x=pl.Series(feet[:, 0]),
                foot_y=pl.Series(feet[:, 1]),
                in_pitch=pl.Series(inside),
            )
        )
    if estimated != set(plan.estimates):
        return 'incomplete'
    audit = audit_steps(project_tracks(pl.concat(trial), v.v, exclusive_keepers=True), v.v.max_physical_speed)
    event['peak_step_m_s'] = audit.peak
    return 'projection' if audit.invalid or audit.jumps else None


def _publish(v, plans):
    if not plans:
        return v.rows
    used = Counter(t for plan in plans for t in plan.event['tracks'])
    slots = Counter(
        (team, int(f))
        for plan in plans
        for team, role, q in plan.routes.values()
        if role == 'goalkeeper'
        for f in v.frame[q]
    )
    ids = v.ids.copy()
    # A separated suffix can already own a new ID. Keep duplicate IDs disjoint.
    fresh = int(max(ids.max(), v.raw.max(), v.frag.max(), *(k for plan in plans for k in plan.routes))) + 1
    roles, teams = v.role.copy(), v.team.copy()
    feet = v.rows.select('foot_x', 'foot_y').to_numpy().copy()
    inside = v.rows['in_pitch'].to_list()
    touched = set()
    for plan in plans:
        event = plan.event
        if any(used[t] > 1 for t in event['tracks']) or any(
            slots[team, int(f)] > 1
            for team, role, q in plan.routes.values()
            if role == 'goalkeeper'
            for f in v.frame[q]
        ):
            event['reason'] = 'ambiguous'
            continue
        touched.update(event['tracks'])
        event['reason'] = 'accepted'
        for owner, (team, role, q) in plan.routes.items():
            ids[q], roles[q], teams[q] = owner, role, team
        for q in plan.duplicates:
            ids[q], roles[q], teams[q] = fresh, 'unknown', None
            event['ignored'].extend([fresh, int(x)] for x in v.frame[q])
            fresh += 1
        for i, point in plan.estimates.items():
            feet[i], inside[i] = point, True
    if not touched:
        return v.rows
    out = _reassign_fragments(v, v.rows, ids, touched)
    return out.with_columns(
        role=pl.Series(roles, dtype=pl.String),
        team=pl.Series(teams.tolist(), dtype=pl.String),
        foot_x=pl.Series(feet[:, 0]),
        foot_y=pl.Series(feet[:, 1]),
        in_pitch=pl.Series(inside, dtype=pl.Boolean),
    )


def repair_keeper_crossings(rows, venue, features, kit, registration, motion, contacts, edges, context, intervals):
    if (
        rows.is_empty()
        or features is None
        or kit is None
        or registration is None
        or venue.H is None
        or not venue.frame_width
        or not venue.frame_height
        or not (edges or context or intervals)
    ):
        return rows, []
    ordered = rows.with_row_index('_position').sort('ts', 'frame_id', 'track_id')
    v = _Court(ordered, venue, features, kit, registration, motion)
    for e in contacts:
        if e['reason'] == 'accepted':
            v.reserved.update(e.get('tracks', []))
            v.reserved.update(i for i, _ in e.get('ignored', []))
            for move in e.get('moves', []):
                v.reserved.update((move['owner'], move['source']))
    plans = []
    journal = []

    def attempt(mode, t, fn, *args):
        event = dict(mode=mode, track_id=t, appearance={}, edges=[], ignored=[], feet=[])
        plan = _Plan(event)
        reason = fn(v, *args, plan) or _validate(v, plan)
        if reason:
            event['reason'] = reason
        else:
            plans.append(plan)
        journal.append(event)

    transfers = defaultdict(list)
    for e in edges:
        if e['reason'] == 'transfer' and e['changed']:
            transfers[e['other_id'], e['track_id']].append(e['frame'])
    for (k, t), frames in sorted(transfers.items()):
        if k in v.seq and t in v.seq and k != t:
            attempt('transfer', k, _transfer, k, t, frames)
    for e in sorted(context, key=lambda x: x['track_id']):
        k = e['track_id']
        if (
            e['reason'] == 'distinct_kit'
            and e['changed']
            and k in v.seq
            and v.role[v.seq[k][-1]] == 'player'
            and 'after' in e['evidence'].get('anchors', {})
        ):
            attempt('duplicate_exit', k, _duplicate_exit, e)
    for e in sorted(intervals, key=lambda x: x['track_id']):
        k = e['track_id']
        if e.get('changed') and e['reason'] == 'separated_roles' and k in v.seq:
            attempt('exchange', k, _exchange, e)
    return _publish(v, plans).sort('_position').drop('_position'), journal
