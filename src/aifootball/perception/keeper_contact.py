"""Resolve proven exchanges at goal without cloning detections.

A keeper track can absorb a defender when their two boxes collapse into one.
The tracker then follows the defender and starts a fresh track for the keeper.
Both exits must be proved together, using only observations outside the pile-up.
Two nominal field players may also exchange identities in front of goal.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import polars as pl

from aifootball.geometry.polygons import points_in_polygon
from aifootball.perception.keeper_repair import _Court, _coverage, _match
from aifootball.perception.keeper_roles import resolve_goalkeepers
from aifootball.perception.motion_repair import _at_bench, _meters, mark_interpolated
from aifootball.perception.switch_repair import _materialize
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps


class _ContactView(_Court):
    def __init__(self, rows, venue, features, kit, registration, motion):
        super().__init__(rows, venue, features, kit, registration, motion)
        self.confidence = rows['conf'].to_numpy()
        self.width = self.box[:, 2] - self.box[:, 0]
        self.foot = rows.select('foot_x', 'foot_y').to_numpy()


@dataclass
class _Plan:
    event: dict
    keeper: np.ndarray
    field: np.ndarray
    covered: np.ndarray
    duplicates: np.ndarray


def _duplicates(v, rows, participants):
    """Only isolate a very short, weak tail contained by a third tracked player."""
    if len(rows) > 2:
        return None
    evidence = []
    for i in rows:
        if v.clean[i] or v.confidence[i] >= 0.5:
            return None
        lo, hi = np.searchsorted(v.ts, [v.ts[i] - 1e-5, v.ts[i] + 1e-5])
        peers = [
            j
            for j in range(lo, hi)
            if v.frame[j] == v.frame[i]
            and v.ids[j] not in participants
            and v.confidence[j] > v.confidence[i]
            and v.inside[j]
            and v.role[j] in ('player', 'goalkeeper')
        ]
        if not peers:
            return None
        a, b = v.box[[i]], v.box[peers]
        common = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]))
        ratio = np.prod(common, axis=1) / max(1.0, float(np.prod(a[:, 2:] - a[:, :2])))
        if np.count_nonzero(ratio >= 0.95) != 1:
            return None
        peer = peers[int(ratio.argmax())]
        evidence.append(dict(frame=int(v.frame[i]), covered_by=int(v.ids[peer]), containment=float(ratio.max())))
    if len({e['covered_by'] for e in evidence}) > 1:
        return None
    return evidence


def _profiles(v, head, defender, field_exit, keeper_exit, event):
    profiles = [
        v.profile(z, before)
        for z, before in ((head, True), (defender, True), (field_exit, False), (keeper_exit, False))
    ]
    if any(p is None or p.samples < 5 for p in profiles):
        return False
    keeper, player, field, goal = profiles
    original = [_match(keeper, field), _match(player, goal)]
    corrected = [_match(keeper, goal), _match(player, field)]
    event.update(original=original, alternative=corrected)
    return all(
        new['cosine'] >= 0.85
        and new['cosine'] - old['cosine'] >= 0.07
        and max(new['shirt'], new['shorts']) <= 18
        and old['shorts'] - new['shorts'] >= 20
        for old, new in zip(original, corrected, strict=True)
    )


def _candidate(v, head, tail, defender, successor, event):
    # Simultaneous last separate observations and simultaneous first exits.
    i, j, k = head[-1], defender[-1], successor[0]
    n = np.searchsorted(v.ts[tail], v.ts[k])
    if n < 5 or n >= len(tail) or v.frame[tail[n]] != v.frame[k]:
        return
    q = tail[n]
    between = tail[:n]
    contact = np.r_[i, j, k, between, q]
    if (
        np.any(np.diff(v.ts[np.r_[i, between, q]]) > 0.12)
        or not v.inside[contact].all()
        or not np.isfinite(v.xy[contact]).all()
        or not np.isfinite(v.box[contact]).all()
        or not (v.box[contact, 2:] > v.box[contact, :2]).all()
        or _at_bench(v.v, v.xy[contact])
        or np.linalg.norm(v.xy[k] - v.xy[i]) > 0.7
        or np.max(np.linalg.norm(v.xy[np.r_[between, q]] - v.xy[j], axis=1)) > 0.8
        or _coverage(v.box[[i]], v.box[[j]])[0] < 0.25
        or _coverage(v.box[[k]], v.box[[q]])[0] < 0.25
    ):
        return
    if not v.camera.continuous(v.frame[[i, k]], v.ts[[i, k]], event, False):
        event['reason'] = 'registration'
        return
    # The shared box must span *both* players on both sides of the contact,
    # then shrink back to one player's width. Its visible feet follow the field player.
    anchors = [i, j, k, q]
    wide = v.width[between] >= 1.35 * np.max(v.width[anchors])
    for anchor in anchors:
        wide &= _coverage(v.box[between], v.box[[anchor]]) >= 0.65
    end = int(np.argmin(wide)) if not wide.all() else len(wide)
    shared = between[:end]
    if end < 5 or v.ts[shared[-1]] - v.ts[i] < 0.2 or v.ts[k] - v.ts[shared[-1]] > 0.35:
        return
    a, b, c = event['tracks']
    duplicate = v.seq[b][len(defender) :]
    if len(duplicate) and v.ts[duplicate[-1]] > v.ts[shared[-1]]:
        return
    evidence = _duplicates(v, duplicate, {a, b, c})
    if evidence is None:
        event['reason'] = 'unproven_duplicate'
        return
    if not _profiles(v, head, defender, tail[n:], successor, event):
        event['reason'] = 'appearance'
        return
    # A shared detection is never cloned. Minimise the longer of the two
    # missing intervals while preserving each observation exactly once.
    gaps = np.maximum(v.ts[k] - v.ts[shared[:-1]], v.ts[shared[1:]] - v.ts[j])
    cut = int(gaps.argmin()) + 1
    if gaps[cut - 1] > v.limit:
        event['reason'] = 'gap'
        return
    covered = shared[:cut]
    # The back player's feet are hidden. Keep the box unchanged and explicitly
    # mark every estimate in the registered camera frame for state projection.
    weight = (v.ts[covered] - v.ts[i]) / (v.ts[k] - v.ts[i])
    feet = v.foot[i] + weight[:, None] * (v.foot[k] - v.foot[i])
    feet = feet.astype(np.float32)
    if not points_in_polygon(feet, v.v.require_polygon()).all():
        return
    points = _meters(v.v, feet)
    if _at_bench(v.v, points):
        return
    xy = np.vstack([v.xy[i], points, v.xy[k]])
    dt = np.diff(v.ts[np.r_[i, covered, k]])
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    field_edge = v.step(j, tail[cut])
    if (
        not field_edge
        or not np.isfinite(xy).all()
        or np.any(dt <= 0)
        or np.any(distance > v.v.max_physical_speed * dt + POSITION_TOLERANCE_M)
    ):
        event['reason'] = 'geometry'
        return
    field_edge['owner'] = b
    keeper_edge = dict(
        owner=a,
        source=a,
        target=c,
        frames=v.frame[[covered[-1], k]].tolist(),
        gap_s=float(dt[-1]),
        distance_m=float(distance[-1]),
    )
    event.update(
        frames=v.frame[[i, shared[0], shared[-1], k]].tolist(),
        edges=[keeper_edge, field_edge],
        duplicates=evidence,
        feet=[
            dict(owner=a, frame=int(v.frame[z]), before=v.foot[z].tolist(), after=point.tolist())
            for z, point in zip(covered, feet, strict=True)
        ],
        occluded=v.frame[between].tolist(),
    )
    return _Plan(event, np.r_[head, covered, successor], np.r_[defender, tail[cut:]], between, duplicate)


def _plans(v, keepers, journal):
    # A previously corrected prefix remains valid. Never take another exit
    # already assigned by V44 or a member of any V43 motion/alias group.
    protected = {}
    for e in keepers:
        if e['reason'] == 'accepted':
            for move in e['moves']:
                for owner in (move['source'], move['owner']):
                    protected[owner] = max(move['last'], protected.get(owner, -1))
    for a, z in v.seq.items():
        team = v.team[z[0]]
        if a in v.reserved or v.role[z[0]] != 'goalkeeper' or team is None:
            continue
        dt = np.diff(v.ts[z])
        jumps = np.linalg.norm(np.diff(v.xy[z], axis=0), axis=1) > v.v.max_physical_speed * dt + POSITION_TOLERANCE_M
        enlarged = v.width[z[1:]] >= 1.35 * v.width[z[:-1]]
        for pos in np.flatnonzero(jumps & enlarged & (dt > 0) & (dt <= 0.12)):
            i = z[pos]
            x, y = v.xy[i]
            if min(x, v.v.length_m - x) > 7 or abs(y - v.v.width_m / 2) > 5:
                continue
            lo, hi = np.searchsorted(v.ts, [v.ts[i], v.ts[i] + 2 * v.limit])
            nearby = [
                int(t)
                for t in np.unique(v.ids[lo:hi])
                if t != a
                and t not in v.reserved
                and v.team[v.seq[t][0]] == team
                and v.role[v.seq[t][0]] in ('player', 'goalkeeper')
            ]
            for b in nearby:
                w = v.seq[b]
                if v.role[w[0]] != 'player' or v.frame[w[-1]] < v.frame[i]:
                    continue
                m = np.searchsorted(v.frame[w], v.frame[i], side='right')
                if m < 6 or v.frame[w[m - 1]] != v.frame[i] or len(w) - m > 2:
                    continue
                for c in nearby:
                    successor = v.seq[c]
                    if not 0.2 < v.ts[successor[0]] - v.ts[i] <= 2 * v.limit:
                        continue
                    if any(protected.get(t, -1) >= v.frame[i] for t in [a, b, c]):
                        continue
                    event = dict(mode='shared_box', tracks=[a, b, c], at=float(v.ts[i]), reason='geometry')
                    plan = _candidate(v, z[: pos + 1], z[pos + 1 :], w[:m], successor, event)
                    journal.append(event)
                    if plan is not None:
                        yield plan


def _shared(v, keepers, journal):
    rows, venue = v.rows, v.v
    plans = list(_plans(v, keepers, journal))
    if not plans:
        return rows
    counts = Counter(t for plan in plans for t in plan.event['tracks'])
    ids = v.ids.copy()
    feet = v.foot.copy()
    paths = v.seq.copy()
    touched = set()
    covered = np.zeros(len(rows), bool)
    ignored = np.zeros(len(rows), bool)
    fresh = int(max(v.ids.max(), v.raw.max(), v.frag.max())) + 1
    for plan in plans:
        e = plan.event
        a, b, c = e['tracks']
        if any(counts[t] > 1 for t in [a, b, c]):
            e['reason'] = 'ambiguous'
            continue
        owner_paths = {a: plan.keeper, b: plan.field}
        if any(np.any(np.diff(v.frame[z]) <= 0) or np.any(np.diff(v.ts[z]) <= 0) for z in owner_paths.values()):
            e['reason'] = 'overlap'
            continue
        changed = plan.keeper[np.isin(v.frame[plan.keeper], [q['frame'] for q in e['feet']])]
        trial_feet = feet.copy()
        trial_feet[changed] = [q['after'] for q in e['feet']]
        trial = pl.concat(
            [
                rows[z].with_columns(
                    track_id=pl.lit(t, dtype=pl.Int32),
                    foot_x=pl.Series(trial_feet[z, 0]),
                    foot_y=pl.Series(trial_feet[z, 1]),
                )
                for t, z in owner_paths.items()
            ]
        )
        state = project_tracks(trial, venue)
        estimates = [[a, q['frame'], *q['after']] for q in e['feet']]
        quality = audit_steps(mark_interpolated(state, trial, estimates), venue.max_physical_speed)
        if quality.invalid or quality.jumps:
            e['reason'] = 'projection'
            continue
        feet = trial_feet
        for t, z in owner_paths.items():
            ids[z] = t
        paths.update(owner_paths)
        paths.pop(c)
        touched.update((a, b, c))
        covered[plan.covered] = True
        ignored[plan.duplicates] = True
        ids[plan.duplicates] = fresh
        e['ignored'] = [[fresh, int(v.frame[i])] for i in plan.duplicates]
        fresh += 1
        e['reason'] = 'accepted'
    if not touched:
        return rows
    out = _materialize(v, rows, paths, ids, touched)
    team, role = v.team.copy(), v.role.copy()
    for t in sorted(touched.intersection(paths)):
        team[paths[t]] = v.team[v.seq[t][0]]
        role[paths[t]] = v.role[v.seq[t][0]]
    team[ignored] = None
    role[ignored] = 'unknown'
    out = out.with_columns(
        team=pl.Series(team, dtype=pl.String),
        role=pl.Series(role, dtype=pl.String),
        foot_x=pl.Series(feet[:, 0], dtype=pl.Float32),
        foot_y=pl.Series(feet[:, 1], dtype=pl.Float32),
        visibility=pl.when(pl.Series(covered | ignored)).then(pl.lit('occluded')).otherwise(pl.col('visibility')),
    )
    return out


def _field_support(v, event, profile, team):
    """Two distinct simultaneous teammates must beat every opposing shirt."""
    at = event['at']
    lo, hi = np.searchsorted(v.ts, [at - 1, at + 1])
    exclude = [*event['tracks'], event['witness']]
    sources = set(v.raw[np.concatenate([v.seq[t] for t in exclude])])
    peers, rivals = {}, {}
    for tid in np.unique(v.ids[lo:hi]):
        seq = v.seq[tid]
        start = seq[0]
        if v.role[start] != 'player' or v.team[start] not in ('A', 'B') or not sources.isdisjoint(v.raw[seq]):
            continue
        clean = seq[v.clean[seq] & (abs(v.ts[seq] - at) <= 5)]
        if len(clean) < 32:
            continue
        shirt = np.median(v.kit[clean, 0], axis=0)
        bank = peers if v.team[start] == team else rivals
        bank[int(tid)] = float(np.linalg.norm(profile.kit[0] - shirt, axis=1).mean())
    if len(rivals) < 2 or not np.isfinite([*rivals.values(), *peers.values()]).all():
        return False
    event.update(peers={str(k): d for k, d in peers.items()}, rivals={str(k): d for k, d in rivals.items()})
    for a, b in combinations(peers, 2):
        x, y = v.seq[a], v.seq[b]
        if not set(v.raw[x]).isdisjoint(v.raw[y]):
            continue
        common = np.intersect1d(v.frame[x[(x >= lo) & (x < hi)]], v.frame[y[(y >= lo) & (y < hi)]])
        distance = max(peers[a], peers[b])
        if len(common) >= 5 and distance <= 15 and min(rivals.values()) - distance >= 15:
            event['field_votes'] = [a, b]
            return True
    return False


def _hidden_field(v, tail, witness, event):
    """Confirm a hidden player from the next clean section of its raw detection.

    The existing physical split remains untouched. Follow the registered top
    of the box through the occlusion, without using any hidden crop for ReID.
    """
    clean = witness[v.clean[witness]]
    if not len(clean) or v.ts[clean[0]] - v.ts[tail[0]] > 2:
        return False
    seq = np.r_[tail, witness[: v.rank[clean[0]] + 1]]
    height = v.box[seq, 3] - v.box[seq, 1]
    dt = np.diff(v.ts[seq])
    if (
        not v.inside[seq].all()
        or not np.isfinite(v.xy[seq]).all()
        or not np.isfinite(v.box[seq]).all()
        or not (height > 0).all()
        or not (v.width[seq] > 0).all()
        or np.any((dt <= 0) | (dt > 0.08 + 1e-6))
        or _coverage(v.box[[tail[-1]]], v.box[[witness[0]]])[0] < 0.8
        or _at_bench(v.v, v.xy[seq])
        or not v.camera.continuous(v.frame[seq[[0, -1]]], v.ts[seq[[0, -1]]], event, False)
    ):
        return False
    heads = v.camera.heads(v.frame[seq], v.box[seq])
    if heads is None:
        return False
    shift = np.linalg.norm(np.diff(heads, axis=0), axis=1) / np.minimum(height[:-1], height[1:])
    event.update(head_step=float(shift.max()), witness_frame=int(v.frame[clean[0]]))
    return shift.max() <= 0.12


def _exchange(v, a, b, witness, pos, journal):
    z, w, next_field = v.seq[a], v.seq[b], v.seq[witness]
    i, j = z[pos - 1 : pos + 1]
    split = np.searchsorted(v.ts[w], v.ts[i], side='right')
    if not 0 < split < len(w):
        return
    l, r = w[split - 1 : split + 1]
    # Both original paths disappear during one contact. The new keeper
    # reappears first, while the other player remains covered for longer.
    if (
        not v.ts[i] - 0.08 <= v.ts[l] <= v.ts[i] < v.ts[r] < v.ts[j]
        or v.ts[r] - v.ts[l] < 0.1
        or v.ts[j] - v.ts[r] > 0.25
        or v.ts[l] - v.ts[w[0]] < 0.5
        or v.ts[i] - v.ts[z[0]] < 3
        or v.ts[w[-1]] - v.ts[r] < 3
        or not v.step(i, r)
        or not v.step(l, j)
    ):
        return
    left = np.searchsorted(v.frame[z], v.frame[l])
    right = np.searchsorted(v.frame[w], v.frame[j])
    if left >= len(z) or right >= len(w) or v.frame[z[left]] != v.frame[l] or v.frame[w[right]] != v.frame[j]:
        return
    coverage = _coverage(v.box[[z[left], j]], v.box[[l, w[right]]])
    old = np.linalg.norm(v.xy[[i, l]] - v.xy[[j, r]], axis=1)
    new = np.linalg.norm(v.xy[[i, l]] - v.xy[[r, j]], axis=1)
    if not (coverage.min() >= 0.3 and (old - new).min() >= 0.5 and new.sum() < 0.65 * old.sum()):
        return
    event = dict(
        mode='hidden_field',
        tracks=[a, b],
        witness=witness,
        at=float(v.ts[i]),
        frames=v.frame[[i, l, j, r]].tolist(),
        coverage=coverage.tolist(),
        reason='witness',
        original_m=old.tolist(),
        alternative_m=new.tolist(),
    )
    journal.append(event)
    if not _hidden_field(v, z[pos:], next_field, event):
        return
    event['reason'] = 'appearance'
    profiles = [
        v.profile(seq, before)
        for seq, before in [(z[:pos], True), (w[:split], True), (next_field, False), (w[split:], False)]
    ]
    if any(p is None or p.samples < 3 or len(p.chroma) < 10 or not np.isfinite(p.kit).all() for p in profiles):
        return
    keeper, player, field, goal = profiles
    original = [_match(keeper, field), _match(player, goal)]
    corrected = [_match(keeper, goal), _match(player, field)]
    event.update(original=original, alternative=corrected)
    kg, pf = corrected
    if not (
        min(keeper.samples, goal.samples, field.samples) >= 10
        and kg['cosine'] >= 0.92
        and pf['cosine'] >= 0.8
        and max(kg['shirt'], kg['shorts'], pf['shorts']) < 8
        and all(
            q['cosine'] - p['cosine'] >= 0.08 and p['shirt'] - q['shirt'] >= 3 and p['shorts'] - q['shorts'] >= 5
            for p, q in zip(original, corrected, strict=True)
        )
    ):
        return
    event['reason'] = 'team_conflict'
    team = v.team[next_field[0]]
    if not _field_support(v, event, field, team):
        return
    paths = {a: np.r_[w[:split], z[pos:]], b: np.r_[z[:pos], w[split:]]}
    reason = v.validate(paths, event, v.ids)
    if reason != 'accepted':
        event['reason'] = reason
        return
    event.update(verified_team=team, field_owner=a, keeper_owner=b, feet=[], ignored=[], duplicates=[])
    return event, paths


def _exchanges(v, protected, journal):
    # Only use a unique raw continuation as a witness, never as a new link.
    tails = Counter(v.previous.values())
    eligible = {
        t
        for t, z in v.seq.items()
        if t not in protected
        and v.team[z[0]] in ('A', 'B')
        and v.role[z[0]] == 'player'
        and (v.frag[z] == v.frag[z[0]]).all()
        and (v.raw[z] == v.raw[z[0]]).all()
    }
    for witness, a in v.previous.items():
        if a not in eligible or witness not in eligible or tails[a] != 1 or a in v.previous:
            continue
        z = v.seq[a]
        if v.team[z[0]] == v.team[v.seq[witness][0]]:
            continue
        for pos in np.flatnonzero(np.diff(v.ts[z]) >= 0.2) + 1:
            i, j = z[pos - 1 : pos + 1]
            x, y = v.xy[i]
            if (
                v.ts[j] - v.ts[i] > v.limit
                or v.ts[z[-1]] - v.ts[j] > 2
                or v.clean[z[pos:]].any()
                or min(x, v.v.length_m - x) > 4
                or abs(y - v.v.width_m / 2) > 4
            ):
                continue
            for b in v.near(i, j):
                if (
                    b not in eligible
                    or b in v.previous
                    or tails[b]
                    or v.team[v.seq[b][0]] != v.team[i]
                    or v.raw[v.seq[b][0]] == v.raw[i]
                ):
                    continue
                proposal = _exchange(v, a, b, witness, pos, journal)
                if proposal:
                    yield proposal


def repair_keeper_contacts(rows, venue, features, kit, registration, motion, keepers):
    """Restore both owners atomically and retain duplicate boxes for audit only."""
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
    v = _ContactView(rows, venue, features, kit, registration, motion)
    journal = []
    out = _shared(v, keepers, journal)
    protected = set(v.reserved)
    for e in [*keepers, *journal]:
        if e['reason'] == 'accepted':
            protected.update(e.get('tracks', ()))
            for move in e.get('moves', ()):
                protected.update((move['source'], move['owner']))
    if out is not rows:
        v = _ContactView(out, venue, features, kit, registration, motion)
    proposals = list(_exchanges(v, protected, journal))
    counts = Counter(t for e, _ in proposals for t in [*e['tracks'], e['witness']])
    pending = []
    for event, pair in proposals:
        if any(counts[t] > 1 for t in [*pair, event['witness']]) or counts.keys() & set(event['field_votes']):
            event['reason'] = 'ambiguous'
        else:
            pending.append((event, pair))
    # Allocate fragment IDs once for the complete batch. Removing a failed
    # proposal can affect role competition, so re-check survivors together.
    while pending:
        paths = {t: z for _, pair in pending for t, z in pair.items()}
        ids = v.ids.copy()
        teams = v.team.copy()
        for event, pair in pending:
            for t, seq in pair.items():
                ids[seq] = t
                teams[seq] = event['verified_team']
        trial = _materialize(v, out, paths, ids, set(paths))
        trial = trial.with_columns(team=pl.Series(teams, dtype=pl.String))
        # A field player's team alone cannot establish the keeper's team.
        # Require the downstream resolver to independently recognise that keeper.
        _, roles = resolve_goalkeepers(trial, venue, features, kit, registration, motion)
        decisions = {e['track_id']: e for e in roles}
        verified = []
        for event, pair in pending:
            keeper = decisions.get(event['keeper_owner'])
            field = decisions.get(event['field_owner'])
            if (
                not keeper
                or keeper['reason'] != 'repeated_keeper'
                or keeper['team'] != event['verified_team']
                or (field and field['role'] != 'player')
                or any(r['track'] in paths for r in keeper['keepers'])
            ):
                event['reason'] = 'unconfirmed_keeper'
                continue
            verified.append((event, pair))
        if len(verified) == len(pending):
            for event, _ in verified:
                event.update(reason='accepted', keeper_votes=decisions[event['keeper_owner']]['keepers'])
            out = trial
            break
        pending = verified
    return out.sort('frame_id', 'track_id'), journal
