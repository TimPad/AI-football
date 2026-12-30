"""V53: reciprocal changes of owner inside otherwise homogeneous outfield IDs.

A broken path may bracket a continuous one that changed owners during contact.
The two outer measurements must identify each other in *both* directions.
No label votes from the mixed boxes enter the appearance galleries.
"""

import numpy as np

from aifootball.perception.keeper_bridges import _seam, interpolate
from aifootball.perception.keeper_crossings import _publish, _split, _validate
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _Court, _coverage, _match
from aifootball.perception.keeper_sequences import _event
from aifootball.perception.reciprocal_switches import contact_peaks
from aifootball.perception.teammate_exchanges import teammate_candidates


def _field(v, q):
    return len(q) >= 6 and v.team[q[0]] in ('A', 'B') and _same(v, q, 'player', v.team[q[0]])


def _votes(v):
    """Signed kit distance to the two galleries. Positive means A."""
    clean = v.clean & (v.role == 'player')
    groups = [v.kit[clean & (v.team == t)] for t in 'AB']
    if min(map(len, groups)) < 36:
        return None
    a, b = (np.median(x, axis=0) for x in groups)
    scale = np.linalg.norm(a - b)
    if not np.isfinite(scale) or scale < 35:
        return None
    da, db = (np.linalg.norm((v.kit - ref).reshape(len(v.ids), -1), axis=1) for ref in (a, b))
    return (db - da) / scale


def _sides(v, scores, parts, when):
    if scores is None:
        return None
    result = []
    for q in parts:
        z = q[v.clean[q] & (abs(v.ts[q] - when) < 5)][:34]
        if len(z) < 6:
            return None
        result.append(float(np.median(scores[z])))
    if min(map(abs, result)) < 0.15 or max(map(abs, result)) < 0.45:
        return None
    a, b, c, d = result
    if a * b >= 0 or a * d <= 0 or b * c <= 0:
        return None
    return result


def _teams(scores):
    return ['A' if x > 0 else 'B' for x in scores[:2]]


def _brackets(v):
    """Enumerate short gaps with an independent, simultaneous path on both sides."""
    paths = [(k, q) for k, q in v.seq.items() if _field(v, q)]
    starts = np.array([q[0] for _, q in paths], dtype=int)
    for b, left in paths:
        j = left[-1]
        when = v.ts[j]
        for i in starts[(v.ts[starts] > when) & (v.ts[starts] <= when + v.limit)]:
            if np.linalg.norm(v.xy[j] - v.xy[i]) > 4:
                continue
            c = int(v.ids[i])
            for a in v.near(j, i):
                z = v.seq[a]
                if a == c or not _field(v, z) or v.ts[z[0]] > when - 0.18 or v.ts[z[-1]] < v.ts[i] + 0.18:
                    continue
                x, y = _split(v, z, v.frame[j])
                yield a, b, c, when, (x[::-1], left[::-1], y, v.seq[c])


def _evidence(v, plan, parts, when):
    profiles = []
    for q in parts:
        z = q[abs(v.ts[q] - when) < 5][:130]
        profile = v.profile(z, False)
        if profile is None:
            return 'missing_profile'
        profiles.append(profile)
    cross = [_match(profiles[i], profiles[3 - i]) for i in (0, 1)]
    direct = [_match(profiles[i], profiles[i + 2]) for i in (0, 1)]
    plan.event['appearance'] = dict(cross=cross, direct=direct)
    if any(m['cosine'] < 0.78 or m['shirt'] > 34 or m['shorts'] > 25 for m in cross):
        return 'weak_profile'
    if sum(m['cosine'] for m in cross) - sum(m['cosine'] for m in direct) < 0.08:
        return 'reid'
    if sum(m['shirt'] + m['shorts'] for m in direct) - sum(m['shirt'] + m['shorts'] for m in cross) < 25:
        return 'kit'
    return None


def _cut(v, scores, first, second, when, sign):
    """Locate a switch between verified anchors, without updating either gallery.

    Limit individual colour contributions at the contact. Resolve close cuts by
    continuity of the top of each box (feet can disappear during the overlap).
    """
    x, y = [q[abs(v.ts[q] - when) <= 1.65] for q in (first, second)]
    if not len(x) or not len(y):
        return None
    _, u, w = np.intersect1d(v.frame[x], v.frame[y], return_indices=True, assume_unique=True)
    near = _coverage(v.box[x[u]], v.box[y[w]]) > 0.17
    if max(np.diff(v.ts[y]), default=0) >= 0.18:
        # A player can disappear just before two boxes intersect. Require
        # near-touching, simultaneous approaches next to a real detection gap.
        centers = (v.box[x[u], :2] + v.box[x[u], 2:]) * 0.5
        h = v.box[x[u], 3] - v.box[x[u], 1]
        near |= (np.linalg.norm(centers - (v.box[y[w], :2] + v.box[y[w], 2:]) * 0.5, axis=1) < 0.45 * h) & (
            abs(v.ts[x[u]] - when) < 0.16
        )
    if not near.any():
        return None
    overlap = v.ts[x[u[near]]]
    indices = np.r_[x, y]
    weights = np.where(v.clean[indices], 1, 0.35)
    delta = sign * np.r_[scores[x], -scores[y]].clip(-0.5, 0.5) * weights
    heads = v.camera.heads(v.frame[indices], v.box[indices])
    if heads is None:
        return None
    heights = v.box[indices, 3] - v.box[indices, 1]
    options = []
    for frame in np.unique(v.frame[indices]):
        i, j = np.searchsorted(v.frame[x], frame), np.searchsorted(v.frame[y], frame)
        if not (0 < i < len(x) and 0 < j < len(y)):
            continue
        j += len(x)
        before, after = indices[[i - 1, j - 1]], indices[[j, i]]
        dt = v.ts[after] - v.ts[before]
        if np.any(dt <= 0) or np.any(dt > v.limit) or min(abs(overlap - v.ts[after].min())) > 0.5:
            continue
        distance = np.linalg.norm(heads[[i - 1, j - 1]] - heads[[j, i]], axis=1)
        scale = np.maximum(1, heights[[i - 1, j - 1]] + heights[[j, i]]) * 0.5
        travel = distance / scale / (1 + 4 * dt)
        crossed = v.frame[indices] < frame
        # A visible, unambiguous colour must not change sides early while a
        # second player is still in view. An unobserved peak can fall in a gap.
        clean = v.clean[indices] & (abs(v.ts[indices] - v.ts[after].min()) < 0.35)
        if np.any((delta < -0.32) & crossed & clean) or np.any((delta > 0.32) & ~crossed & clean):
            continue
        # Do not move an extended stretch of clean observations to
        # the opposite side to accommodate a distant crossing.
        if np.count_nonzero(((delta < -0.32) & crossed | (delta > 0.32) & ~crossed) & v.clean[indices]) > 7:
            continue
        vote = delta[crossed].sum()
        if np.min(dt) > 0.07:
            vote += 0.12
        options.append((float(vote - travel.sum()), int(frame)))
    if not options:
        return None
    frame = max(options)[1]
    # Only one box reappeared during a joint gap. If the first crop is
    # mixed and switches support, place the boundary at reacquisition.
    i, j = np.searchsorted(v.frame[x], frame), np.searchsorted(v.frame[y], frame)
    if i >= 2 and v.frame[x[i]] == frame and v.frame[y[j - 1]] < v.frame[x[i - 2]] and v.frame[y[j]] > frame:
        a, b, c = x[i - 2 : i + 1]
        if (
            v.ts[b] - v.ts[a] > 1.5 * (v.ts[c] - v.ts[b])
            and not v.clean[b]
            and abs(scores[b]) < 0.2
            and sign * scores[a] > 0.35
            and sign * scores[c] <= 0
            and np.linalg.norm(v.xy[a] - v.xy[b]) > np.linalg.norm(v.xy[b] - v.xy[c]) + 0.25
            and any(f == v.frame[b] for _, f in options)
        ):
            return int(v.frame[b])
    return frame


def _connect(v, plan, path, i):
    if _seam(v, plan, path[:i], path[i:]):
        return True
    # Longer clipped crops may place feet off court. Bound the reconstruction
    # by two visible measurements, never extrapolate from one side.
    for n in range(3, 6):
        for start, end in ((i - 1 - n, i), (i - 1, i + n)):
            if start < 0 or end >= len(path):
                continue
            q = path[start : end + 1]
            middle = q[1:-1]
            if v.clean[middle].any() or v.inside[middle].all() or np.max(np.diff(v.ts[q])) > 0.25:
                continue
            height = v.box[q, 3] - v.box[q, 1]
            normal = np.median(height[[0, -1]])
            if normal <= 0 or np.median(height[1:-1]) > 0.83 * normal:
                continue
            heads = v.camera.heads(v.frame[q], v.box[q])
            if heads is None or np.any(
                np.linalg.norm(np.diff(heads, axis=0), axis=1) > normal * (0.35 + 3 * np.diff(v.ts[q]))
            ):
                continue
            if interpolate(v, plan, q):
                return True
    return False


def _short_team(v, scores, head, tail, team):
    """For a short fully covered participant require an independent, clean
    continuation in the same raw source. It supplies a label, never a link."""
    if scores is None or len(head) < 6 or len(tail) < 6 or len(head) + len(tail) > 50:
        return None
    if v.clean[head].any() or v.clean[tail].any():
        return None
    last = tail[-1]
    rival = 'B' if team == 'A' else 'A'
    sign = 1 if rival == 'A' else -1
    if min(np.median(scores[q] * sign) for q in (head, tail)) < 0.15 or np.mean(scores[tail] * sign > 0.28) < 0.75:
        return None
    witnesses = []
    for k, z in v.seq.items():
        first = z[0]
        if v.raw[first] != v.raw[last] or not 0 < v.ts[first] - v.ts[last] <= 0.08:
            continue
        if not _same(v, z, 'player', rival) or not v.camera.continuous(
            v.frame[[last, first]], v.ts[[last, first]], {}, False
        ):
            continue
        points = z[v.clean[z] & (v.ts[z] - v.ts[first] < 2)][:24]
        if len(points) >= 10 and np.median(sign * scores[points]) > 0.35:
            witnesses.append(k)
    return (rival, witnesses[0]) if len(witnesses) == 1 else None


def _terminal(v, scores, a, b, when):
    """Both IDs disappear shortly after contact. A simultaneous reversal of
    top edges or a missing measurement must corroborate the two colour changes."""
    x, y = v.seq[a], v.seq[b]
    if abs(v.ts[x[-1]] - v.ts[y[-1]]) > 0.5 or v.team[x[0]] == v.team[y[0]]:
        return
    sign = 1 if v.team[x[0]] == 'A' else -1
    frame = _cut(v, scores, x, y, when, sign)
    if frame is None:
        return
    left, right = _split(v, x, frame)
    other, exit_ = _split(v, y, frame)
    if min(map(len, (left, right, other, exit_))) < 8:
        return
    for z, sg in ((left, sign), (other, -sign)):
        q = z[v.clean[z] & (abs(v.ts[z] - when) < 4)][-40:]
        if len(q) < 12 or np.median(scores[q] * sg) < 0.40:
            return
    if max(v.ts[right[-1]] - v.ts[right[0]], v.ts[exit_[-1]] - v.ts[exit_[0]]) > 1.25:
        return
    tails = [-sign * scores[right], sign * scores[exit_]]
    votes = [float(np.median(z)) for z in tails]
    if min(votes) < 0.1 or max(votes) < 0.4 or min(np.mean(z > 0) for z in tails) < 0.72:
        return
    u, w = left[-1], other[-1]
    i, j = right[0], exit_[0]
    if v.frame[u] != v.frame[w] or _coverage(v.box[[u]], v.box[[w]])[0] < 0.20:
        return
    h = np.mean(v.box[[u, w], 3] - v.box[[u, w], 1])
    before, after = v.box[u, 1] - v.box[w, 1], v.box[i, 1] - v.box[j, 1]
    reversal = before * after < 0 and min(abs(before), abs(after)) > 0.12 * h
    if not reversal and not (v.frame[i] != v.frame[j] and min(votes) > 0.32):
        return
    plan = _event('terminal', a)
    plan.event.update(tracks=[a, b], votes=votes, head_flip=bool(reversal))
    yield plan, _route(v, plan, a, b, x, y, frame, [v.team[u], v.team[w]])


def _colours(v, scores):
    if scores is None:
        return
    # Endpoints near a clash may be labelled by the majority of either path.
    # Require four independent samples and an advantage over the original
    # assignment whenever both players are reacquired.
    meetings = contact_peaks(v.ids, v.frame, np.rint(v.ts * 1e6).astype(np.int64), v.box)
    for a, b, us in meetings:
        when = us / 1e6
        x, y = v.seq[a], v.seq[b]
        if min(v.ts[x[-1]], v.ts[y[-1]]) < when + 0.12 or max(v.ts[x[0]], v.ts[y[0]]) > when - 0.32:
            continue
        if v.role[x[0]] != 'player' or v.role[y[0]] != 'player':
            continue
        p, q = _split(v, x, v.frame[np.searchsorted(v.ts, when)])
        r, s = _split(v, y, v.frame[np.searchsorted(v.ts, when)])
        parts = (p[::-1], r[::-1], q, s)
        votes = _sides(v, scores, parts, when)
        if votes is None:
            if max(v.ts[x[-1]], v.ts[y[-1]]) < when + 1.6 and _field(v, x) and _field(v, y):
                yield from _terminal(v, scores, a, b, when)
            continue
        if not _field(v, x) or not _field(v, y):
            continue
        plan = _event('mixed_kits', a)
        plan.event.update(tracks=[a, b], votes=votes)
        reason = _evidence(v, plan, parts, when)
        if not reason:
            frame = _cut(v, scores, x, y, when, np.sign(votes[0]))
            reason = 'contact' if frame is None else _route(v, plan, a, b, x, y, frame, _teams(votes))
        yield plan, reason


def _return_interval(v, scores, x, y, frame, sign):
    """Catch a second, bounded exchange after an exit. The player carried
    on a single surviving box must also be identifiable on both sides.
    Return to the original assignment at the first simultaneous separation."""
    lo = np.searchsorted(v.frame[y], frame)
    if lo == len(y):
        return None
    single = ~np.isin(v.frame[y], v.frame[x])
    changed = (scores[y] * sign < -0.35) & (v.frame[y] >= frame)
    runs = np.flatnonzero(changed)
    for q in np.split(runs, np.flatnonzero(np.diff(runs) > 1) + 1):
        if len(q) < 7 or q[0] < lo + 8 or q[-1] + 1 >= len(y) or v.ts[y[q[-1]]] - v.ts[y[q[0]]] > 0.65:
            continue
        if v.ts[y[q[-1] + 1]] - v.ts[y[lo]] > 2.5:
            continue
        if not (single[q[-1]] and single[q].sum() >= 3 and not single[q[0]] and not single[q[-1] + 1]):
            continue
        if v.clean[y[q]].sum() < 3 or np.median(sign * scores[y[q[0] - 6 : q[0]]]) < 0.08:
            continue
        start, stop = v.frame[y[[q[0], q[-1] + 1]]]
        l, r = np.searchsorted(v.frame[x], [start, stop])
        if r - l < 3 or l < 5 or r + 1 >= len(x) or not np.array_equal(v.frame[x[[l, r]]], [start, stop]):
            continue
        observed = x[l:r]
        if np.any(v.clean[observed] & (sign * scores[observed] < -0.32)):
            continue
        if np.median(scores[x[l - 5 : l]] * sign) > -0.25 or np.median(scores[x[r : r + 2]] * sign) > -0.35:
            continue
        if np.min(_coverage(v.box[x[[l, r]]], v.box[y[[q[0], q[-1] + 1]]])) < 0.15:
            continue
        return int(start), int(stop)
    return None


def _route(v, plan, a, b, x, y, frame, teams):
    plan.event.update(cut=frame, teams=teams)
    for owner, left, right, team in ((a, x, y, teams[0]), (b, y, x, teams[1])):
        first, _ = _split(v, left, frame)
        _, last = _split(v, right, frame)
        if not len(first) or not len(last):
            return 'empty'
        if 'return_interval' in plan.event:
            start, stop = plan.event['return_interval']
            middle = left[(v.frame[left] >= start) & (v.frame[left] < stop)]
            q = np.r_[first, last[v.frame[last] < start], middle, last[v.frame[last] >= stop]]
        else:
            q = np.r_[first, last]
        for i in np.flatnonzero(np.diff(v.ids[q])) + 1:
            if not _connect(v, plan, q, i):
                return 'geometry'
        plan.path(owner, team, 'player', q)
    return None


def _relay(v, scores):
    if scores is None:
        return
    for a, b, c, when, parts in _brackets(v):
        votes = _sides(v, scores, parts, when)
        if votes is None:
            continue
        plan = _event('field_relay', a)
        plan.event.update(tracks=sorted([a, b, c]), votes=votes, bridge=[b, c])
        reason = _evidence(v, plan, parts, when)
        if not reason:
            x, y = v.seq[a], np.r_[v.seq[b], v.seq[c]]
            frame = _cut(v, scores, x, y, when, np.sign(votes[0]))
            if frame is not None:
                repeat = _return_interval(v, scores, x, y, frame, np.sign(votes[0]))
                if repeat:
                    plan.event['return_interval'] = list(repeat)
            reason = 'contact' if frame is None else _route(v, plan, a, b, x, y, frame, _teams(votes))
        yield plan, reason


def _chain(v, first, second):
    """Two contacts may share the same entire intermediate track. Compose
    them only if each uses it once, on the same team."""
    bridge = first.event['bridge'][1]
    if bridge != second.event['bridge'][0] or set(first.event['tracks']) & set(second.event['tracks']) != {bridge}:
        return None
    if first.event['cut'] >= second.event['cut'] or not first.estimates.keys().isdisjoint(second.estimates):
        return None
    z = v.seq[bridge]
    start = first.event['track_id']
    team, role, left = first.routes[start]
    side, _, right = second.routes[bridge]
    if side != team or not np.array_equal(left[-len(z) :], z) or not np.array_equal(right[: len(z)], z):
        return None
    joint = _event('successive', start)
    joint.event.update(
        cut=first.event['cut'],
        second_cut=second.event['cut'],
        via=bridge,
        appearance=[q.event['appearance'] for q in (first, second)],
        votes=[q.event['votes'] for q in (first, second)],
    )
    joint.estimates = first.estimates | second.estimates
    joint.routes = first.routes | second.routes
    del joint.routes[bridge]
    joint.path(start, team, role, left, right[len(z) :])
    return joint


def _relays(v, scores):
    pending = []
    for plan, reason in _relay(v, scores):
        if reason:
            yield plan, reason
        else:
            pending.append(plan)
    pending.sort(key=lambda plan: (plan.event['cut'], plan.event['track_id']))
    used = set()
    for i, plan in enumerate(pending):
        if i in used:
            continue
        links = [(j, _chain(v, plan, next_plan)) for j, next_plan in enumerate(pending) if j > i and j not in used]
        viable = [(j, result) for j, result in links if result is not None]
        if len(viable) == 1:
            j, plan = viable[0]
            used.add(j)
        yield plan, None


def _pairs(v, scores, candidates):
    for candidate in candidates:
        a, b, frame = (int(candidate[key]) for key in ('first', 'second', 'frame'))
        x, y = v.seq[a], v.seq[b]
        plan = _event('teammates', a)
        plan.event.update(tracks=sorted([a, b]), cut=frame, appearance=candidate['evidence'])
        if a == b or not _field(v, x) or not _field(v, y) or v.team[x[0]] != v.team[y[0]]:
            yield plan, 'labels'
            continue
        p, q = _split(v, x, frame)
        r, s = _split(v, y, frame)
        if min(map(len, (p, q, r, s))) < 4:
            yield plan, 'empty'
            continue
        teams = [v.team[x[0]], v.team[y[0]]]
        votes = _sides(v, scores, (p[::-1], r[::-1], q, s), v.ts[q[0]])
        if votes is not None:
            plan.event.update(mode='mixed_kits', votes=votes, motion=candidate['evidence'])
            reason = _evidence(v, plan, (p[::-1], r[::-1], q, s), v.ts[q[0]])
            if reason:
                yield plan, reason
                continue
            teams = _teams(votes)
        else:
            for index, (left, right) in enumerate(((p, s), (r, q))):
                witness = _short_team(v, scores, left, right, teams[index])
                if witness:
                    teams[index], plan.event['team_witness'] = witness
                    plan.event['mode'] = 'short_track'
        yield plan, _route(v, plan, a, b, x, y, frame, teams)


def repair_field_exchanges(rows, venue, features, kit, registration, motion, contacts):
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
    ordered = rows.with_row_index('_position').sort('ts', 'frame_id', 'track_id')
    v = _Court(ordered, venue, features, kit, registration, motion)
    for event in contacts:
        if event['reason'] == 'accepted':
            v.reserved.update(event.get('tracks', []))
            v.reserved.update(i for i, _ in event.get('ignored', []))
            for move in event.get('moves', []):
                v.reserved.update((move['owner'], move['source']))
    scores = _votes(v)
    candidates = teammate_candidates(ordered, features, kit)
    journal, plans = [], []
    for group in (_relays(v, scores), _colours(v, scores), _pairs(v, scores, candidates)):
        for plan, reason in group:
            event = plan.event
            reason = reason or _validate(v, plan)
            journal.append(event)
            if reason:
                event['reason'] = reason
                continue
            event['routes'] = [
                dict(owner=t, team=team, role=role, frames=v.frame[q[[0, -1]]].tolist(), count=len(q))
                for t, (team, role, q) in plan.routes.items()
            ]
            plans.append(plan)
    return _publish(v, plans).sort('_position').drop('_position'), journal
