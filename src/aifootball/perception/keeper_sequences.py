"""V52. Reconcile concurrent keeper views and delayed changes of ownership.

Review mixed IDs and alternating keeper detections. Partition all observations
on the frozen paths before testing new links. Never vote a label across a cut.
"""

from collections import defaultdict
from copy import copy

import numpy as np

from aifootball.perception.keeper_bridges import early, interpolate, late_exchange, reciprocal, separation, wide_view
from aifootball.perception.keeper_crossings import _other_rows, _Plan, _publish, _split, _validate
from aifootball.perception.keeper_exits import crouching, delayed, field_shadow
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_relay import relay
from aifootball.perception.keeper_repair import _Court, _coverage
from aifootball.perception.keeper_scramble import scramble


def _event(mode, k):
    return _Plan(dict(mode=mode, track_id=k, appearance={}, edges=[], ignored=[], feet=[]))


def _nested(v, a, b):
    """The same top edge or the same feet, including partial crops."""
    x, y = v.box[a], v.box[b]
    h = np.minimum(x[:, 3] - x[:, 1], y[:, 3] - y[:, 1])
    w = np.minimum(x[:, 2] - x[:, 0], y[:, 2] - y[:, 0])
    dx = np.abs(x[:, [0, 2]] - y[:, [0, 2]])
    top = (np.abs(x[:, 1] - y[:, 1]) <= 0.13 * h) & (dx.max(axis=1) <= 0.55 * w)
    feet = (np.abs(x[:, 3] - y[:, 3]) <= 0.05 * h) & (dx.max(axis=1) <= 0.25 * w)
    side = (
        (dx.min(axis=1) <= 0.13 * w)
        & (dx.max(axis=1) <= 1.4 * w)
        & (np.abs(x[:, 1] - y[:, 1]) <= 0.13 * h)
        & (np.abs(x[:, 3] - y[:, 3]) <= 0.08 * h)
    )
    return (v.ts[a] == v.ts[b]) & (_coverage(x, y) >= 0.95) & (top | feet | side)


def _components(v, mixed):
    # A track may repeatedly alternate with more than one secondary view.
    # Require a same-frame witness for *every* anonymous observation.
    graph = defaultdict(set)
    witness = {}
    for k in mixed:
        z = v.seq[k]
        other = z[v.role[z] != 'goalkeeper']
        if not len(other) or (v.role[other] != 'unknown').any():
            continue
        team = v.team[z[v.role[z] == 'goalkeeper'][0]]
        for i in other:
            q = _other_rows(v, i)
            q = q[(v.role[q] == 'goalkeeper') & (v.team[q] == team)]
            if len(q) == 1 and _nested(v, np.array([i]), q)[0]:
                t = int(v.ids[q[0]])
                graph[k].add(t)
                graph[t].add(k)
                witness[i] = q[0]
    seen = set()
    for k in sorted(graph):
        if k in seen:
            continue
        group = {k}
        stack = [k]
        while stack:
            new = graph[stack.pop()] - group
            stack.extend(sorted(new))
            group.update(new)
        seen.update(group)
        yield sorted(group), witness


def _crop(v, plan, path, j, witnesses):
    """A cropped detection can place the feet several metres above the floor.

    Use only short, bracketed runs of simultaneous nested boxes. Both anchors
    must be measured and the upper box must move continuously in registered space.
    """
    a, b = j, j + 1
    while a >= 0 and path[a] in witnesses:
        a -= 1
    while b < len(path) and path[b] in witnesses:
        b += 1
    if a < 0 or b >= len(path) or not 1 <= b - a - 1 <= 8:
        return
    q = path[a : b + 1]
    left, right = q[0], q[-1]
    dt = v.ts[right] - v.ts[left]
    if not 0 < dt <= 0.3 or v.step(left, right) is None:
        return
    heads = v.camera.heads(v.frame[q], v.box[q])
    heights = v.box[q, 3] - v.box[q, 1]
    if heads is None or np.any(np.linalg.norm(np.diff(heads, axis=0), axis=1) > 0.2 * np.median(heights)):
        return
    interpolate(v, plan, q)


def _foreground(v, plan, main, unverified, team):
    """An entire anonymous tail can instead duplicate a passing field player.
    Confirm its clean continuation before merging the two keeper views."""
    t = int(v.ids[unverified[0]])
    if not 2 <= len(unverified) <= 8 or not np.array_equal(unverified, v.seq[t][-len(unverified) :]):
        return 'unverified_view'
    left, right = _split(v, main, v.frame[unverified[0]])
    if len(left) < 12 or len(right) < 12 or v.ids[left[-1]] != t or v.ids[right[0]] == t:
        return 'unverified_view'
    players = []
    for i in _other_rows(v, unverified[0]):
        q = v.seq[v.ids[i]]
        if not _same(v, q, 'player', team) or not np.array_equal(v.ts[q[-len(unverified) :]], v.ts[unverified]):
            continue
        if _nested(v, unverified, q[-len(unverified) :]).all():
            players.append(q)
    if len(players) != 1:
        return 'unverified_view'
    c = players[0]
    exits = [
        d
        for d in v.seq.values()
        if 0 < v.ts[d[0]] - v.ts[c[-1]] <= 0.08
        and v.raw[d[0]] == v.raw[unverified[-1]]
        and _same(v, d, 'player', v.team[d[0]])
    ]
    if (
        len(exits) != 1
        or not plan.evidence(v, 'field', c, exits[0], 0.90, 12, 12)
        or not plan.evidence(v, 'keeper', left, right, 0.9, 18, 12)
    ):
        return 'appearance'
    a = np.flatnonzero(v.inside[left])
    if not len(a) or len(left) - a[-1] > 4:
        return 'outside'
    for b in range(4):
        q = np.r_[left[a[-1] :], right[: b + 1]]
        if v.clean[q[1:-1]].any() or np.linalg.norm(v.xy[q[-1]] - v.xy[q[0]]) > 1:
            continue
        if interpolate(v, plan, q):
            break
    else:
        return 'feet'
    plan.path(int(v.ids[c[0]]), team, 'player', c, exits[0])
    plan.event['cut'] = int(v.frame[right[0]])
    return None


def _combine(v, plan, group, witness):
    z = np.sort(np.concatenate([v.seq[t] for t in group]))
    main = z[v.role[z] == 'goalkeeper']
    team = v.team[main[0]]
    if team not in ('A', 'B') or np.any(v.team[main] != team):
        return 'team'
    redundant = z[v.role[z] != 'goalkeeper']
    if any(v.team[i] is not None or v.clean[i] for i in redundant):
        return 'unverified_view'
    other = np.array([i for i in redundant if i not in witness], dtype=int)
    if len(other):
        reason = _foreground(v, plan, main, other, team)
        if reason:
            return reason
    verified = redundant[~np.isin(redundant, other)]
    confirmed = [witness[i] for i in verified]
    plan.event.update(witnesses=group, min_coverage=float(_coverage(v.box[verified], v.box[confirmed]).min()))
    for t in group:
        part = redundant[v.ids[redundant] == t]
        if len(part):
            plan.duplicates.extend(np.split(part, np.flatnonzero(np.diff(v.rank[part]) != 1) + 1))
    for j in np.flatnonzero(np.diff(v.ids[main])):
        if v.step(*main[j : j + 2]) is None:
            _crop(v, plan, main, j, set(confirmed))
            if j + 2 < len(main) and not plan.estimates and not v.clean[main[j + 1]]:
                # A single oversized detection between two close, low boxes.
                q = main[j : j + 3]
                h = v.box[q, 3] - v.box[q, 1]
                if h[1] > 1.8 * max(h[0], h[2]) and np.linalg.norm(v.xy[q[0]] - v.xy[q[-1]]) < 0.8:
                    interpolate(v, plan, q)
    plan.path(int(v.ids[main[0]]), team, 'goalkeeper', main)
    return None


def _alternating_pairs(v):
    """Two single-role paths can alternate without sharing a detection frame.

    Projecting them separately invents a second keeper at measured instants.
    Consider only adjacent sources with the same automatic team and role.
    """
    for team in ('A', 'B'):
        paths = sorted((z[0], k) for k, z in v.seq.items() if _same(v, z, 'goalkeeper', team))
        for (_, k), (start, t) in zip(paths, paths[1:]):
            if v.frame[start] < v.frame[v.seq[k][-1]]:
                yield k, t, team


def _alternate(v, plan, k, t, team):
    a, b = v.seq[k], v.seq[t]
    z = np.sort(np.r_[a, b])
    cuts = np.flatnonzero(np.diff(v.ids[z]))
    if np.any(np.diff(v.frame[z]) <= 0) or not 3 <= len(cuts) <= 12:
        return 'not_alternating'
    window = z[cuts[0] : cuts[-1] + 2]
    if v.ts[window[-1]] - v.ts[window[0]] > 0.8 or np.max(np.diff(v.ts[window])) > 0.10:
        return 'scattered'
    jumps = np.linalg.norm(v.xy[z[cuts]] - v.xy[z[cuts + 1]], axis=1)
    if not np.all(jumps < 0.4) or not v.camera.continuous(v.frame[window[[0, -1]]], v.ts[window[[0, -1]]], {}, False):
        return 'motion'
    # Sample both paths near the first handoff. Comparing distant sections
    # would allow a substitution elsewhere on a long path to mask a conflict.
    anchor = v.ts[b[0]]
    left = a[np.abs(v.ts[a] - anchor) <= 2]
    right = b[v.ts[b] - anchor <= 2]
    if not plan.evidence(v, 'keeper', left, right, 0.82, 20, 16):
        return 'appearance'
    plan.event['cuts'] = v.frame[z[cuts + 1]].tolist()
    plan.path(k, team, 'goalkeeper', z)
    return None


def _validate_path(v, plan, motion, protected):
    # A *later* exchange may keep the full prefix of a prior measured
    # motion repair. Neither the old owner, the edge nor its points can move.
    k = plan.event['track_id']
    if k not in v.reserved or k in protected or plan.event['mode'] != 'late_exchange':
        return _validate(v, plan)
    prior = [e for e in motion if e['root'] == k]
    if len(prior) != 1 or prior[0].get('feet') or prior[0].get('method') != 'measured' or not prior[0]['edges']:
        return 'protected'
    end = max(edge['frames'][-1] for edge in prior[0]['edges'])
    z = v.seq[k]
    prefix = z[v.frame[z] <= end]
    q = plan.routes[k][2]
    if (
        not len(prefix)
        or v.frame[prefix[-1]] != end
        or not np.array_equal(q[: len(prefix)], prefix)
        or not set(prefix).isdisjoint(plan.estimates)
    ):
        return 'protected'
    if any(k in e.get('tracks', ()) for e in motion if e['root'] != k):
        return 'protected'
    plan.event['preserved_through'] = int(end)
    view = copy(v)
    view.reserved = v.reserved - {k}
    return _validate(view, plan)


def repair_keeper_sequences(rows, venue, features, kit, registration, motion, contacts):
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
    protected = set()
    for e in contacts:
        if e['reason'] == 'accepted':
            protected.update(e.get('tracks', []))
            protected.update(i for i, _ in e.get('ignored', []))
            for move in e.get('moves', []):
                protected.update((move['owner'], move['source']))
    v.reserved.update(protected)
    plans, journal = [], []

    def attempt(plan, reason):
        reason = reason or _validate_path(v, plan, motion, protected)
        if not reason:
            plan.event['routes'] = [
                dict(owner=t, team=team, role=role, frames=v.frame[q[[0, -1]]].tolist(), count=len(q))
                for t, (team, role, q) in plan.routes.items()
            ]
        if reason:
            plan.event['reason'] = reason
        else:
            plans.append(plan)
        journal.append(plan.event)

    mixed = [k for k, z in v.seq.items() if np.any(v.role[z] == 'goalkeeper') and np.any(v.role[z] != 'goalkeeper')]
    for group, witness in _components(v, mixed):
        plan = _event('nested_views', group[0])
        attempt(plan, _combine(v, plan, group, witness))
    for k in mixed:
        z = v.seq[k]
        if not set(v.role[z]).issubset({'player', 'goalkeeper', 'unknown'}):
            continue
        if v.role[z[-1]] == 'player' and v.role[z[0]] in ('player', 'unknown'):
            plan = _event('separation', k)
            attempt(plan, separation(v, k, plan))
            if v.role[z[0]] == 'player':
                plan = _event('relay', k)
                attempt(plan, relay(v, k, plan))
        if v.role[z[0]] != 'goalkeeper' and v.role[z[-1]] == 'goalkeeper' and 'goalkeeper' in v.role[z[:7]]:
            plan = _event('reciprocal', k)
            attempt(plan, reciprocal(v, k, plan))
        if v.role[z[0]] == 'goalkeeper' and v.role[z[-1]] == 'unknown':
            plan = _event('wide_view', k)
            attempt(plan, wide_view(v, k, plan))
            plan = _event('scramble', k)
            attempt(plan, scramble(v, k, plan))
        if v.role[z[0]] == 'player' and v.role[z[-1]] == 'goalkeeper':
            plan = _event('delayed_exchange', k)
            attempt(plan, delayed(v, k, plan))
        if v.role[z[0]] == 'goalkeeper' and 'player' in v.role[z]:
            plan = _event('field_shadow', k)
            attempt(plan, field_shadow(v, k, plan))
            if v.role[z[-1]] == 'player':
                if v.team[z[-1]] != v.team[z[0]]:
                    plan = _event('late_exchange', k)
                    attempt(plan, late_exchange(v, k, plan))
                plan = _event('early', k)
                attempt(plan, early(v, k, plan))
                plan = _event('crouching', k)
                attempt(plan, crouching(v, k, plan))
    for k, t, team in _alternating_pairs(v):
        plan = _event('alternating', k)
        attempt(plan, _alternate(v, plan, k, t, team))
    return _publish(v, plans).sort('_position').drop('_position'), journal
