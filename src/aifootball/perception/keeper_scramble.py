"""Recover a grounded keeper and two opponents, one seated and one standing.

The keeper and the seated player separate first. The spent keeper ID then
alternates with the standing player's ID on nested detections. All three
paths must be accounted for before the caller can publish any of them.
"""

import numpy as np

from aifootball.perception.keeper_bridges import interpolate
from aifootball.perception.keeper_crossings import _other_rows, _split
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage, _match


def _pairs(v, path, opponent):
    """Find synchronous shared upper edges, ignoring unrelated crossings."""
    views = {}
    for i in path:
        other = _other_rows(v, i)
        other = other[(v.team[other] == opponent) & (v.role[other] == 'player')]
        if not len(other):
            continue
        height = np.minimum(v.box[i, 3] - v.box[i, 1], v.box[other, 3] - v.box[other, 1])
        same = (
            (v.ts[i] == v.ts[other])
            & (_coverage(v.box[i : i + 1], v.box[other]) >= 0.95)
            & (abs(v.box[i, 1] - v.box[other, 1]) <= 0.06 * height)
        )
        for j in other[same]:
            views.setdefault(int(v.ids[j]), []).append((i, j))
    return {k: np.array(pairs) for k, pairs in views.items() if len(pairs) >= 3}


def _standing(v, plan, owner, team, tail, pairs):
    # Both detections start at the same head. Prefer the shorter one, as
    # the long box extends to the knees or feet of the seated player.
    z = v.seq[owner]
    common = np.intersect1d(v.frame[z], v.frame[tail])
    if not np.array_equal(common, v.frame[pairs[:, 0]]) or v.clean[pairs].any():
        return 'unverified_duplicate'
    left, right = pairs.T
    width = np.minimum(v.box[left, 2] - v.box[left, 0], v.box[right, 2] - v.box[right, 0])
    if np.any(np.max(abs(v.box[left][:, [0, 2]] - v.box[right][:, [0, 2]]), axis=1) > 0.25 * width):
        return 'not_nested'
    redundant = np.where(v.box[left, 3] > v.box[right, 3], left, right)
    path = np.setdiff1d(np.r_[z, tail], redundant)
    plan.duplicates.extend(np.array([i]) for i in redundant)
    plan.path(owner, team, 'player', path)
    # A truncated box can shift the projected feet sharply even when the
    # head remains fixed. Repair only occluded points at those handoffs.
    for j in np.flatnonzero(np.diff(v.ids[path])):
        i, k = path[j : j + 2]
        if v.step(i, k) is not None or i in plan.estimates or k in plan.estimates:
            continue
        repaired = False
        for before, after in ((0, 1), (1, 1), (2, 1)):
            if j < before or j + 1 + after >= len(path):
                continue
            q = path[j - before : j + 2 + after]
            if v.clean[q[1:-1]].any() or any(r in plan.estimates for r in q):
                continue
            heads = v.camera.heads(v.frame[q], v.box[q])
            height = np.median(v.box[q, 3] - v.box[q, 1])
            if heads is None or np.any(np.linalg.norm(np.diff(heads, axis=0), axis=1) > 0.15 * height):
                continue
            if interpolate(v, plan, q, max_time=0.2):
                repaired = True
                break
        if not repaired:
            return 'foot_jump'
    return None


def scramble(v, k, plan):
    z = v.seq[k]
    team = v.team[z[0]]
    if team not in ('A', 'B') or v.role[z[-1]] != 'unknown':
        return 'labels'
    cut = np.flatnonzero(v.role[z] == 'unknown')[0]
    if not (_same(v, z[:cut], 'goalkeeper', team) and _same(v, z[cut:], 'unknown', None)):
        return 'labels'
    opponent = 'B' if team == 'A' else 'A'
    other = _other_rows(v, z[cut])
    exits = other[(v.role[other] == 'goalkeeper') & (v.team[other] == team)]
    if len(exits) != 1:
        return 'no_keeper_exit'
    exit_keeper = v.seq[v.ids[exits[0]]]
    if exit_keeper[0] != exits[0] or not _same(v, exit_keeper, 'goalkeeper', team):
        return 'no_keeper_exit'
    pairs = _pairs(v, z[v.ts[z] >= v.ts[z[cut]] - 3], opponent)
    if len(pairs) != 2:
        return 'no_unique_pair'
    seated, standing = sorted(pairs, key=lambda t: pairs[t][0, 0])
    if not all(_same(v, v.seq[t], 'player', opponent) for t in pairs):
        return 'mixed_opponent'
    first, second = pairs[seated][0, 0], pairs[standing][0, 0]
    if not (first < second < z[cut] and pairs[standing][-1, 0] >= z[cut]):
        return 'ordering'
    head, field, tail = np.split(z, [v.rank[first], v.rank[second]])
    start, body = _split(v, v.seq[seated], v.frame[first])
    if min(map(len, (start, head, field, tail))) < 6 or v.ts[first] - v.ts[head[-1]] < 0.08:
        return 'missing_anchor'
    # Two low, nearly stationary players. Find where the opponent's ID
    # returns to the seated player using their independent floor position.
    center = np.median(v.xy[field], axis=0)
    if np.any(np.linalg.norm(v.xy[field] - center, axis=1) > 0.6):
        return 'moving_field'
    dist = np.linalg.norm(v.xy[body] - center, axis=1)
    far = np.flatnonzero(dist > 0.85)
    if len(far) < 6:
        return 'no_separation'
    middle, end = np.split(body, [far[-1] + 1])
    if not len(end) or not v.ts[field[-1]] < v.ts[end[0]] < v.ts[exit_keeper[0]]:
        return 'no_return'
    if np.any(np.linalg.norm(v.xy[end] - center, axis=1) > 0.65) or np.any(np.diff(v.ts[field]) > 0.3):
        return 'moving_exit'
    if not (
        plan.evidence(v, 'keeper', head, exit_keeper, 0.87, 20, 20)
        and plan.evidence(v, 'ground', head, middle, 0.85, 35, 22)
        and plan.evidence(v, 'rise', middle, exit_keeper, 0.82, 32, 28)
        and plan.evidence(v, 'field', start, field, 0.82, 18, 18)
    ):
        return 'appearance'
    wrong = max(
        _match(v.profile(head, True), v.profile(field, False))['cosine'],
        _match(v.profile(start, True), v.profile(middle, False))['cosine'],
    )
    if wrong + 0.12 > min(plan.event['appearance'][name]['cosine'] for name in ('ground', 'field')):
        return 'weak_margin'
    plan.event.update(direct=wrong, cuts=v.frame[[first, second, end[0], exit_keeper[0]]].tolist())
    plan.path(k, team, 'goalkeeper', head, middle, exit_keeper)
    plan.path(seated, opponent, 'player', start, field, end)
    return _standing(v, plan, standing, opponent, tail, pairs[standing])
