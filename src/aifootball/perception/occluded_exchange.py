"""V54. Resolve mirrored team evidence at a sideline or across an anonymous track.

The outer four clean profiles must identify both exits. Contaminated crops
only locate the boundary within a separately validated hypothesis.
"""

import numpy as np

from aifootball.perception.field_exchanges import _field, _teams, _votes
from aifootball.perception.keeper_bridges import interpolate
from aifootball.perception.keeper_crossings import _other_rows, _split
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage, _match
from aifootball.perception.keeper_sequences import _event, _nested
from aifootball.perception.visibility import _pairs


def _outer(v, plan, scores, a, b, c, d):
    """The proposed assignments are a → d and b → c. Use a longer colour
    window for persistent shadow near the line, but local ReID for identity."""
    profiles, votes = [], []
    for z, left in ((a, True), (b, True), (c, False), (d, False)):
        profile = v.profile(z, left)
        if profile is None:
            return False
        profiles.append(profile)
        if left:
            z = z[::-1]
        gaps = np.flatnonzero(abs(np.diff(v.ts[z])) > v.limit)
        if len(gaps):
            z = z[: gaps[0] + 1]
        data = scores[z[v.clean[z] & (abs(v.ts[z] - v.ts[z[0]]) < 15)]]
        if len(data) < 24 or not np.isfinite(data).all():
            return False
        votes.append(float(np.median(data)))
    plan.event['votes'] = votes
    u, w, x, y = votes
    if min(map(abs, votes)) < 0.15 or u * w >= 0 or u * y <= 0 or w * x <= 0:
        return False
    cross = [_match(profiles[i], profiles[3 - i]) for i in (0, 1)]
    direct = [_match(profiles[i], profiles[2 + i]) for i in (0, 1)]
    plan.event['appearance'] = dict(cross=cross, direct=direct)
    if any(not (m['cosine'] >= 0.89 and m['shirt'] <= 23 and m['shorts'] <= 18) for m in cross):
        return False
    if any(m['cosine'] < n['cosine'] + 0.035 for m, n in zip(cross, direct, strict=True)):
        return False
    if any(m['shirt'] + 5 > n['shirt'] for m, n in zip(cross, direct, strict=True)):
        return False
    plan.event['teams'] = _teams(votes)
    return True


def _touchline(v, scores):
    """A player returns from over the sideline while the lower edges reverse.
    Require simultaneous boxes, near containment and one unbroken raw ID on
    either side of the change. The caller also checks projected continuity."""
    edge = np.minimum(abs(v.xy[:, 1]), abs(v.xy[:, 1] - v.v.width_m))
    ix = np.flatnonzero((edge < 0.45) & v.inside & (v.role == 'player') & (v.rank > 0))
    for left, right, iou in _pairs(v.frame[ix], v.box[ix]):
        for i, k in zip(ix[left[iou > 0.45]], ix[right[iou > 0.45]], strict=True):
            first, second = int(v.ids[i]), int(v.ids[k])
            z, q = v.seq[first], v.seq[second]
            if v.team[i] != v.team[k] or not (_field(v, z) and _field(v, q)):
                continue
            a, b = _split(v, z, v.frame[i])
            c, d = _split(v, q, v.frame[i])
            prev = np.array([a[-1], c[-1]])
            now = np.array([i, k])
            if (
                v.inside[prev].sum() != 1
                or v.frame[prev[0]] != v.frame[prev[1]]
                or v.ts[i] - v.ts[prev[0]] > 0.1
                or np.any(edge[prev] > 0.45)
                or np.any(v.raw[prev] != v.raw[now])
            ):
                continue
            before, after = v.box[[a[-1], i], 3] - v.box[[c[-1], k], 3]
            height = np.median(v.box[now, 3] - v.box[now, 1])
            if (
                before * after >= 0
                or min(abs(before), abs(after)) < 0.05 * height
                or abs(before - after) < 0.22 * height
                or _coverage(v.box[a[-1:]], v.box[c[-1:]])[0] < 0.8
            ):
                continue
            plan = _event('occluded_sideline', first)
            plan.event.update(cut=int(v.frame[i]), pair=[first, second])
            if not _outer(v, plan, scores, a, c, b, d):
                yield plan, 'outer_profiles'
                continue
            t, w = plan.event['teams']
            plan.path(first, t, 'player', a, d)
            plan.path(second, w, 'player', c, b)
            yield plan, None


def _insert(v, scores, z, exit_path, k, bridge, first, last):
    """A second player's anonymous track ends in a nested duplicate. Its
    short tail fills the other player's gap leading up to that duplicate."""
    a, b = _split(v, bridge, v.frame[first[-1]] + 1)
    if len(b) < 8 or not _field(v, a) or v.ts[z[0]] - v.ts[b[0]] > v.limit:
        return
    if v.frame[a[-1]] != v.frame[first[-1]] or not v.step(first[-1], b[0]) or not v.step(a[-1], z[0]):
        return
    if _coverage(v.box[first[-1:]], v.box[a[-1:]])[0] < 0.35:
        return
    plan = _event('occluded_double', int(v.ids[a[0]]))
    plan.event.update(cut=int(v.frame[b[0]]), second_cut=int(v.frame[z[k + 1]]))
    if not _outer(v, plan, scores, first, a, last, exit_path):
        yield plan, 'outer_profiles'
        return
    t, w = plan.event['teams']
    if t != v.team[first[-1]] or w != v.team[a[-1]] or w != v.team[last[0]]:
        yield plan, 'labels'
        return
    head, tail = z[: k + 1], z[k + 1 : -1]
    sign = 1 if t == 'A' else -1
    # No visual update from the occlusion. Require an abrupt reversal of
    # the shirt and top of the anonymous box right after the last joint view.
    if (
        not np.isfinite(scores[np.r_[b, z]]).all()
        or np.median(sign * scores[b]) < 0.1
        or np.median(sign * scores[head]) > -0.25
        or sign * scores[head[-1]] > -0.2
        or not (sign * scores[tail] > 0.2).all()
        or v.box[tail[0], 1] - v.box[head[-1], 1] < 0.1 * (v.box[head[-1], 3] - v.box[head[-1], 1])
    ):
        yield plan, 'uncertain_cut'
        return
    # The first exit box includes another player's legs. The following
    # short crops contain the returning torso only. No clean foot may move.
    i = exit_path[0]
    other = _other_rows(v, i)
    under = other[
        (v.ids[other] != v.ids[z[0]])
        & (_coverage(v.box[[i]], v.box[other]) > 0.9)
        & (abs(v.box[other, 3] - v.box[i, 3]) < 0.08 * (v.box[i, 3] - v.box[i, 1]))
        & (v.box[other, 1] > v.box[i, 1] + 0.1 * (v.box[i, 3] - v.box[i, 1]))
    ]
    if len(under) != 1 or v.ids[under[0]] == v.ids[last[0]]:
        yield plan, 'no_distinct_legs'
        return
    plan.event['leg_witness'] = int(v.ids[under[0]])
    segment = np.r_[b[-1], exit_path[0], tail, exit_path[1]]
    if v.clean[segment[1:-1]].any() or v.step(b[-1], exit_path[0]) is not None or not interpolate(v, plan, segment):
        yield plan, 'feet'
        return
    plan.path(int(v.ids[first[0]]), t, 'player', first, b, exit_path[:1], tail, exit_path[1:])
    plan.path(int(v.ids[a[0]]), w, 'player', a, head, last)
    plan.duplicates.append(z[-1:])
    yield plan, None


def _anonymous(v, scores):
    field = [q for q in v.seq.values() if _field(v, q)]
    for z in v.seq.values():
        if not 10 <= len(z) <= 60 or not _same(v, z, 'unknown', None) or v.clean[z].any() or not v.inside[z].all():
            continue
        if np.max(np.diff(v.ts[z])) > 0.1:
            continue
        others = _other_rows(v, z[-1])
        matched = others[_nested(v, z[-1:], others)]
        if len(matched) != 1 or v.rank[matched[0]] != 1:
            continue
        exit_path = v.seq[int(v.ids[matched[0]])]
        if not _field(v, exit_path) or v.box[z[-1], 3] >= v.box[matched[0], 3]:
            continue
        k = np.searchsorted(v.frame[z], v.frame[exit_path[0]])
        if k < 6 or not 2 <= len(z) - k - 2 <= 6 or v.frame[z[k]] != v.frame[exit_path[0]]:
            continue
        # The outer pieces are both independent complete paths. Competition
        # between proposals is resolved by the common atomic publisher.
        near = [
            q
            for q in field
            if 0 < v.ts[z[k]] - v.ts[q[-1]] < 0.1
            and v.frame[q[-1]] == v.frame[z[k - 1]]
            and np.linalg.norm(v.xy[q[-1]] - v.xy[z[k]]) < 1
        ]
        starts = [
            q
            for q in field
            if 0 < v.ts[q[0]] - v.ts[z[-1]] <= v.limit
            and v.step(z[k], q[0])
            and np.linalg.norm(v.xy[z[k]] - v.xy[q[0]]) < 3
        ]
        ends = [q for q in field if 0 < v.ts[z[0]] - v.ts[q[-1]] <= v.limit]
        for bridge in near:
            for first in ends:
                for last in starts:
                    yield from _insert(v, scores, z, exit_path, k, bridge, first, last)


def occluded_exchanges(v):
    scores = _votes(v)
    if scores is not None:
        yield from _touchline(v, scores)
        yield from _anonymous(v, scores)
