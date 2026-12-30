"""Resolve a delayed classification around a contact, using both trajectories."""

import numpy as np

from aifootball.perception.keeper_bridges import _seam
from aifootball.perception.keeper_crossings import _other_rows, _split
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage, _match


def _opposite(v, first, last):
    a, b = v.profile(first, True), v.profile(last, False)
    return _match(a, b) if a and b else None


def delayed(v, k, plan):
    """Both players change appearance after one disappears behind the other.

    Identify separation by a gap ending inside the contact. If the second
    detection returns as a duplicate, use the next distinct observation.
    """
    z = v.seq[k]
    team = v.team[z[0]]
    start = np.flatnonzero(v.role[z] == 'goalkeeper')[0]
    if not (_same(v, z[:start], 'player', team) and _same(v, z[start:], 'goalkeeper', team)):
        return 'labels'
    choices = []
    for j in range(start, max(10, start - 60), -1):
        a, b = z[:j], z[j:]
        if len(b) < 12 or v.ts[z[start]] - v.ts[b[0]] > 1.3 or v.clean[b[0]]:
            continue
        for i in _other_rows(v, z[j]):
            a, b = z[:j], z[j:]
            t = int(v.ids[i])
            if not _same(v, v.seq[t], 'player', team) or v.clean[i]:
                continue
            c, d = _split(v, v.seq[t], v.frame[i])
            if min(len(c), len(d)) < 4 or not 0.075 <= v.ts[i] - v.ts[c[-1]] <= 0.75:
                continue
            if _coverage(v.box[[i]], v.box[b[:1]])[0] < 0.3:
                continue
            prior = v.previous.get(t)
            if prior is not None and _same(v, v.seq[prior], 'goalkeeper', team):
                c = np.r_[v.seq[prior], c]
            duplicate = None
            if _coverage(v.box[[i]], v.box[b[:1]])[0] > 0.95:
                if len(b) < 2 or v.frame[d[1]] != v.frame[b[1]] or _coverage(v.box[d[1:2]], v.box[b[1:2]])[0] > 0.5:
                    continue
                duplicate = d[:1]
                a, b, d = z[: j + 1], z[j + 1 :], d[1:]
            if not v.step(a[-1], d[0]) or not v.step(c[-1], b[0]):
                continue
            choices.append((a, b, c, d, duplicate))
    if len(choices) != 1:
        return 'ambiguous_contact'
    a, b, c, d, duplicate = choices[0]
    plan.event.update(cut=int(v.frame[b[0]]), role_frame=int(v.frame[z[start]]))
    if not plan.evidence(v, 'field', a, d, 0.84, 18, 18) or not plan.evidence(v, 'keeper', c, b, 0.84, 18, 18):
        return 'appearance'
    for name, left, right, target in [('field_direct', a, b, 'field'), ('keeper_direct', c, d, 'keeper')]:
        m = _opposite(v, left, right)
        plan.event['appearance'][name] = m
        fixed = plan.event['appearance'][target]
        if m['cosine'] + 0.03 > fixed['cosine'] or m['shirt'] < fixed['shirt'] + 12:
            return 'margin'
    if duplicate is not None:
        plan.duplicates.append(duplicate)
    plan.path(k, team, 'player', a, d)
    plan.path(int(v.ids[c[0]]), team, 'goalkeeper', c, b)
    return None


def _shadow(v, i):
    q = _other_rows(v, i)
    q = q[(v.role[q] == 'player') & (v.ids[q] != v.ids[i])]
    if not len(q):
        return None
    d = np.abs(v.box[q] - v.box[i])
    h = v.box[i, 3] - v.box[i, 1]
    matches = q[
        (_coverage(v.box[q], v.box[[i]]) > 0.95)
        & (d[:, [1, 3]].max(axis=1) < 0.06 * h)
        & (d[:, [0, 2]].min(axis=1) < 0.05 * h)
    ]
    return int(v.ids[matches[0]]) if len(matches) == 1 else None


def _covered_prefix(v, plan, keeper, start, stop):
    """Distinguish a label flicker from a second view of a passing player.

    At a reciprocal raw exchange, the narrow crop can remain on the
    foreground shirt while the keeper disappears behind it. Retain the
    boxes for audit but do not turn such crops into measured keeper rows.
    """
    before, masked, after = np.split(keeper, [start, stop])
    if not len(before) or not len(after) or v.ts[after[0]] - v.ts[before[-1]] > 0.4:
        return None
    other = _other_rows(v, after[0])
    candidates = other[(v.role[other] == 'player') & (v.raw[other] == v.raw[masked[-1]])]
    if not len(candidates):
        return keeper
    if len(candidates) != 1 or len(masked) < 2 or np.any(v.raw[masked] != v.raw[masked[-1]]):
        return None
    t = int(v.ids[candidates[0]])
    q = v.seq[t]
    pos = np.searchsorted(v.frame[q], v.frame[masked])
    if np.any(pos >= len(q)):
        return None
    paired = q[pos]
    if (
        not _same(v, q, 'player', v.team[before[-1]])
        or not np.array_equal(v.frame[paired], v.frame[masked])
        or not np.array_equal(v.ts[paired], v.ts[masked])
        or v.clean[paired].any()
        or np.any(v.raw[paired] != v.raw[after[0]])
    ):
        return None
    coverage = _coverage(v.box[masked], v.box[paired])
    heights = v.box[masked, 3] - v.box[masked, 1]
    aligned = np.abs(v.box[masked, 1] - v.box[paired, 1]) <= 0.05 * heights
    if (
        np.any(coverage < 0.58)
        or not aligned[-2:].all()
        or np.min(coverage[-2:]) < 0.74
        or np.any(v.box[masked, 3] >= v.box[paired, 3])
        or not _seam(v, plan, before, after)
    ):
        return None
    plan.event['occlusion'] = dict(witness=t, frames=v.frame[masked].tolist(), coverage=coverage.tolist())
    plan.duplicates.append(masked)
    return np.r_[before, after]


def field_shadow(v, k, plan):
    """The detector follows a second box of a field player while the keeper is hidden."""
    z = v.seq[k]
    team = v.team[z[0]]
    p = np.flatnonzero(v.role[z] != 'goalkeeper')
    if not _same(v, z[p], 'player', v.team[z[p[0]]]) or np.any(v.team[z[v.role[z] == 'goalkeeper']] != team):
        return 'labels'
    runs = np.split(p, np.flatnonzero(np.diff(p) != 1) + 1)
    if len(runs) > 2:
        return 'multiple_contacts'
    if len(runs) == 2:
        first = z[runs[0]]
        # A brief role flicker ends at the earlier raw tracker exchange.
        if len(first) > 6 or v.clean[first].any() or v.raw[first[-1]] == v.raw[z[runs[0][-1] + 1]]:
            return 'earlier_contact'
    a, piece, b = z[: runs[-1][0]], z[runs[-1]], z[runs[-1][-1] + 1 :]
    if len(runs) == 2:
        a = _covered_prefix(v, plan, a, runs[0][0], runs[0][-1] + 1)
        if a is None:
            return 'uncertain_occlusion'
    if len(a) < 8 or v.ts[piece[0]] - v.ts[a[-1]] < 0.1:
        return 'gap'
    t = _shadow(v, piece[0])
    if t is None:
        return 'no_witness'
    n = 0
    for i in piece:
        if v.clean[i] or _shadow(v, i) != t:
            break
        n += 1
    if not 1 <= n <= 6:
        return 'unsupported'
    plan.event.update(witnesses=[t], cut=int(v.frame[piece[0]]))
    plan.duplicates.append(piece[:n])
    field = v.seq[t]
    if n == len(piece):
        if len(b):
            if not plan.evidence(v, 'keeper', a, b, 0.65, 12, 14) or np.linalg.norm(v.xy[a[-1]] - v.xy[b[0]]) > 0.75:
                return 'appearance'
        elif not (v.frame[field[-1]] > v.frame[piece[-1]] and v.ts[piece[-1]] - v.ts[a[-1]] < 0.35):
            return 'open_end'
        plan.path(k, team, 'goalkeeper', a, b)
        return None
    rest = piece[n:]
    if len(b) or v.frame[field[-1]] != v.frame[piece[n - 1]] or not _same(v, field, 'player', v.team[rest[0]]):
        return 'ambiguous_field'
    returns = [q for q in v.seq.values() if 0 < v.ts[q[0]] - v.ts[a[-1]] <= v.limit and _same(v, q, 'goalkeeper', team)]
    if len(returns) != 1 or not plan.evidence(v, 'keeper', a, returns[0], 0.90, 40, 14):
        return 'keeper_return'
    if len(rest) < 8:
        # A short last observation still belongs to the field player.
        # Require a full clean exit on the same raw path to establish this.
        exits = [
            q
            for q in v.seq.values()
            if 0 < v.ts[q[0]] - v.ts[rest[-1]] < 0.08
            and v.raw[q[0]] == v.raw[rest[-1]]
            and _same(v, q, 'player', v.team[rest[0]])
        ]
        if len(exits) != 1 or not plan.evidence(v, 'field', field, exits[0], 0.8, 20, 28):
            return 'short_exit'
        if _seam(v, plan, rest, exits[0]):
            rest = np.r_[rest, exits[0]]
        else:
            plan.event['open_exit'] = int(v.ids[exits[0][0]])
    elif not plan.evidence(v, 'field', field, rest, 0.87, 36, 25):
        return 'appearance'
    plan.path(k, team, 'goalkeeper', a, returns[0])
    plan.path(t, v.team[field[0]], 'player', field, rest)
    return None


def crouching(v, k, plan):
    """Raw ID changes after a long gap. The returning keeper has a short
    occluded prefix, ending with a discontinuity in the foot measurement.
    """
    z = v.seq[k]
    team = v.team[z[0]]
    cut = np.flatnonzero(v.role[z] == 'player')[0]
    if not _same(v, z[:cut], 'goalkeeper', team) or not _same(v, z[cut:], 'player', team):
        return 'labels'
    gaps = np.flatnonzero((np.diff(v.ts[z]) > 0.5) & (np.diff(v.raw[z]) != 0)) + 1
    if len(gaps) != 1 or not cut <= gaps[0] <= cut + 12:
        return 'no_gap'
    a, b = z[: gaps[0]], z[gaps[0] :]
    choices = []
    for t, q in v.seq.items():
        if not (0 <= v.ts[a[-1]] - v.ts[q[0]] < 0.15 and _same(v, q, 'goalkeeper', team)):
            continue
        for j in range(4, min(len(q) - 10, 24)):
            c, d = q[:j], q[j:]
            if v.clean[c].any() or v.ts[c[-1]] - v.ts[c[0]] > 0.55 or v.step(c[-1], d[0]):
                continue
            if v.step(a[-1], d[0]) and v.step(c[-1], b[0]):
                choices.append((t, c, d))
    if len(choices) != 1:
        return 'no_unique_exit'
    t, c, d = choices[0]
    direct = _opposite(v, a, b)
    if (
        not direct
        or direct['shorts'] < 24
        or direct['cosine'] > 0.8
        or not plan.evidence(v, 'keeper', a, d, 0.92, 12, 15)
    ):
        return 'appearance'
    plan.event.update(cut=int(v.frame[b[0]]), other_cut=int(v.frame[d[0]]), direct=direct)
    plan.path(k, team, 'goalkeeper', a, d)
    plan.path(t, team, 'player', c, b)
    return None
