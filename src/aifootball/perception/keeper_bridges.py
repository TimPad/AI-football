"""Reconcile orphaned observations where two raw paths crossed in front of goal."""

import numpy as np

from aifootball.perception.keeper_crossings import _other_rows, _split
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage


def interpolate(v, plan, q, *, max_time=0.45):
    """Estimate *feet only*, between two measurements of the same owner."""
    i, j = q[0], q[-1]
    dt = v.ts[j] - v.ts[i]
    if not 0 < dt <= max_time or v.step(i, j) is None or np.any(np.diff(v.ts[q]) <= 0):
        return False
    if not v.camera.continuous(v.frame[[i, j]], v.ts[[i, j]], {}, False):
        return False
    xy = v.rows[[int(i), int(j)]].select('foot_x', 'foot_y').to_numpy()
    for k in q[1:-1]:
        plan.estimates[k] = xy[0] + (xy[1] - xy[0]) * (v.ts[k] - v.ts[i]) / dt
    return True


def _seam(v, plan, left, right):
    """An occluded boundary may have a truncated lower edge. Recover at most
    two such points. A bad unoccluded measurement always blocks the join.
    """
    if v.step(left[-1], right[0]):
        return True
    for n in (1, 2):
        for a, b in [(n, 0), (0, n)]:
            if len(left) <= a or len(right) <= b:
                continue
            q = np.r_[left[-1 - a :], right[: 1 + b]]
            if v.clean[q[1:-1]].any() or np.max(np.diff(v.ts[q])) > 0.25:
                continue
            heads = v.camera.heads(v.frame[q], v.box[q])
            h = np.median(v.box[q, 3] - v.box[q, 1])
            if heads is None or np.max(np.linalg.norm(np.diff(heads, axis=0), axis=1)) > 0.6 * h:
                continue
            if interpolate(v, plan, q):
                return True
    return False


def reciprocal(v, k, plan):
    """Two raw IDs exchange places. One or more field observations were
    incorrectly left at the beginning of the returning keeper path.
    """
    z = v.seq[k]
    j = np.flatnonzero(v.role[z] == 'goalkeeper')[0]
    middle, b = z[:j], z[j:]
    team = v.team[b[0]]
    if (
        not (_same(v, middle, 'unknown', None) or _same(v, middle, 'player', v.team[middle[0]]))
        or not 1 <= j <= 6
        or v.clean[middle].any()
        or not _same(v, b, 'goalkeeper', team)
        or np.any(v.raw[middle] != v.raw[b[0]])
    ):
        return 'labels'
    if v.ts[b[0]] - v.ts[middle[-1]] < 0.08:
        return 'short_gap'
    sources = [
        q
        for q in v.seq.values()
        if 0 < v.ts[b[0]] - v.ts[q[-1]] < 0.2
        and _same(v, q, 'goalkeeper', team)
        and np.isin(v.frame[middle], v.frame[q]).all()
    ]
    if len(sources) != 1:
        return 'keeper_source'
    a = sources[0]
    choices = []
    for i in _other_rows(v, b[0]):
        t = int(v.ids[i])
        if v.raw[i] != v.raw[a[-1]] or not _same(v, v.seq[t], 'player', v.team[i]) or v.team[i] not in ('A', 'B'):
            continue
        c, d = _split(v, v.seq[t], v.frame[i])
        if len(c) and v.raw[c[-1]] == v.raw[b[0]] and 0 < v.ts[middle[0]] - v.ts[c[-1]] <= 0.12:
            choices.append((t, c, d))
    if len(choices) != 1:
        return 'raw_exchange'
    t, c, d = choices[0]
    if not plan.evidence(v, 'keeper', a, b, 0.80, 18, 14):
        return 'appearance'
    if v.profile(d, False) is not None:
        if not plan.evidence(v, 'field', c, d, 0.83, 20, 16):
            return 'field_exit'
    else:
        # The exit may be masked until it leaves the picture. Only accept
        # an uninterrupted raw prefix, with a different kit before contact.
        if (
            len(middle) < 3
            or len(d) > 30
            or v.clean[d].sum() > 4
            or not plan.evidence(v, 'contrast', c, b, -1, 200, 200)
        ):
            return 'field_exit'
        if plan.event['appearance']['contrast']['shirt'] < 40:
            return 'contrast'
    if not _seam(v, plan, a, b) or not _seam(v, plan, c, middle) or not _seam(v, plan, middle, d):
        return 'feet'
    plan.event['cut'] = int(v.frame[b[0]])
    plan.path(int(v.ids[a[0]]), team, 'goalkeeper', a, b)
    plan.path(t, v.team[c[0]], 'player', c, middle, d)
    return None


def early(v, k, plan):
    """The first detection of the next keeper ID still belongs to the field
    player, who continued under another raw ID while the keeper was down.
    """
    z = v.seq[k]
    team = v.team[z[0]]
    n = np.flatnonzero(v.role[z] == 'player')[0]
    if len(z) - n > 6 or not _same(v, z[:n], 'goalkeeper', team) or not _same(v, z[n:], 'player', team):
        return 'labels'
    options = []
    for i in _other_rows(v, z[n]):
        u = int(v.ids[i])
        b = v.seq[u]
        if b[0] != i or len(b) < 15 or not _same(v, b, 'goalkeeper', team) or v.ts[b[1]] - v.ts[z[-1]] < 0.15:
            continue
        t = v.previous.get(u)
        if t is None:
            for t, q in v.seq.items():
                if not v.frame[q[0]] < v.frame[i] < v.frame[q[-1]] or v.raw[i] not in v.raw[q]:
                    continue
                c, d = _split(v, q, v.frame[i])
                if len(c) and len(d) and v.raw[c[-1]] == v.raw[i] and 0 < v.ts[i] - v.ts[c[-1]] < 0.08:
                    options.append((t, b))
    if len(options) != 1:
        return 'no_unique_path'
    t, b = options[0]
    c, d = _split(v, v.seq[t], v.frame[b[0]])
    if (
        not len(c)
        or not len(d)
        or v.raw[d[0]] == v.raw[b[0]]
        or not _same(v, v.seq[t], 'player', v.team[c[0]])
        or v.team[c[0]] == team
    ):
        return 'field_labels'
    if not plan.evidence(v, 'keeper', z[:n], b[1:], 0.87, 15, 12) or not plan.evidence(v, 'field', c, d, 0.8, 20, 24):
        return 'appearance'
    if not _seam(v, plan, c, b[:1]) or not _seam(v, plan, b[:1], d):
        return 'feet'
    plan.event['cut'] = int(v.frame[b[0]])
    plan.path(k, team, 'goalkeeper', z, b[1:])
    plan.path(t, v.team[c[0]], 'player', c, b[:1], d)
    return None


def wide_view(v, k, plan):
    """A cropped detection expands over a standing player. Require the two
    separate detections, and a stationary registered keeper either side.
    """
    z = v.seq[k]
    j = np.flatnonzero(v.role[z] == 'unknown')[0]
    a, tail = z[:j], z[j:]
    team = v.team[z[0]]
    if (
        len(a) < 8
        or not 3 <= len(tail) <= 7
        or v.inside[tail].any()
        or not _same(v, a, 'goalkeeper', team)
        or not _same(v, tail, 'unknown', None)
    ):
        return 'labels'
    candidates = [q for q in v.seq.values() if v.frame[q[0]] in v.frame[tail] and _same(v, q, 'goalkeeper', team)]
    if len(candidates) != 1:
        return 'keeper_source'
    b = candidates[0]
    covered, overlap = _split(v, tail, v.frame[b[0]])
    if not len(covered) or len(overlap) < 2 or not np.array_equal(v.frame[overlap], v.frame[b[: len(overlap)]]):
        return 'incomplete_overlap'
    if not plan.evidence(v, 'keeper', a, b, 0.85, 20, 18):
        return 'appearance'
    players = []
    for i in _other_rows(v, tail[0]):
        q = v.seq[v.ids[i]][v.rank[i] : v.rank[i] + len(tail)]
        if not np.array_equal(v.ts[q], v.ts[tail]) or not _same(v, q, 'player', v.team[i]):
            continue
        fraction = _coverage(v.box[q], v.box[tail])
        joint = _coverage(v.box[b[: len(overlap)]], v.box[overlap])
        if np.all(fraction[: len(covered)] > 0.5) and np.all(np.maximum(fraction[len(covered) :], joint) > 0.9):
            players.append(int(v.ids[i]))
    if len(players) != 1:
        return 'foreground'
    last = np.flatnonzero(v.inside[a])
    if not len(last) or len(a) - last[-1] > 4 or np.linalg.norm(v.xy[a[last[-1]]] - v.xy[b[0]]) > 0.6:
        return 'anchors'
    if not interpolate(v, plan, np.r_[a[last[-1] :], covered, b[:1]]):
        return 'feet'
    plan.event['witnesses'] = players
    plan.path(k, team, 'goalkeeper', a, covered, b)
    plan.duplicates.append(overlap)
    return None


def separation(v, k, plan):
    """A standing player emerges from a combined box above a low player.

    The sudden change in top edge determines the separation, not the label.
    Require unique, independent tracks on both missing sides of the collision.
    """
    z = v.seq[k]
    gi = np.flatnonzero(v.role[z] == 'goalkeeper')
    first, body, last = np.split(z, [gi[0], gi[-1] + 1])
    team = v.team[body[0]]
    if not (_same(v, body, 'goalkeeper', team) and _same(v, last, 'player', team)):
        return 'labels'
    down = _same(v, first, 'player', team)
    if down:
        if len(last) > 3 or v.clean[last].any():
            return 'long_exit'
        z0 = gi[0]
    else:
        if not _same(v, first, 'unknown', None):
            return 'entry'
        z0 = gi[-1] + 1
    h = v.box[z, 3] - v.box[z, 1]
    change = np.diff(v.box[z, 1]) / np.maximum(1, h[:-1])
    candidates = np.flatnonzero((change > 0.22) & (h[1:] < 0.82 * h[:-1]) & ~v.clean[z[1:]] & ~v.clean[z[:-1]]) + 1
    cuts = [j for j in candidates if abs(v.ts[z[j]] - v.ts[z[z0]]) <= 1.2 and (j <= z0 if down else j >= z0)]
    if len(cuts) != 1:
        return 'uncertain_cut'
    a, b = np.split(z, cuts)
    before = [q for t, q in v.seq.items() if t != k and v.step(q[-1], b[0])]
    after = [q for t, q in v.seq.items() if t != k and v.step(a[-1], q[0])]
    if len(before) != 1 or len(after) != 1:
        return 'ambiguous_exits'
    c, d = before[0], after[0]
    plan.event['cut'] = int(v.frame[b[0]])
    if down:
        if not (_same(v, c, 'goalkeeper', team) and _same(v, d, 'player', team)):
            return 'roles'
        if not plan.evidence(v, 'keeper', c, b, 0.80, 18, 22) or not plan.evidence(v, 'field', a, d, 0.76, 36, 30):
            return 'appearance'
        if not plan.evidence(v, 'direct', a, b, -1, 200, 200) or plan.event['appearance']['direct']['cosine'] > 0.74:
            return 'direct'
        plan.path(int(v.ids[c[0]]), team, 'goalkeeper', c, b)
        plan.path(k, team, 'player', a, d)
    else:
        rival = 'B' if team == 'A' else 'A'
        if not (_same(v, c, 'player', rival) and _same(v, d, 'player', team)):
            return 'roles'
        prior = []
        for i in first:
            q = _other_rows(v, i)
            q = q[(v.role[q] == 'goalkeeper') & (v.team[q] == team)]
            if len(q) != 1 or _coverage(v.box[[i]], v.box[q])[0] < 0.95 or v.ts[q[0]] != v.ts[i]:
                return 'no_witness'
            prior.append(int(v.ids[q[0]]))
        if len(set(prior)) != 1:
            return 'ambiguous_entry'
        old = v.seq[prior[0]]
        if v.frame[old[-1]] != v.frame[first[-1]] or not _same(v, old, 'goalkeeper', team):
            return 'prior'
        if not plan.evidence(v, 'keeper', body, d, 0.8, 17, 12) or np.linalg.norm(v.xy[a[-1]] - v.xy[d[0]]) > 0.4:
            return 'appearance'
        # A mostly obscured exit must still have clean shirt samples
        # supporting the uniquely reachable opposing player.
        clean = b[v.clean[b]]
        field = v.profile(c, True)
        goalie = v.profile(body, True)
        if len(clean) < 2 or field is None or goalie is None:
            return 'no_samples'
        patch = np.median(v.kit[clean, 0], axis=0)
        distances = [float(np.mean(np.linalg.norm(patch - x.kit[0], axis=1))) for x in (field, goalie)]
        plan.event['shirt'] = distances
        if distances[0] > 25 or distances[0] + 5 >= distances[1]:
            return 'kit_margin'
        plan.duplicates.append(first)
        plan.path(prior[0], team, 'goalkeeper', old, a[len(first) :], d)
        plan.path(int(v.ids[c[0]]), rival, 'player', c, b)
    return None


def _shirt(v, indices):
    samples = indices[v.clean[indices]]
    return np.median(v.kit[samples, 0], axis=(0, 1)) if len(samples) >= 12 else None


def late_exchange(v, k, plan):
    """Two dark kits, one field ID with a hole, and a second keeper view.

    Require agreement with both new paths and the independently reappearing
    keeper. Use clean local samples, excluding the entire merged interval.
    """
    z = v.seq[k]
    team = v.team[z[0]]
    j = np.flatnonzero(v.role[z] == 'player')[0]
    rival = v.team[z[j]]
    if team == rival or not _same(v, z[:j], 'goalkeeper', team) or not _same(v, z[j:], 'player', rival):
        return 'labels'
    choices = []
    for t, q in v.seq.items():
        if not (v.ts[z[j]] < v.ts[q[-1]] < v.ts[z[j]] + 3 and _same(v, q, 'player', rival)):
            continue
        for n in np.flatnonzero(np.diff(v.ts[q]) > 0.2) + 1:
            c, d = q[:n], q[n:]
            a, b = _split(v, z, v.frame[d[0]])
            if not len(b) or not 0 < v.ts[d[0]] - v.ts[z[j]] <= 1.5 or len(d) < 15:
                continue
            if v.frame[b[0]] != v.frame[d[0]] or not v.step(c[-1], b[0]) or not v.step(a[-1], d[0]):
                continue
            x, y = _split(v, a, v.frame[c[-1]])
            if (
                not len(x)
                or not len(y)
                or v.frame[y[0]] != v.frame[c[-1]]
                or _coverage(v.box[c[-1:]], v.box[y[:1]])[0] < 0.95
            ):
                continue
            if _coverage(v.box[b[:1]], v.box[d[:1]])[0] < 0.55:
                continue
            for e in v.seq.values():
                if (
                    len(e) < 20
                    or not v.frame[d[0]] < v.frame[e[0]] < v.frame[d[-1]] < v.frame[e[1]]
                    or not _same(v, e, 'goalkeeper', team)
                ):
                    continue
                other = d[v.frame[d] == v.frame[e[0]]]
                if len(other) == 1 and _coverage(v.box[other], v.box[e[:1]])[0] > 0.95 and v.ts[other[0]] == v.ts[e[0]]:
                    choices.append((a, b, c, d, e, other, x))
    if len(choices) != 1:
        return 'ambiguous_exchange'
    a, b, c, d, e, other, x = choices[0]
    colors = [_shirt(v, s) for s in (x[-64:], b[:64], c[-64:], d, e[:64])]
    if any(h is None for h in colors):
        return 'samples'
    left, exit_field, field, exit_keeper, back = colors
    new = max(float(np.linalg.norm(i - j)) for i, j in [(left, exit_keeper), (field, exit_field), (left, back)])
    old = min(float(np.linalg.norm(i - j)) for i, j in [(left, exit_field), (field, exit_keeper), (field, back)])
    plan.event.update(cut=int(v.frame[b[0]]), color_error=new, alternative=old)
    if new > 3 or old < new + 2 or not plan.evidence(v, 'return', x, e, 0.82, 12, 15):
        return 'appearance'
    # The last cropped run leaves the court while the head stays stationary.
    lost = np.flatnonzero(~v.inside[d])
    if len(lost):
        n = lost[0]
        if n < 3 or len(d) - n > 7 or v.clean[d[n:]].any():
            return 'unbounded_crop'
        q = np.r_[d[n - 1 :], e[1]]
        heads = v.camera.heads(v.frame[q], v.box[q])
        if heads is None or np.max(np.linalg.norm(heads - heads[0], axis=1)) > 0.35 * (v.box[q[0], 3] - v.box[q[0], 1]):
            return 'head'
        if np.linalg.norm(v.xy[q[0]] - v.xy[q[-1]]) > 0.45 or not interpolate(v, plan, q, max_time=0.5):
            return 'anchors'
    plan.path(k, team, 'goalkeeper', a, np.sort(np.r_[d[d != other[0]], e]))
    plan.path(int(v.ids[c[0]]), rival, 'player', c, b)
    plan.duplicates.append(other)
    return None
