"""Resolve a second collision in front of a returning keeper.

Use registered upper box positions only to recover truncated feet. The
suspect crops are never added to an appearance profile.
"""

import numpy as np

from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage


def _same_top(a, b):
    """Nested crops of different heights must agree at the top and sides."""
    width = np.maximum(1, np.minimum(a[:, 2] - a[:, 0], b[:, 2] - b[:, 0]))
    delta = np.abs(a[:, :3] - b[:, :3])
    return (_coverage(a, b) > 0.95) & (delta[:, 1] < 0.1 * width) & (delta[:, [0, 2]].max(axis=1) < 0.24 * width)


def _bridge(v, plan, left, middle, right):
    """Transport a stable registered head-to-floor offset through a crop."""
    if len(left) < 5 or len(right) < 5 or not len(middle):
        return False
    a, b = left[-5:], right[:5]
    q = np.r_[a, middle, b]
    if (
        v.ts[b[0]] - v.ts[a[-1]] > 1.5
        or np.max(np.diff(v.ts[q])) > 0.25
        or not (v.inside[a].all() and v.inside[b].all())
    ):
        return False
    ends = q[[0, -1]]
    if not v.camera.continuous(v.frame[ends], v.ts[ends], {}, False):
        return False
    heads = v.camera.heads(v.frame[q], v.box[q])
    if heads is None:
        return False
    feet = v.rows[q].select('foot_x', 'foot_y').to_numpy()
    heights = v.box[q, 3] - v.box[q, 1]
    h = np.median(heights[:5])
    if h <= 0 or np.any(np.linalg.norm(np.diff(heads, axis=0), axis=1) > 0.25 * h):
        return False
    offsets = feet - heads
    start, end = np.median(offsets[:5], axis=0), np.median(offsets[-5:], axis=0)
    if np.linalg.norm(start - end) > 0.18 * h or min(start[1], end[1]) <= 0:
        return False
    w = (v.ts[middle] - v.ts[a[-1]]) / (v.ts[b[0]] - v.ts[a[-1]])
    points = heads[5:-5] + start + w[:, None] * (end - start)
    for i, point in zip(middle, points, strict=True):
        plan.estimates[i] = point
    return True


def _twins(v, tail):
    """Find tracks covering the very same upper body, across several frames."""
    matches = []
    for t in np.unique(v.ids[tail[0] : tail[-1] + 1]):
        if t == v.ids[tail[0]]:
            continue
        z = v.seq[t]
        _, a, b = np.intersect1d(v.frame[tail], v.frame[z], assume_unique=True, return_indices=True)
        same = _same_top(v.box[tail[a]], v.box[z[b]])
        if same.any() and same[same.argmax() :].all():
            matches.append((z, a[same], b[same]))
    return matches


def _foreground(v, plan, rival, short, team):
    """The short duplicate's raw track reappears on the other side of a fall.

    Require paired trajectories with independently matching exits. A single
    merged box and a simultaneous change in width locate the separation.
    """
    raw = v.raw[short[0]]
    if np.any(v.raw[short] != raw):
        return False
    before = [q for q in v.seq.values() if v.raw[q[-1]] == raw and 0 < v.ts[short[0]] - v.ts[q[-1]] < 0.15]
    after = [q for q in v.seq.values() if v.raw[q[0]] == raw and 0 < v.ts[q[0]] - v.ts[short[-1]] < 0.15]
    if len(before) != 1 or len(after) != 1:
        return False
    a, b = before[0], after[0]
    other = v.team[rival[0]]
    if not _same(v, a, 'player', team) or not _same(v, b, 'player', team) or len(b) < 12:
        return False
    cut = np.searchsorted(v.frame[rival], v.frame[b[0]])
    head, overlap = rival[:cut], rival[cut:]
    if not 1 <= len(overlap) <= 4 or v.frame[overlap[0]] != v.frame[b[0]]:
        return False
    if (
        not np.array_equal(v.frame[overlap], v.frame[b[: len(overlap)]])
        or not (_coverage(v.box[overlap], v.box[b[: len(overlap)]]) > 0.9).all()
    ):
        return False
    candidates = [
        q
        for q in v.seq.values()
        if v.frame[q[0]] == v.frame[overlap[-1]]
        and len(q) >= 12
        and _same(v, q, 'player', other)
        and _coverage(v.box[overlap[-1:]], v.box[q[:1]])[0] > 0.9
    ]
    if len(candidates) != 1:
        return False
    c = candidates[0]
    width = v.box[c[:12], 2] - v.box[c[:12], 0]
    changes = np.flatnonzero((width[1:] > 1.35 * width[:-1]) & ~np.isin(v.frame[c[1:12]], v.frame[b])) + 1
    if len(changes) != 1:
        return False
    i = changes[0]
    j = np.searchsorted(v.frame[b], v.frame[c[i]])
    if (
        i < 2
        or j < i
        or not np.array_equal(v.frame[c[:i]], v.frame[b[j - i : j]])
        or v.clean[b[:j]].any()
        or v.clean[c[:i]].any()
    ):
        return False
    if not (_coverage(v.box[c[:i]], v.box[b[j - i : j]]) > 0.25).all():
        return False
    if not (
        plan.evidence(v, 'foreground', a, b[j:], 0.82, 22, 20) and plan.evidence(v, 'rival', head, c[i:], 0.82, 25, 20)
    ):
        return False
    plan.path(int(v.ids[a[0]]), team, 'player', a, c[:i], b[j:])
    plan.path(int(v.ids[head[0]]), other, 'player', head, b[:j], c[i:])
    plan.duplicates.extend([overlap, short])
    return True


def resolve_cluster(v, plan, head, back, field, tail):
    """Reject the entire cluster unless all four exits and duplicates agree."""
    team = v.team[head[0]]
    plan.event['mode'] = 'cluster'
    if (
        len(head) < 12
        or len(tail) < 6
        or len(back) < 12
        or v.frame[head[-1]] != v.frame[back[0]]
        or not _same(v, back[:1], 'unknown', None)
        or not _same(v, back[1:], 'goalkeeper', team)
        or not _same(v, field, 'player', team)
        or not _same_top(v.box[head[-1:]], v.box[back[:1]])[0]
    ):
        return 'nested_keeper'
    height = v.box[:, 3] - v.box[:, 1]
    ref = np.median(height[back[:5]])
    full = np.flatnonzero(height[head] > 0.9 * ref)
    if not len(full) or not 2 <= len(head) - full[-1] - 1 <= 12:
        return 'keeper_height'
    anchor = full[-1] + 1
    if not _bridge(v, plan, head[:anchor], head[anchor:-1], back):
        return 'keeper_geometry'
    plan.path(int(v.ids[head[0]]), team, 'goalkeeper', head[:-1], back)
    plan.duplicates.append(head[-1:])
    twins = _twins(v, tail)
    short = [q for q, a, b in twins if len(q) == len(b) <= 4 and _same(v, q, 'unknown', None)]
    long = [
        (q, a, b)
        for q, a, b in twins
        if len(b) >= 4
        and b[0] > 0
        and v.team[q[0]] in ('A', 'B')
        and v.team[q[0]] != team
        and _same(v, q, 'player', v.team[q[0]])
    ]
    if len(long) != 1 or len(short) != 1:
        return 'nested_field'
    z, ta, zb = long[0]
    cut = zb[0]
    rival, exit_path = z[:cut], z[cut:]
    if len(exit_path) < 8 or len(field) < 8 or not _foreground(v, plan, rival, short[0], team):
        return 'foreground'
    # A third terminal view may lack independent ReID. It still needs
    # a visible kit consistent with the earlier field path.
    ref = v.profile(field, True)
    clean = exit_path[v.clean[exit_path]]
    if ref is None or not len(clean):
        return 'field_kit'
    delta = np.median(v.kit[clean], axis=0) - ref.kit
    errors = np.linalg.norm(delta, axis=2).mean(axis=1)
    if not np.all(errors < 25):
        return 'field_kit'
    plan.event.update(field_kit_error=errors.tolist(), field_clean=len(clean))
    # Discard only the redundant box of a simultaneous pair. Prefer a
    # tight crop over a multi-player box until full height stabilises.
    target = np.median(height[field[-5:]])
    stable = (height[exit_path] > 0.9 * target) & (height[exit_path] < 1.18 * target)
    runs = np.flatnonzero(stable[:-2] & stable[1:-1] & stable[2:])
    if not len(runs):
        return 'field_height'
    first = exit_path[runs[0]]
    clipped = v.frame[z[zb]] < v.frame[first]
    dup = np.where(clipped, z[zb], tail[ta])
    for group in (dup[clipped], dup[~clipped]):
        if len(group):
            plan.duplicates.append(group)
    combined = np.setdiff1d(np.r_[tail, exit_path], dup)
    if np.any(np.diff(v.frame[combined]) <= 0):
        return 'overlap'
    middle = combined[v.frame[combined] < v.frame[first]]
    right = combined[v.frame[combined] >= v.frame[first]]
    partial = right[height[right] < 0.85 * target]
    if not _bridge(v, plan, field, middle, right):
        return 'field_geometry'
    # Additional short fragments between full-height observations.
    if len(partial):
        full = right[height[right] >= 0.85 * target]
        if not _bridge(v, plan, full[full < partial[0]], partial, full[full > partial[-1]]):
            return 'field_geometry'
    plan.event.update(nested_frames=v.frame[tail[ta]].tolist(), full_height_frame=int(v.frame[first]))
    plan.path(int(v.ids[field[0]]), team, 'player', field, combined)
    return None
