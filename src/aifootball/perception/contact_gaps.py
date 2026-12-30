"""Reacquire a unique exit at an image boundary or behind a moving opponent."""

import numpy as np

from aifootball.perception.keeper_crossings import _Plan
from aifootball.perception.keeper_repair import _coverage


def _appearance(v, x, y, *, seconds=3, min_height=0):
    """Use only the nearest clean part of each path, looking outwards from the gap."""
    samples, kits, features = [], [], []
    for z in (x[::-1], y):
        z = z[abs(v.ts[z] - v.ts[z[0]]) <= seconds]
        breaks = np.flatnonzero(abs(np.diff(v.ts[z])) > v.limit)
        if len(breaks):
            z = z[: breaks[0] + 1]
        q = z[v.clean[z] & (v.box[z, 3] - v.box[z, 1] >= min_height)][:180]
        if len(q) < 2 or not np.isfinite(v.kit[q]).all():
            return None
        samples.append(len(q))
        kits.append(np.median(v.kit[q], axis=0))
        features.append(v.features.take(q)[1])
    shirt, shorts = np.linalg.norm(kits[0] - kits[1], axis=1).mean(axis=1)
    cosine = None
    if all(len(z) for z in features):
        a, b = (z.mean(axis=0) for z in features)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if not np.isfinite(denom) or denom < 1e-6:
            return None
        cosine = float((a @ b) / denom)
    return dict(
        shirt=float(shirt), shorts=float(shorts), cosine=cosine, clean=samples, samples=list(map(len, features))
    )


def _witnesses(v, i, j):
    """Another player has to remain separately tracked throughout the disappearance."""
    for k in v.near(i, j):
        if k == v.ids[j]:
            continue
        z = v.seq[k]
        pos = np.searchsorted(v.frame[z], v.frame[[i, j]])
        if pos[-1] >= len(z) or not np.array_equal(v.frame[z[pos]], v.frame[[i, j]]):
            continue
        run = z[pos[0] : pos[1] + 1]
        if np.max(np.diff(v.ts[run])) > 0.1 or not v.inside[run].all():
            continue
        other = v.box[z[pos]]
        yield k, other, _coverage(v.box[[i, j]], other)


def _side(v, x, y, event):
    """Short unclassified return on the same side of the image."""
    i, j = x[-1], y[0]
    width, height = v.v.frame_width, v.v.frame_height
    if not (
        v.role[j] == 'unknown'
        and v.team[j] is None
        and (v.role[y] == 'unknown').all()
        and all(team is None for team in v.team[y])
        and v.ts[y[-1]] - v.ts[j] <= 1.5
        and v.ts[i] - v.ts[x[0]] >= 2
    ):
        return 'labels'
    if not v.inside[y].all() or len(np.unique(v.raw[y])) != 1 or np.max(np.diff(v.ts[y])) > 0.12:
        return 'unstable_return'
    if abs(v.box[i, 3] - v.box[j, 3]) > 0.035 * height or not 0.25 <= v.ts[j] - v.ts[i] <= 0.9:
        return 'foot_alignment'
    # The visible extent must shrink on departure, then increase on entry.
    left = v.box[i, 0] < 0.004 * width
    for z in (x[::-1], y):
        q = z[abs(v.ts[z] - v.ts[z[0]]) <= 0.32]
        extent = v.box[q, 2] if left else width - v.box[q, 0]
        if len(q) < 5 or np.median(extent[-3:]) - extent[0] < 0.008 * width:
            return 'direction'
    m = _appearance(v, x, y)
    event['appearance'] = m
    if not m or m['clean'][0] < 12 or m['shorts'] > 18 or m['shirt'] > 28:
        return 'kit'
    if m['cosine'] is not None:
        if m['cosine'] < 0.78 or min(m['clean']) < 4:
            return 'reid'
        return None
    # In a deeply cropped exit the returning legs may have no independent
    # embedding. Require a second, continuously observed player behind them.
    if (
        v.ts[j] - v.ts[i] > 0.55
        or np.linalg.norm(v.xy[i] - v.xy[j]) > 0.8
        or v.box[i, 3] - v.box[i, 1] > 0.07 * height
        or abs(v.box[i, 3] - v.box[j, 3]) > 0.012 * height
    ):
        return 'missing_profile'
    witnesses = [
        k
        for k, box, cov in _witnesses(v, i, j)
        if cov[0] < 0.1 and cov[1] > 0.4 and np.min(v.box[[i, j], 3] - box[:, 3]) > 0.03 * height
    ]
    if len(witnesses) != 1:
        return 'unconfirmed_return'
    event.update(witness=witnesses[0])
    return None


def _bottom(v, x, y, event):
    """Match the full figures away from two head-only crops at the lower border."""
    i, j = x[-1], y[0]
    h = v.v.frame_height
    # In a corner both dimensions are clipped. Neither the head scale
    # nor the horizontal offset at the lower border is then reliable.
    if min(v.box[[i, j], 0]) < 0.01 * v.v.frame_width or max(v.box[[i, j], 2]) > 0.99 * v.v.frame_width:
        return 'corner'
    if np.linalg.norm(v.xy[i] - v.xy[j]) > 0.85 or min(v.ts[i] - v.ts[x[0]], v.ts[y[-1]] - v.ts[j]) < 2:
        return 'distance_or_duration'
    for z in (x[-5:], y[:5]):
        if not (v.box[z, 3] > 0.995 * h).all() or np.max(v.box[z, 3] - v.box[z, 1]) > 0.075 * h:
            return 'partial_crop'
    m = _appearance(v, x, y, seconds=6, min_height=0.1 * h)
    event['appearance'] = m
    if not m or min(m['samples']) < 4 or m['cosine'] < 0.85 or m['shirt'] > 20 or m['shorts'] > 25:
        return 'weak_profile'
    return None


def _behind(v, x, y, event):
    """A continuous opponent crosses the hidden player's line of sight."""
    i, j = x[-1], y[0]
    box = v.box[[i, j]]
    heights = box[:, 3] - box[:, 1]
    if (
        v.clean[i]
        or v.clean[j]
        or v.ts[j] - v.ts[i] > 0.75
        or min(heights) < 0.75 * max(heights)
        or abs(box[1, 3] - box[0, 3]) > 0.2 * min(heights)
    ):
        return 'visibility'
    matches = []
    for k, other, cov in _witnesses(v, i, j):
        if v.team[v.seq[k][0]] not in ('A', 'B') or v.team[v.seq[k][0]] == v.team[i] or min(cov) < 0.4:
            continue
        offset = (box[:, [0, 2]] - other[:, [0, 2]]).mean(axis=1) / heights
        if offset[0] * offset[1] < 0 and min(abs(offset)) > 0.12:
            matches.append((k, cov.tolist(), offset.tolist()))
    if len(matches) != 1:
        return 'no_unique_occluder'
    event['witness'], event['coverage'], event['offset'] = matches[0]
    m = _appearance(v, x, y)
    event['appearance'] = m
    if not m or min(m['clean']) < 5 or min(m['samples']) < 2 or m['cosine'] < 0.74 or max(m['shirt'], m['shorts']) > 20:
        return 'weak_profile'
    return None


def _competing(v, i, j, starts, ends):
    for k, edges, sign in ((i, starts, 1), (j, ends, -1)):
        dt = sign * (v.ts[edges] - v.ts[k])
        q = edges[(dt > 0) & (dt <= v.limit) & v.inside[edges]]
        for r in q:
            if r in (i, j) or v.team[r] not in (v.team[i], None):
                continue
            if np.linalg.norm(v.xy[k] - v.xy[r]) < 2.1:
                return True
    return False


def contact_gaps(v):
    starts = np.array([z[0] for z in v.seq.values()])
    ends = np.array([z[-1] for z in v.seq.values()])
    w, h = v.v.frame_width, v.v.frame_height
    for i in ends:
        a = int(v.ids[i])
        x = v.seq[a]
        if (
            a in v.reserved
            or len(x) < 20
            or v.role[i] != 'player'
            or v.team[i] not in ('A', 'B')
            or not v.inside[i]
            or not (v.role[x] == 'player').all()
            or not (v.team[x] == v.team[i]).all()
        ):
            continue
        dt = v.ts[starts] - v.ts[i]
        for j in starts[(dt >= 0.25) & (dt <= v.limit)]:
            b = int(v.ids[j])
            y = v.seq[b]
            if b in v.reserved or len(y) < 10 or not v.inside[j]:
                continue
            step = v.step(i, j)
            if step is None or step['distance_m'] > 1.5:
                continue
            box = v.box[[i, j]]
            if v.role[j] == 'unknown' and (max(box[:, 0]) < 0.004 * w or min(box[:, 2]) > 0.996 * w):
                mode, check = 'edge_return', _side
            elif (v.role[y] == 'player').all() and (v.team[y] == v.team[i]).all():
                if min(box[:, 3]) > 0.995 * h:
                    mode, check = 'bottom_return', _bottom
                elif step['distance_m'] <= 1.0 and not v.clean[[i, j]].any():
                    mode, check = 'behind_opponent', _behind
                else:
                    continue
            else:
                continue
            event = dict(
                mode=mode, track_id=a, tracks=[a, b], cut=int(v.frame[j]), candidate=step, edges=[], feet=[], ignored=[]
            )
            plan = _Plan(event)
            reason = check(v, x, y, event)
            if not reason and _competing(v, i, j, starts, ends):
                reason = 'alternative'
            if not reason:
                plan.path(a, v.team[i], 'player', x, y)
            yield plan, reason
