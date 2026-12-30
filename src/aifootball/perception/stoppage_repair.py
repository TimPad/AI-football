"""V42. Recover stationary players hidden by a moving foreground player.

All hypotheses refer to the unmodified V41 observations. A proposal must
account for every observation of every participating track exactly once,
including any same-frame duplicates. No identity from a roster is used.
"""

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import TOUCHLINE_M
from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points
from aifootball.perception.boundary_repair import _containment, _View, local_identities
from aifootball.perception.continuity import _valid
from aifootball.perception.label_continuity import _cover
from aifootball.perception.scene_repair import _describe
from aifootball.perception.switch_repair import _materialize


@dataclass
class _Plan:
    # Each output ID gets an ordered list of observations and one automatic
    # label anchor. A negative key denotes a new motion-only fragment.
    paths: dict[int, np.ndarray]
    anchors: dict[int, int]
    event: dict
    duplicates: list[tuple[int, int]] = field(default_factory=list)
    links: list[tuple[int, int]] = field(default_factory=list)


def _player(v, i):
    return v.role[i] == 'player' and v.team[i] is not None


def _stationary(e):
    cam = e['camera']
    return cam and cam['valid'] == 1 and cam['shift'] <= 0.015 and e['scene_support'] >= 5


def _same_line(v, indices):
    y = v.xy[indices, 1]
    return np.isfinite(y).all() and (y.max() <= TOUCHLINE_M or y.min() >= v.v.width_m - TOUCHLINE_M)


def _crossing(v, z, y, e):
    """Distinguish a screen at a restart from a departure at the bench."""
    i, j = z[-1], y[0]
    if v.v.bench is not None or not _stationary(e):
        return 'boundary'
    if e['split'] or e['same_raw'] or len(e['cover']) != 1 or not e['witnesses']:
        return 'no_screen'
    if (e['profile_cosine'] or 0) < 0.90 or min(e['samples']) < 20 or sum(e['profile_kit']) > 35:
        return 'appearance'
    if e['error_m'] is None or e['error_m'] > 0.8 or e['head_shift'] > 0.55 or e['height_ratio'] > 1.3:
        return 'motion'
    if e['distance_m'] > min(0.65, e['gap_s'] * v.v.max_physical_speed):
        return 'speed'
    left = z[v.clean[z]]
    right = y[v.clean[y]]
    if not len(left) or not len(right):
        return 'no_anchors'
    a, b = left[-1], right[0]
    dt = float(v.ts[b] - v.ts[a])
    distance = float(np.linalg.norm(v.xy[b] - v.xy[a]))
    if not _same_line(v, [a, b]) or dt > min(0.85, v.v.max_gap_s) or distance > min(0.45, dt * v.v.max_physical_speed):
        return 'moving'
    peer = v.seq[e['cover'][0]]
    q = peer[(v.frame[peer] >= v.frame[i]) & (v.frame[peer] <= v.frame[j])]
    if not _player(v, q[0]) or v.team[q[0]] == v.team[i] or len(q) < 3 or np.diff(v.ts[q]).max() > 0.09:
        return 'screen_gap'
    # The opponent must cross the player's image centre during the loss.
    offset = (v.box[q[[0, -1]], 0] + v.box[q[[0, -1]], 2] - v.box[[i, j], 0] - v.box[[i, j], 2]) * 0.5
    if offset[0] * offset[1] >= 0 or np.min(v.box[q, 3]) <= max(v.box[[i, j], 3]):
        return 'not_crossing'
    e['anchors'] = dict(frames=v.frame[[a, b]].tolist(), distance_m=distance, gap_s=dt, offset_px=offset.tolist())
    return None


def _touchlines(v, journal):
    for b, y in v.seq.items():
        j = y[0]
        if len(y) < 40 or not _player(v, j) or v.clean[j] or not _same_line(v, [j]):
            continue
        for i in v.ends_near(v.ts[j] - min(v.v.max_gap_s, 0.25), v.ts[j] - 0.04):
            a = int(v.ids[i])
            z = v.seq[a]
            if len(z) < 40 or not _player(v, i) or v.team[i] != v.team[j] or v.clean[i]:
                continue
            if v.frame[i] >= v.frame[j] or not _same_line(v, [i, j]):
                continue
            e = dict(_describe(v, z, y), action='join', evidence='touchline_screen')
            journal.append(e)
            reason = _crossing(v, z, y, e)
            if reason:
                e['reason'] = reason
                continue
            yield _Plan({a: np.r_[z, y]}, {a: a}, e)


def _tall_tail(v, z, peer):
    """Find a short terminal run duplicating a standing foreground player."""
    removed = []
    for i in z[:-5:-1]:
        k = np.searchsorted(v.frame[peer], v.frame[i])
        if k >= len(peer) or v.frame[peer[k]] != v.frame[i]:
            break
        j = peer[k]
        if (
            v.clean[i]
            or v.conf[i] > 0.55
            or _containment(v.box[i], v.box[j]) < 0.95
            or abs(v.heights[i] / max(v.heights[j], 1.0) - 1) > 0.10
        ):
            break
        removed.append((int(i), int(j)))
    if not removed or len(removed) > 3 or len(z) <= len(removed):
        return z, []
    core = z[: -len(removed)]
    if v.heights[core[-1]] * 1.75 > min(v.heights[i] for i, _ in removed):
        return z, []
    return core, removed[::-1]


def _bracket(v, left, core, right, e):
    if min(len(left), len(right)) < 30 or len(core) < 4:
        return 'short'
    if not _same_team(v, left[-1], right[0]):
        return 'labels'
    if not np.isfinite(v.xy[core]).all() or np.ptp(v.xy[core], axis=0).max() > 0.25:
        return 'moving'
    if np.max(np.minimum(v.xy[core, 0], v.v.length_m - v.xy[core, 0])) > 4:
        return 'away_from_goal'
    if not (v.clean[core].sum() >= 2 and v.clean[left[-8:]].any() and v.clean[right[:8]].any()):
        return 'visibility'
    edges = [_describe(v, left, core), _describe(v, core, right)]
    anchor = _describe(v, left, right)
    e.update(edges=edges, outer=anchor)
    if min(anchor['samples']) < 15 or (anchor['profile_cosine'] or 0) < 0.86 or sum(anchor['profile_kit']) > 50:
        return 'appearance'
    for edge in edges:
        if not _stationary(edge) or not edge['step'] or edge['distance_m'] > 0.85 or edge['height_ratio'] > 1.4:
            return 'geometry'
        if (edge['profile_cosine'] or 0) < 0.72 or sum(edge['profile_kit']) > 60:
            return 'weak_core'
        if edge['population'][2] < 6 or e['screen'] not in edge['cover']:
            return 'foreground'
    return None


def _same_team(v, i, j):
    return _player(v, i) and _player(v, j) and v.team[i] == v.team[j]


def _goal_area(v, journal):
    for u, z in v.seq.items():
        if not 5 <= len(z) <= 16 or v.team[z[0]] is not None or v.role[z[0]] != 'unknown':
            continue
        for other in sorted(_cover(v, z[-1])):
            peer = v.seq[other]
            core, tail = _tall_tail(v, z, peer)
            if len(tail) < 2 or len(core) < 4 or other not in _cover(v, core[0]):
                continue
            for i in v.ends_near(v.ts[core[0]] - 1.0, v.ts[core[0]]):
                a = int(v.ids[i])
                if not _player(v, i) or other not in _cover(v, i):
                    continue
                left, earlier = _tall_tail(v, v.seq[a], peer)
                for j in _starts(v, core[-1], 1.0):
                    b = int(v.ids[j])
                    if len({a, u, other, b}) < 4 or not _player(v, j) or other not in _cover(v, j):
                        continue
                    y = v.seq[b]
                    e = dict(_describe(v, z, y), action='join', evidence='seated_return', screen=other, previous=a)
                    journal.append(e)
                    reason = _bracket(v, left, core, y, e)
                    if reason:
                        e['reason'] = reason
                        continue
                    yield _Plan({a: np.r_[left, core, y]}, {a: a}, e, earlier + tail)


def _starts(v, i, window):
    lo, hi = np.searchsorted(v.ts, [v.ts[i] + 1.0e-5, v.ts[i] + window + 1.0e-5])
    return (j for j in range(lo, hi) if j in v.starts)


def _downward(v, path):
    """First sustained shift of the top edge onto the lower, prone player."""
    if len(path) < 8:
        return
    top = v.box[path, 1]
    scale = np.median(v.heights[path])
    for n in np.flatnonzero(np.diff(top) > 0.25 * scale) + 1:
        if (
            n >= 2
            and n + 5 <= len(path)
            and np.median(top[n : n + 5]) - np.median(top[max(0, n - 5) : n]) > 0.28 * scale
        ):
            return int(n)


def _exchange(v, z, peer, y, exit_path, cut, e):
    """Reconstruct two paths jointly rather than joining opposite teams.

    A helper bends over a stationary player. During a loss of one box the
    remaining detector alternates between the upper and lower bodies. Accept
    only a confirmed exchange, with a matching return for BOTH players.
    """
    a, u, b, c = (int(v.ids[q[0]]) for q in (z, peer, y, exit_path))
    if len({a, u, b, c}) != 4 or not _same_team(v, z[0], exit_path[0]) or v.team[y[0]] == v.team[z[0]]:
        return
    if not _stationary(e) or not e['cover'] or min(e['population']) < 5:
        return
    # Return of the second box after a gap, followed by two distinct layers.
    resume = peer[cut]
    k = int(np.searchsorted(v.frame[z], v.frame[resume]))
    if k < 30 or len(z) - k < 30 or v.frame[z[k]] != v.frame[resume]:
        return
    if v.raw[z[k]] != v.raw[z[-1]] or v.clean[z[k:]].any():
        return
    end = len(z)
    duplicates = []
    for i in z[:-7:-1]:
        m = np.searchsorted(v.frame[peer], v.frame[i])
        if m == len(peer) or v.frame[peer[m]] != v.frame[i]:
            continue
        j = peer[m]
        if _containment(v.box[i], v.box[j]) < 0.95 or abs(v.box[i, 1] - v.box[j, 1]) > 0.10 * v.heights[j]:
            break
        if v.heights[i] > 0.8 * v.heights[j]:
            return
        duplicates.append((int(i), int(j)))
        end = int(v.rank[i])
    if len(duplicates) < 2:
        return
    # Preserve isolated truncated observations, but do not use their
    # uncertain feet to join motion across the screen.
    isolated = np.setdiff1d(z[end:], [i for i, _ in duplicates])
    if len(isolated) and not z[end] < isolated[0] <= isolated[-1] < z[-1]:
        return
    nearby = peer[np.searchsorted(v.frame[peer], v.frame[z[end]]) :]
    n = _downward(v, nearby)
    m = _downward(v, y[:40])
    if not n or not m:
        return
    pivot = int(v.rank[nearby[n]])
    if not cut < pivot or len(peer) - pivot < 5 or m < 6 or v.clean[y[:m]].any():
        return
    upper = peer[cut:pivot]
    lower = z[k:end]
    front = z[:k]
    back = peer[:cut]
    bottom = peer[pivot:]
    head = y[:m]
    standing = y[m:]
    if len(lower) < 30 or len(upper) < 30 or min(len(standing), len(exit_path)) < 30:
        return
    both, upper_pos, lower_pos = np.intersect1d(v.frame[upper], v.frame[lower], return_indices=True)
    if len(both) < 0.75 * min(len(upper), len(lower)):
        return
    height = np.median(v.heights[lower])
    separation = v.box[lower[lower_pos], 1] - v.box[upper[upper_pos], 1]
    if np.median(separation) < 0.30 * height or np.mean(separation > 0) < 0.85:
        return
    if np.max(np.ptp(v.xy[lower], axis=0)) > 0.9 or not np.isfinite(v.xy[lower]).all():
        return
    if _containment(v.box[upper[0]], v.box[lower[0]]) < 0.8:
        return
    # The upper return must agree both with clean views outside the
    # occlusion and independent tracking in the reverse direction.
    anchor = _describe(v, front, exit_path)
    if min(anchor['samples']) < 3 or (anchor['profile_cosine'] or 0) < 0.8 or sum(anchor['profile_kit']) > 75:
        return
    if len(v.support(head[-1], exit_path[0])) < 2:
        return
    edges = []
    for parts in ((front, upper, head, exit_path), (back, lower, bottom, standing)):
        for left, right in zip(parts, parts[1:]):
            edge = _describe(v, left, right)
            if not edge['step'] or edge['head_shift'] > 0.65 or edge['distance_m'] > 1.3 or not _stationary(edge):
                return
            edges.append(edge)
    # Both reappearances must stay in the same part of the frame.
    for left, right in ((upper, head), (lower, bottom)):
        if abs(np.median(v.box[left[-12:], 1]) - np.median(v.box[right[:10], 1])) > 0.3 * height:
            return
    e.update(
        edges=edges,
        outer=anchor,
        layer_separation=float(np.median(separation) / height),
        split_frames=v.frame[[resume, z[end], bottom[0], standing[0]]].tolist(),
    )
    if not len(isolated):
        return _Plan(
            {a: np.r_[front, upper, head, exit_path], b: np.r_[back, lower, bottom, standing]},
            {a: a, b: b},
            e,
            duplicates[::-1],
        )
    n = np.searchsorted(v.frame[upper], v.frame[isolated[0]])
    if n == 0 or n == len(upper) or not v.step(upper[n - 1], upper[n]):
        return
    if v.frame[isolated[-1]] >= v.frame[upper[n]]:
        return
    e['motion_break'] = v.frame[isolated].tolist()
    return _Plan(
        {
            a: np.r_[front, upper[:n]],
            -1: isolated,
            u: np.r_[upper[n:], head, exit_path],
            b: np.r_[back, lower, bottom, standing],
        },
        {a: a, -1: a, u: a, b: b},
        e,
        duplicates[::-1],
        [(a, -1), (a, u)],
    )


def _contacts(v, journal):
    for u, peer in v.seq.items():
        if len(peer) < 45 or v.role[peer[0]] != 'unknown' or v.team[peer[0]] is not None or v.clean[peer].any():
            continue
        cuts = np.flatnonzero(np.diff(v.ts[peer]) >= 0.35) + 1
        if len(cuts) != 1 or not 5 <= cuts[0] <= len(peer) - 35:
            continue
        for i in v.ends_near(v.ts[peer[-1]] - 1.0, v.ts[peer[-1]]):
            if not _player(v, i) or u not in _cover(v, i):
                continue
            z = v.seq[v.ids[i]]
            for j in _starts(v, peer[-1], 0.3):
                if not _player(v, j) or v.team[j] == v.team[i] or v.clean[j]:
                    continue
                for out in _starts(v, j, 1.5):
                    if not _same_team(v, i, out):
                        continue
                    y = v.seq[v.ids[j]]
                    e = dict(
                        _describe(v, z, y),
                        action='reroute',
                        evidence='stationary_exchange',
                        peer=u,
                        exit=int(v.ids[out]),
                    )
                    journal.append(e)
                    plan = _exchange(v, z, peer, y, v.seq[v.ids[out]], int(cuts[0]), e)
                    if plan is None:
                        e['reason'] = 'unconfirmed_exit'
                    else:
                        yield plan


def _validate(v, rows, plan, affected):
    used = np.concatenate([*plan.paths.values(), np.array([i for i, _ in plan.duplicates], dtype=int)])
    if not np.array_equal(np.sort(used), np.sort(np.concatenate([v.seq[k] for k in affected]))):
        return 'coverage'
    removed = {i for i, _ in plan.duplicates}
    for i, j in plan.duplicates:
        if j in removed or v.frame[i] != v.frame[j] or _containment(v.box[i], v.box[j]) < 0.95:
            return 'duplicate_conflict'
    for owner in set(plan.anchors.values()):
        q = np.concatenate([z for k, z in plan.paths.items() if plan.anchors[k] == owner])
        if (np.diff(v.frame[q]) <= 0).any() or (np.diff(v.ts[q]) <= 0).any():
            return 'overlap'
        if np.diff(v.ts[q]).max(initial=0) > v.v.max_gap_s + 1.0e-5:
            return 'time'
    for z in plan.paths.values():
        if v.v.bench is not None:
            lo, hi, side = v.v.bench
            transitions = np.flatnonzero(np.diff(v.ids[z]))
            for k in transitions:
                x, y = v.xy[z[k : k + 2]].T
                if ((lo <= x) & (x <= hi) & (abs(y - side) <= 1.2)).any():
                    return 'bench'
        if not _valid(rows[z].with_columns(track_id=pl.lit(1)), v.v):
            return 'speed'
    return None


def _publish(v, rows, plans, reserved):
    paths = dict(v.seq)
    ids = v.ids.copy()
    fresh = int(max(ids.max(), v.frag.max())) + 1
    keep = np.ones(len(rows), bool)
    sets = [set(map(int, np.unique(v.ids[np.concatenate(list(plan.paths.values()))]))) for plan in plans]
    # Do not discard another proposal's only copy of a detection.
    drops = Counter(i for plan in plans for i, _ in plan.duplicates)
    counts = Counter(k for s in sets for k in s)
    touched = set()
    anchors = {}
    for plan, affected in zip(plans, sets, strict=True):
        e = plan.event
        if reserved & affected or any(counts[k] > 1 for k in affected) or any(j in drops for _, j in plan.duplicates):
            e['reason'] = 'competing'
            continue
        reason = _validate(v, rows, plan, affected)
        if reason:
            e['reason'] = reason
            continue
        touched.update(affected)
        for k in affected:
            paths.pop(k)
        keys = {}
        segments = []
        for key, z in plan.paths.items():
            tid = key
            if key < 0:
                tid = fresh
                fresh += 1
            keys[key] = tid
            paths[tid] = z
            ids[z] = tid
            anchors[tid] = plan.anchors[key]
            for part in np.split(z, np.flatnonzero(np.diff(v.ids[z])) + 1):
                segments.append(
                    dict(
                        source=int(v.ids[part[0]]),
                        track=tid,
                        visual=plan.anchors[key],
                        frames=v.frame[part[[0, -1]]].tolist(),
                        count=len(part),
                    )
                )
        duplicates = []
        for i, j in plan.duplicates:
            keep[i] = False
            duplicates.append(
                dict(
                    frame=int(v.frame[i]),
                    drop=int(v.ids[i]),
                    keep=int(v.ids[j]),
                    containment=_containment(v.box[i], v.box[j]),
                    box=v.box[i].tolist(),
                    kept_box=v.box[j].tolist(),
                )
            )
        e.update(
            reason='accepted',
            segments=segments,
            duplicates=duplicates,
            identity_links=[[keys[a], keys[b]] for a, b in plan.links],
        )
    if not touched:
        return rows
    out = _materialize(v, rows, paths, ids, touched).filter(keep)
    # Labels follow the external clean anchors, never the longest mixed part.
    return out.with_columns(
        *[
            pl.col('track_id')
            .replace_strict(
                {k: values[v.seq[a][0]] for k, a in anchors.items()}, default=pl.col(name), return_dtype=pl.String
            )
            .alias(name)
            for name, values in [('team', v.team), ('role', v.role)]
        ]
    )


def repair_stoppages(rows, venue, features, witnesses, kit, boundaries, continuity, labels, scenes, registration=None):
    if rows.is_empty() or features is None or kit is None or not witnesses or venue.H is None or registration is None:
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    xy = apply_homography(venue.H, undistort_points(rows.select('foot_x', 'foot_y').to_numpy(), venue.calib))
    valid = (
        rows['in_pitch'].fill_null(False).to_numpy()
        & np.isfinite(xy).all(1)
        & (xy >= -0.5).all(1)
        & (xy <= [venue.length_m + 0.5, venue.width_m + 0.5]).all(1)
    )
    xy[~valid] = np.nan
    v = _View(
        rows,
        xy,
        replace(features, index=features.index[order]),
        {k: w[order] for k, w in witnesses.items()},
        kit[order],
        venue,
        registration,
    )
    aliases = local_identities(boundaries + continuity + labels + scenes)
    reserved = set(aliases) | set(aliases.values())
    for e in continuity:
        if e['reason'] == 'accepted' and e['action'] == 'split':
            reserved.update(e['result'])
    journal = []
    plans = [*_touchlines(v, journal), *_goal_area(v, journal), *_contacts(v, journal)]
    return _publish(v, rows, plans, reserved), journal
