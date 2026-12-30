"""V39. Recheck interruptions on frozen automatic paths without roster or review data.

Cut local conflicts first. Reserve the affected IDs and V38 boundary decisions
before solving a one-to-one assignment for the remaining ends. A visual link
is only an alias. It must not produce an interpolated step in projected state.
"""

from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import assign_candidates
from aifootball.perception.boundary_repair import _View
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps


@dataclass(frozen=True)
class _Node:
    track_id: int


def _scene(view, i, j):
    t = view.ts
    start, stop = np.searchsorted(t, [t[i] - 0.24, t[i] + 1.0e-5])
    lo, hi = np.searchsorted(t, [t[j] - 1.0e-5, t[j] + 0.24])
    return len(set(view.raw[start:stop]) & set(view.raw[lo:hi]))


def _kit(edge):
    return sum(edge['kit']) if edge['kit'] is not None else None


def _peer(view, a, b):
    if not len(a) or not len(b):
        return None, None
    edge = view.describe(a, b)
    return edge['cosine'], _kit(edge)


def _nearby(view, z, y):
    """Compare clean sections of simultaneous trajectories, never splice them."""
    t = view.ts
    i, j = z[-1], y[0]
    lo, hi = np.searchsorted(t, [t[i] - 0.24, t[j] + 0.24])
    for tid in np.unique(view.ids[lo:hi]):
        if tid in (view.ids[i], view.ids[j]):
            continue
        path = view.seq[tid]
        near = path[(path >= lo) & (path < hi)]
        dist = np.linalg.norm(view.xy[near, None] - view.xy[[i, j]], axis=2)
        if not (dist < 1.5).any():
            continue
        pre, post = path[t[path] <= t[i]], path[t[path] >= t[j]]
        yield dict(
            track=int(tid),
            start_s=float(t[path[0]] - t[i]),
            end_s=float(t[path[-1]] - t[j]),
            distance_m=float(np.nanmin(dist)),
            outgoing=_peer(view, z, post),
            incoming=_peer(view, pre, y),
            through=_peer(view, pre, post),
        )


def _conflict(edge, peer):
    """Evidence that a neighbour, not the current path, owns an exit."""
    gap = edge['gap_s']
    clean = edge['clean']
    old = edge['cosine']
    kit = _kit(edge)
    outgoing, shirt = peer['outgoing']
    incoming, shorts = peer['incoming']
    d = peer['distance_m']
    start, end = peer['start_s'], peer['end_s']
    if not edge['same_raw']:
        if outgoing is not None and outgoing > old and d < 1.5:
            return 'competing_exit'
        return None
    if 0.2 <= gap <= 0.5 and min(clean) == 0 and max(clean) >= 15 and len(edge['witnesses']) < 2 and d < 0.3:
        if clean[1] == 0 and end >= 0.5 and start >= -0.25 and (outgoing or 0) > 0.82 and shirt < 32:
            return 'covered_tail'
        if (
            clean[0] == 0
            and start <= -0.5
            and 0 <= end <= 0.32
            and (incoming or 0) > 0.8
            and shorts < 30
            and edge['scale'] >= 1.5
        ):
            return 'covered_entry'
    if old is None or min(clean) < 8:
        return None
    if gap <= 0.22 and old < 0.8 and kit > 40 and d < 0.5:
        if abs(end) < 0.25 and (incoming or 0) >= old + 0.08 and shorts < kit and min(edge['length']) <= 40:
            return 'competing_entry'
        if 0 <= start < 0.45 and (outgoing or 0) >= old and shirt < kit - 18:
            return 'competing_exit'
        if -0.10 <= end <= 0 and (incoming or 0) >= old - 0.03 and shorts < kit - 28:
            return 'competing_entry'
    through = peer['through'][1]
    if (
        gap >= 0.48
        and edge['scale'] > 1.35
        and d < 0.35
        and min(outgoing or 0, incoming or 0) > old + 0.035
        and through is not None
        and through > kit + 15
    ):
        return 'crossed_profiles'
    return None


def _cut_reason(view, z, y, edge):
    i, j = z[-1], y[0]
    gap = edge['gap_s']
    votes = len(edge['witnesses'])
    dist = _kit(edge)
    a, b = view.box[[i, j]]
    heights = view.heights[[i, j]]
    edge['scale'] = float(max(heights) / max(1.0, min(heights)))
    if edge['same_raw']:
        if view.visibility[i] != 'occluded':
            return None
        if not (
            (gap >= 0.20 and min(edge['clean']) == 0 and min(edge['length']) <= 32)
            or (edge['cosine'] is not None and edge['cosine'] < 0.8 and dist > 40)
            or (gap >= 0.48 and edge['scale'] > 1.35 and np.linalg.norm(view.xy[i] - view.xy[j]) < 1)
        ):
            return None
    else:
        if gap < 0.5 or edge['cosine'] is None:
            return None
        width, height = view.v.frame_width, view.v.frame_height
        if not width or not height:
            return None
        widths = np.array([a[2] - a[0], b[2] - b[0]])
        # An exit and a re-entry at opposite ends of a crop are unsafe,
        # even with high cosine similarity for same-colour shirts.
        if votes == 0 and gap >= 0.55:
            bottom = min(a[3], b[3]) >= height - 3 and max(heights) < height * 0.10
            if (
                bottom
                and max(widths / np.maximum(1.0, heights)) > 2
                and abs(a[0] - b[0]) > 1.5 * max(widths)
                and dist >= 20
                and view.visibility[i] == 'occluded'
            ):
                return 'bottom_crop'
            side = max(a[0], b[0]) <= 3 or min(a[2], b[2]) >= width - 3
            if side and max(widths / np.maximum(1.0, heights)) < 0.21 and dist > 40:
                return 'side_crop'
        top = min(a[1], b[1]) <= 3 and dist > 40 and votes == 0 and gap >= 0.6 and edge['scene_support'] < 5
        pan = gap >= 0.8 and votes < 2 and edge['scene_support'] < 3 and dist > 65
        if not (top or pan):
            return None
    for peer in _nearby(view, z, y):
        reason = _conflict(edge, peer)
        if reason:
            edge['peer'] = peer
            return reason
    return None


def _valid(rows, venue):
    quality = audit_steps(project_tracks(rows.sort('frame_id', 'track_id'), venue), venue.max_physical_speed)
    return not quality.invalid and not quality.jumps


def _record(view, z, y):
    i, j = z[-1], y[0]
    return dict(
        view.describe(z, y),
        source=int(view.ids[i]),
        target=int(view.ids[j]),
        at=float(view.ts[i]),
        gap_s=float(view.ts[j] - view.ts[i]),
        same_raw=bool(view.raw[i] == view.raw[j]),
        length=[len(z), len(y)],
        scene_support=_scene(view, i, j),
        fragments=[int(view.frag[i]), int(view.frag[j])],
    )


def _cuts(view, rows, reserved, journal):
    ids = view.ids.copy()
    fragments = view.frag.copy()
    reasons = rows['split_reason'].to_list()
    fresh = int(max(ids.max(), fragments.max())) + 1
    for tid, z in view.seq.items():
        if tid in reserved or view.role[z[0]] != 'player':
            continue
        dt = np.diff(view.ts[z])
        for k in np.flatnonzero((dt >= 0.06) & (dt <= 1.00001)) + 1:
            if min(k, len(z) - k) < 6:
                continue
            left, right = z[:k], z[k:]
            i, j = left[-1], right[0]
            if view.raw[i] == view.raw[j] and view.visibility[i] != 'occluded':
                continue
            if view.raw[i] != view.raw[j] and dt[k - 1] < 0.5:
                continue
            if min(view.ts[i] - view.ts[z[0]], view.ts[z[-1]] - view.ts[j]) < 0.235:
                continue
            edge = _record(view, left, right)
            reason = _cut_reason(view, left, right, edge)
            if not reason:
                continue
            edge.update(action='split', evidence=reason)
            journal.append(edge)
            trial = rows[z].with_columns(
                track_id=pl.Series(np.where(np.arange(len(z)) < k, tid, fresh), dtype=pl.Int32)
            )
            if not _valid(trial, view.v):
                edge['reason'] = 'path_rejected'
                continue
            ids[right] = fresh
            if fragments[i] == fragments[j]:
                fragments[right[fragments[right] == fragments[j]]] = fresh
            reasons[j] = 'continuity_conflict'
            edge.update(reason='accepted', result=[tid, fresh])
            reserved.add(tid)
            fresh += 1
            break
    return rows.with_columns(
        track_id=pl.Series(ids), fragment_id=pl.Series(fragments), split_reason=pl.Series(reasons, dtype=pl.String)
    )


def _shape(view, i, j):
    a, b = view.box[[i, j]]
    heights = view.heights[[i, j]]
    dx = ((a[0] + a[2]) - (b[0] + b[2])) * 0.5
    head = float(np.hypot(dx, a[1] - b[1]) / max(1.0, max(heights)))
    scale = float(max(heights) / max(1.0, min(heights)))
    width = view.v.frame_width
    side = bool(width and (max(a[0], b[0]) <= 3 or min(a[2], b[2]) >= width - 3))
    return head, scale, side


def _unassigned(e):
    """A known player must anchor a short, geometrically plausible continuation."""
    missing = e['cosine'] is None
    v = 0 if missing else e['cosine']
    kit = _kit(e)
    votes = len(e['witnesses'])
    dt = e['gap_s']
    head, scale = e['head_shift'], e['height_ratio']
    error = e['error_m']
    distance = e['distance_m']
    length = min(e['length'])
    if not e['scene_support'] or e['split'] or (not missing and v < 0.80) or (kit is not None and kit > 50):
        return None
    if v >= 0.85 and kit <= 24 and head <= 0.35 and error < 1 and dt <= 0.5:
        return 'unassigned'
    if (
        votes >= 2
        and 0.18 <= dt < 0.5
        and distance <= 1.2
        and head <= 0.7
        and error <= 1.4
        and length <= 30
        and scale <= 2.1
    ):
        return 'short_occlusion'
    if (
        votes
        and kit is not None
        and head < 0.55
        and length <= 65
        and dt <= 0.5
        and distance < 1
        and error <= 0.9
        and missing
    ):
        return 'near_occlusion'
    if (
        not votes
        and missing
        and kit is not None
        and kit <= 42
        and head < 0.5
        and dt <= 0.60
        and length >= 20
        and distance < 1.6
        and error < 1.8
        and e['scene_support'] >= 5
    ):
        return 'partial'
    if (
        not votes
        and missing
        and e['scene_support'] >= 5
        and head <= 0.38
        and dt <= 0.36
        and length >= 10
        and distance < 1.6
        and (kit is None or kit <= 30)
        and error < 1.2
    ):
        return 'orphan'
    return None


def _evidence(e):
    """Choose one auditable reason before weighting the surviving alternatives.

    Head displacement is normalized by the larger box height. A missing
    descriptor can trigger a fallback. A contradictory descriptor cannot.
    """
    missing = e['cosine'] is None
    v = 0 if missing else e['cosine']
    kit = _kit(e)
    votes = len(e['witnesses'])
    dt = e['gap_s']
    head, scale, side = e['head_shift'], e['height_ratio'], e['side']
    error = e['error_m']
    clean = min(e['clean'])
    distance = e['distance_m']
    length = min(e['length'])
    if e['same_raw']:
        if e['split'] not in ('jump', 'path_speed', 'appearance'):
            return None
        if (
            dt <= 0.17
            and head <= 0.34
            and votes >= 2
            and kit is not None
            and kit <= 55
            and (v >= 0.8 or (missing and votes == 4))
        ):
            return 'short_interruption'
        if v >= 0.87 and votes >= 3 and kit <= 25 and dt <= 0.35 and head <= 0.4:
            return 'same_source'
        return None
    if e['split'] not in (None, 'loss') or e['touch_top'] or dt < 0.11:
        return None
    if e['infer']:
        return _unassigned(e)
    if not e['scene_support']:
        return None
    if votes >= 2 and (head <= 1.2 or distance <= 1.5):
        if v >= 0.75 and kit <= 47 and distance <= 2.8:
            return 'consensus'
        if (
            missing
            and kit is not None
            and ((kit <= 40 and clean < 6 and error <= 2.1 and dt <= 0.36) or (side and distance <= 1 and kit <= 50))
        ):
            return 'partial'
    if side and dt > 0.94:
        return None
    if side and dt >= 0.18 and head <= 1.1 and v >= 0.77 and kit <= 38 and length >= 15 and distance <= 5:
        return 'lateral_return'
    if e['scene_support'] < 2:
        return None
    if kit is None:
        return None
    if v >= 0.81 and kit <= 33 and length >= 30 and clean >= 6 and dt >= 0.14 and head <= 1.6 and distance <= 5:
        return 'appearance'
    if v >= 0.76 and kit < 27 and head < 0.7 and dt > 0.3 and distance < 2.5 and length > 40:
        return 'matched_kit'
    if v >= 0.72 and kit < 42 and head < 0.27 and scale > 1.2 and dt >= 0.2 and distance < 2.5 and length >= 20:
        return 'stable_head'
    if v >= 0.77 and kit < 36 and head <= 1.05 and dt <= 0.20 and distance < 2 and length > 35:
        return 'brief'
    if v >= 0.74 and kit <= 36 and dt >= 0.75 and distance < 0.8 and error < 0.6 and not side:
        return 'stationary'
    if v > 0.83 and kit <= 60 and head < 1.1 and distance < 3 and error <= 1 and dt > 0.5:
        return 'prediction'
    # Long pauses require the stronger shirt match above. Broadcast graphics
    # can obscure a new entrant standing on almost exactly the same spot.
    if (
        distance < 0.62
        and 0.42 < dt < 0.75
        and clean >= 15
        and kit < 70
        and head < 1
        and v >= 0.76
        and e['scene_support'] >= 5
    ):
        return 'stationary'
    if v > 0.77 and scale >= 1.8 and head < 1.25 and dt <= 0.56 and kit <= 60 and e['scene_support'] >= 5:
        return 'truncated'
    if v >= 0.85 and kit < 20 and dt > 0.35 and distance < 5.5 and e['isolated']:
        return 'isolated'
    if missing and kit <= 36 and clean >= 3 and dt <= 0.2 and scale >= 1.5 and head < 0.9:
        return 'short_profile'
    return None


def _visual_bridge(view, z, y, e):
    # Reacquisition with clipped legs. Require a second, metrically plausible
    # pair of observations bracketing the gap. No interpolation across it.
    if e['infer'] or e['split'] not in ('jump', 'path_speed', None) or not e['scene_support']:
        return False
    head, scale = e['head_shift'], e['height_ratio']
    votes = len(e['witnesses'])
    missing = e['cosine'] is None
    v = 0 if missing else e['cosine']
    kit = _kit(e)
    if e['same_raw']:
        if not (votes >= 2 and head <= 0.30 and scale >= 1.20 and e['gap_s'] <= 0.36):
            return False
        if not (
            v >= 0.72
            and kit <= 48
            or votes >= 4
            and (missing and (kit is None or kit <= 35) or v >= 0.65 and kit <= 46)
        ):
            return False
    elif not (votes >= 2 and head <= 0.16 and scale >= 1.3 and (v >= 0.84 and kit <= 35 or votes >= 4 and missing)):
        return False
    anchors = []
    for a in z[:-16:-1]:
        for b in y[:15]:
            step = view.step(a, b)
            if step and step[2] <= 0.80:
                anchors.append((step[0], step[2], int(view.frame[a]), int(view.frame[b]), step))
    if not anchors:
        return False
    _, _, left, right, step = min(anchors)
    e.update(anchor_frames=[left, right], anchor_step=step, action='visual', evidence='cropped_feet')
    return True


def _proposal(view, z, y):
    i, j = z[-1], y[0]
    if view.frame[i] >= view.frame[j] or not 0.05 <= view.ts[j] - view.ts[i] <= min(1.00001, view.v.max_gap_s):
        return None
    if min(len(z), len(y)) < 6 or min(view.ts[i] - view.ts[z[0]], view.ts[y[-1]] - view.ts[j]) < 0.235:
        return None
    if view.role[i] not in ('player', 'unknown') or view.role[j] not in ('player', 'unknown'):
        return None
    known = [k for k in (i, j) if view.team[k] is not None and view.role[k] == 'player']
    if not known or (view.team[i] is not None and view.team[j] is not None and view.team[i] != view.team[j]):
        return None
    step = view.step(i, j)
    if step is None and len(view.support(i, j)) < 2:
        return None
    e = _record(view, z, y)
    head, scale, side = _shape(view, i, j)
    e.update(
        action='join',
        split=view.split[j],
        head_shift=head,
        height_ratio=scale,
        side=side,
        touch_top=bool(min(view.box[i, 1], view.box[j, 1]) <= 3),
        infer=len(known) < 2,
        team=view.team[known[0]],
        distance_m=step[1] if step else None,
    )
    if step is None:
        if view.v.bench is not None:
            lo, hi, side_y = view.v.bench
            if any(lo <= x <= hi and abs(yy - side_y) <= 1.2 for x, yy in view.xy[[i, j]]):
                e['reason'] = 'bench'
                return e
        if _visual_bridge(view, z, y, e):
            e['cost'] = 0.25 + 0.3 * e['anchor_step'][2]
        else:
            e['reason'] = 'geometry'
        return e
    if e['error_m'] is None:
        e['reason'] = 'unreliable_motion'
        return e
    if (
        not e['scene_support']
        and not e['infer']
        and not e['split']
        and len(e['witnesses']) >= 2
        and (e['cosine'] or 0) >= 0.87
        and _kit(e) <= 50
        and min(e['clean']) >= 15
        and step[2] <= 0.45
    ):
        e.update(action='visual', evidence='scene_change', cost=0.25 + 0.3 * step[2])
        return e
    e['isolated'] = step[1] > 5 and not any(_nearby(view, z, y))
    support = _evidence(e)
    if not support:
        e['reason'] = 'insufficient_evidence'
        return e
    e['evidence'] = support
    motion = min(1.0, e['error_m'] / (POSITION_TOLERANCE_M + view.v.max_physical_speed * e['gap_s']))
    kit = _kit(e)
    appearance = min(1.0, (1 - e['cosine']) / 0.35) if e['cosine'] is not None else 0.85
    e['components'] = dict(
        distance=0.2 * step[2],
        motion=0.15 * motion,
        kit=0.15 * min(1.0, kit / 60 if kit is not None else 0.9),
        reid=0.25 * appearance,
        disagreement=0.15 * (1 - len(e['witnesses']) / len(view.w)),
        gap=0.1 * e['gap_s'],
    )
    e['cost'] = sum(e['components'].values())
    return e


def _bracket_unknown(view, pending):
    """Only a complete A→unknown→A can explain two consecutive lost foot points."""
    left = {}
    right = {}
    for e in pending:
        if not (
            e.get('reason') == 'geometry'
            and e['same_raw']
            and e['split'] == 'jump'
            and e['infer']
            and e['gap_s'] <= 0.17
            and e['head_shift'] <= 0.2
            and e['height_ratio'] >= 1.3
            and len(e['witnesses']) >= 4
        ):
            continue
        a, b = e['source'], e['target']
        if view.role[view.seq[b][0]] == 'unknown':
            left.setdefault(b, []).append(e)
        if view.role[view.seq[a][0]] == 'unknown':
            right.setdefault(a, []).append(e)
    for k in sorted(left.keys() & right.keys()):
        if len(left[k]) != 1 or len(right[k]) != 1 or view.clean[view.seq[k]].any():
            continue
        first, last = left[k][0], right[k][0]
        if first['team'] != last['team']:
            continue
        anchor = view.describe(view.seq[first['source']], view.seq[last['target']])
        if (
            anchor['step']
            and anchor['step'][2] <= 0.5
            and (anchor['cosine'] or 0) >= 0.72
            and _kit(anchor) <= 38
            and len(anchor['witnesses']) >= 4
            and min(anchor['clean']) >= 10
        ):
            for e in (first, last):
                e.update(
                    action='visual', evidence='hidden_interval', anchor=anchor, cost=0.25 + 0.3 * anchor['step'][2]
                )


def _resolve(view, rows, reserved, journal):
    ordered = [_Node(k) for k in sorted(view.seq)]
    order = {n.track_id: i for i, n in enumerate(ordered)}
    starts = np.array(sorted(z[0] for k, z in view.seq.items() if k not in reserved), dtype=int)
    t = view.ts
    times = t[starts]
    candidates = {}
    for a, z in view.seq.items():
        if a in reserved:
            continue
        lo, hi = np.searchsorted(times, [t[z[-1]] + 0.05, t[z[-1]] + 1.00001])
        for j in starts[lo:hi]:
            b = int(view.ids[j])
            e = _proposal(view, z, view.seq[b])
            if e is not None:
                journal.append(e)
    _bracket_unknown(view, journal)
    cut = 0.90
    for e in journal:
        if 'cost' not in e:
            continue
        if not np.isfinite(e['cost']) or e['cost'] >= cut:
            e['reason'] = 'cost'
        else:
            candidates[order[e['source']], order[e['target']]] = e
    links = assign_candidates(ordered, candidates, cut, 0.10)
    incoming = {b for b, _ in links.values()}
    mapping = {}
    labels = {}
    for first in sorted(links.keys() - incoming):
        path = [first]
        edges = []
        while path[-1] in links:
            a = path[-1]
            b = links[a][0]
            path.append(b)
            edges.append(candidates[order[a], order[b]])
        ix = np.concatenate([view.seq[k] for k in path])
        raw = view.raw[ix]
        runs = raw[np.r_[True, raw[1:] != raw[:-1]]]
        reason = None
        # The two edges of an occluded interval share an anchor. If a
        # competing assignment took one edge, reject the unmatched half.
        hidden = [tuple(e['anchor']['frames']) for e in edges if e['evidence'] == 'hidden_interval']
        if any(hidden.count(key) != 2 for key in set(hidden)):
            reason = 'partial_interval'
        elif len(set(e['team'] for e in edges)) != 1:
            reason = 'chain_labels'
        elif len(np.unique(runs)) != len(runs):
            reason = 'chain_split'
        elif (np.diff(view.frame[ix]) <= 0).any() or (np.diff(t[ix]) <= 0).any():
            reason = 'overlap'
        # Motion components stay separate across a visual link. Alias each
        # component directly to the root, never to an intermediate alias.
        owner = {first: first}
        for a, b, edge in zip(path[:-1], path[1:], edges, strict=True):
            owner[b] = b if edge['action'] == 'visual' else owner[a]
        team = edges[0]['team']
        if not reason:
            trial = rows[ix].with_columns(
                track_id=pl.col('track_id').replace(owner), role=pl.lit('player'), team=pl.lit(team)
            )
            if not _valid(trial, view.v):
                reason = 'path_rejected'
        if reason:
            for edge in edges:
                edge['reason'] = reason
            continue
        mapping.update(owner)
        labels.update(dict.fromkeys(path, team))
        for edge in edges:
            current = owner[edge['target']]
            if edge['action'] == 'visual':
                edge.update(result=[first, current], identity_link=[first, current], motion_break=True)
            else:
                edge['result'] = [current]
    if not mapping:
        return rows
    tid = pl.col('track_id')
    return rows.with_columns(
        track_id=tid.replace(mapping),
        team=tid.replace_strict(labels, default=pl.col('team'), return_dtype=pl.String),
        role=pl.when(tid.is_in(list(mapping))).then(pl.lit('player')).otherwise(pl.col('role')),
    )


def reconcile(rows, venue, features, witnesses, kit, previous, registration=None):
    """Only automatic labels. Source indices can be sparse after duplicate removal."""
    if rows.is_empty() or features is None or kit is None or not witnesses or venue.H is None:
        return rows, []
    from aifootball.geometry.homography import apply_homography
    from aifootball.geometry.undistort import undistort_points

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
    view = _View(
        rows,
        xy,
        replace(features, index=features.index[order]),
        {k: w[order] for k, w in witnesses.items()},
        kit[order],
        venue,
        registration,
    )
    view.visibility = rows['visibility'].to_numpy()
    reserved = {tid for change in previous if change['reason'] == 'accepted' for tid in change['result_ids']}
    journal = []
    rows = _cuts(view, rows, reserved, journal)
    result = _resolve(view, rows, reserved, journal)
    return result, journal
