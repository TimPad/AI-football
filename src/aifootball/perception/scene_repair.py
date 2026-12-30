"""Reconcile interruptions using the other paths present in the same scene.

V41 separates three situations: a real step obscured by contact, a gap in
foot measurements, and an edit in media time. Only the first can join motion
tracks. Scores and decisions use the frozen automatic input, never a roster.
"""

from dataclasses import replace

import numpy as np
import polars as pl

from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points
from aifootball.perception.boundary_repair import _View, local_identities
from aifootball.perception.continuity import _record, _shape, _valid
from aifootball.perception.label_continuity import UNMATCHED, _anchor_step, _apply, _border, _cover, _profile


def _population(v, i, j):
    """Count surviving trajectories at the actual endpoints, including non-players."""

    def occupants(i):
        lo, hi = np.searchsorted(v.ts, [v.ts[i] - 1e-5, v.ts[i] + 1e-5])
        return set(v.ids[lo:hi][v.frame[lo:hi] == v.frame[i]])

    left, right = occupants(i), occupants(j)
    return [len(left), len(right), len(left & right)]


def _camera(v, i, j):
    if v.reg is None or not v.v.frame_width or not v.v.frame_height:
        return None
    a, b = np.searchsorted(v.reg_frame, v.frame[[i, j]])
    if b >= len(v.reg_frame) or v.reg_frame[a] != v.frame[i] or v.reg_frame[b] != v.frame[j]:
        return None
    status = v.good[a : b + 1]
    if not status[0] or not status[-1]:
        return None
    width = v.v.frame_width
    center = np.array([width / 2, v.v.frame_height / 2, 1.0])
    pts = v.reg[a : b + 1][status] @ center
    if not np.isfinite(pts).all() or (np.abs(pts[:, 2]) < 1e-8).any():
        return None
    xy = pts[:, :2] / pts[:, 2:]
    return dict(valid=round(float(status.mean()), 3), shift=round(float(np.linalg.norm(xy[-1] - xy[0]) / width), 4))


def _gallery(v, z, y):
    # A single mean over several viewpoints can favour the wrong teammate.
    # Require reciprocal matches across individual, independently sampled views.
    profiles = []
    for path in (z[::-1], y):
        ix = path[v.clean[path] & (np.abs(v.ts[path] - v.ts[path[0]]) < 14.0)]
        _, vectors = v.features.take(ix)
        if len(vectors) < 5:
            return None
        if len(vectors) > 96:
            vectors = vectors[np.linspace(0, len(vectors) - 1, 96).astype(int)]
        mean = vectors.mean(0)
        norm = np.linalg.norm(mean)
        if norm < 0.65:
            return None
        profiles.append((vectors, mean / norm, np.median(v.kit[ix], axis=0)))
    (a, x, ka), (b, w, kb) = profiles
    scores = a @ b.T
    return dict(
        counts=[len(a), len(b)],
        mean=round(float(x @ w), 4),
        reciprocal=[round(float(np.median(scores.max(axis=k))), 4) for k in (0, 1)],
        kit=round(float(np.linalg.norm(ka - kb, axis=2).mean(axis=1).sum()), 2),
    )


def _describe(v, z, y):
    i, j = z[-1], y[0]
    e = _record(v, z, y)
    first, ka, x = _profile(v, z[::-1])
    last, kb, w = _profile(v, y)
    head, scale, _ = _shape(v, i, j)
    d = float(np.linalg.norm(v.xy[i] - v.xy[j]))
    kit = (
        None if ka is None or kb is None else [round(float(u), 2) for u in np.linalg.norm(ka - kb, axis=2).mean(axis=1)]
    )
    left, right = _cover(v, i), _cover(v, j)
    e.update(
        teams=v.team[[i, j]].tolist(),
        roles=v.role[[i, j]].tolist(),
        head_shift=head,
        height_ratio=scale,
        samples=[first, last],
        profile_cosine=None if x is None or w is None else round(float(x @ w), 4),
        profile_kit=kit,
        distance_m=d if np.isfinite(d) else None,
        border=_border(v, i, j),
        neighbors=[sorted(left), sorted(right)],
        cover=sorted(left & right),
        population=_population(v, i, j),
        camera=_camera(v, i, j),
        split=v.split[j],
    )
    return e


def _edit(e):
    first, last, common = e['population']
    camera = e['camera']
    # Crowds (line-ups, benches) can also produce mass turnover.
    if max(first, last) > 13:
        return False
    if not camera or camera['valid'] < 1 or e['gap_s'] > 0.11 or min(first, last) < 5:
        return False
    # A cut to a near-identical camera can leave the calibration unchanged.
    return (common <= 2 and camera['shift'] > 0.2) or (
        common <= min(first, last) / 2 and min(first, last) - common >= 4
    )


def _across_edit(e):
    bank = e['gallery']
    if not bank or min(bank['counts']) < 10 or min(e['samples']) < 15:
        return None
    low, high = sorted(bank['reciprocal'])
    if low < 0.74 or high < 0.78 or bank['mean'] < 0.87:
        return None
    # With little camera movement the image provides an independent
    # location check. Across viewpoints require much closer kit agreement.
    if e['camera']['shift'] < 0.2:
        if e['head_shift'] > 1.15 or (e['profile_cosine'] or 0) < 0.80 or low < 0.82 or bank['mean'] < 0.90:
            return None
    elif (
        bank['kit'] > 16
        and bank['mean'] < 0.94
        and not (e['head_shift'] <= 0.8 and low >= 0.75 and min(e['length']) >= 50)
    ):
        return None
    if bank['kit'] <= 32 and (e['profile_cosine'] or 0) >= 0.65:
        return 'edit_gallery'
    if bank['kit'] <= 40 and low >= 0.82 and (e['profile_cosine'] or 0) >= 0.80:
        return 'edit_gallery'
    return None


def _exclude_lookalikes(candidates, journal):
    """Keep visually indistinguishable teammates as vetoes even if spatially rejected.

    Media time is discontinuous at an edit. A nearby lookalike should not
    win by default when the real player moved during omitted play.
    """
    profiles = {}
    for pair in journal:
        if pair.get('gallery') and (pair['profile_cosine'] or 0) >= 0.90:
            for field in ('source', 'target'):
                profiles.setdefault((field, pair[field]), []).append(pair)
    for link, edge in list(candidates.items()):
        if edge['evidence'] != 'edit_gallery' or edge['profile_cosine'] < 0.90:
            continue
        rivals = [
            other
            for field in ('source', 'target')
            for other in profiles.get((field, edge[field]), ())
            if edge is not other and other['profile_cosine'] >= edge['profile_cosine'] - 0.03
        ]
        if rivals:
            edge.update(
                reason='edit_lookalike',
                rival_profiles=sorted([r['source'], r['target'], r['profile_cosine']] for r in rivals),
            )
            del candidates[link]


def _unsupported(v, z, y, e):
    """Locate a plausible bracket without moving or extrapolating the feet."""
    if e['same_raw'] and e['split'] == 'jump' and 'unknown' in e['roles']:
        if (
            len(e['cover']) >= 2
            and len(e['witnesses']) >= 2
            and e['head_shift'] <= 0.22
            and e['height_ratio'] >= 1.5
            and 10 <= min(e['length']) <= 20
            and e['gap_s'] < 0.24
            and e['scene_support'] >= 6
            and e['distance_m'] is not None
            and e['distance_m'] < 3.6
            and min(e['samples']) == 0
            and (e['profile_cosine'] is None or e['profile_cosine'] > 0.75)
        ):
            return 'covered_head'
        return None
    if e['distance_m'] is not None or e['scene_support'] < 3 or min(e['samples']) < 15 or e['height_ratio'] > 1.5:
        return None
    sim = e['profile_cosine'] or 0
    kit = sum(e['profile_kit'] or [np.inf])
    if (
        e['cover']
        and sim >= 0.81
        and kit <= 45
        and e['head_shift'] < 0.75
        and e['gap_s'] <= 0.55
        and e['scene_support'] >= 6
    ):
        return 'occluded_feet'
    if e['border'] and sim >= 0.86 and kit <= 35 and e['head_shift'] <= 0.35 and min(e['length']) >= 50:
        if e['border'] == 'bottom' and e['bracket'] is None and v.v.bench is None:
            # At the lower boundary the two trusted feet can both lie in the
            # touchline strip. No physical edge or interpolation is permitted.
            left = z[np.isfinite(v.xy[z]).all(1)]
            right = y[np.isfinite(v.xy[y]).all(1)]
            if not len(left) or not len(right):
                return None
            a, b = left[-1], right[0]
            d = float(np.linalg.norm(v.xy[a] - v.xy[b]))
            dt = float(v.ts[b] - v.ts[a])
            if not (0 < dt <= min(1.0, v.v.max_gap_s) and d <= min(0.65, dt * v.v.max_physical_speed)):
                return None
            e['touchline'] = dict(frames=[int(v.frame[a]), int(v.frame[b])], gap_s=dt, distance_m=d)
        return 'cropped_feet'
    return None


def _motion(e):
    gap = e['gap_s']
    head = e['head_shift']
    distance = e['distance_m']
    error = e['error_m']
    left, right, common = e['population']
    n = min(e['samples'])
    sim = e['profile_cosine'] or 0
    kit = sum(e['profile_kit'] or [np.inf])
    if error is None or e['same_raw'] or e['split'] or e['border']:
        return None
    camera = e['camera']
    if (
        camera
        and camera['valid'] <= 0.30
        and camera['shift'] >= 0.18
        and common >= 3
        and e['at_edge']
        and n >= 10
        and min(e['length']) <= 30
        and e['height_ratio'] < 1.4
        and 0.45 <= gap <= 0.85
        and distance < 1.3
        and error < 0.65
        and sim >= 0.72
        and kit < 90
    ):
        return 'registered_return'
    if common < 6 or n < 15 or head > 0.9 or distance > 2 or error > 1.5:
        return None
    if e['cover']:
        if gap >= 0.55 and head <= 0.55 and sim >= 0.76 and kit <= 24 and error <= 1:
            return 'delayed_profile'
        if (
            len(e['witnesses']) >= 2
            and 0.25 <= gap <= 0.55
            and distance <= 0.32
            and error <= 0.5
            and sim >= 0.65
            and kit <= 80
        ):
            return 'stationary_contact'
        if gap >= 0.6 and head <= 0.5 and e['height_ratio'] >= 1.7 and sim >= 0.66 and kit <= 52:
            return 'covered_exit'
    if (
        not e['cover']
        and all(e['neighbors'])
        and common == left - 1 == right - 1
        and common >= 8
        and 0.2 <= gap <= 0.5
        and distance <= 0.8
        and error < 0.45
        and head <= 0.45
        and sim >= 0.65
        and kit <= 80
        and min(e['clean']) == 0
    ):
        return 'single_return'
    return None


def _price(e):
    if e['evidence'] == 'edit_gallery':
        bank = e['gallery']
        return dict(
            reid=2.0 * (1 - bank['mean']), reciprocal=1.0 - np.mean(bank['reciprocal']).item(), kit=bank['kit'] / 180.0
        )
    step = e['step'] or (e.get('bracket') or {}).get('step')
    return dict(
        distance=0.20 * step[2] if step else 0.10,
        prediction=0.12 * min(1.0, e['error_m'] / 2) if e['error_m'] is not None else 0.10,
        appearance=0.24 * (1 - e['profile_cosine']) if e['profile_cosine'] is not None else 0.16,
        kit=0.12 * min(1.0, sum(e['profile_kit']) / 70) if e['profile_kit'] else 0.10,
        head=0.12 * min(1.0, e['head_shift']),
        gap=0.08 * e['gap_s'],
    )


def _candidate(v, z, y):
    i, j = z[-1], y[0]
    if v.frame[i] >= v.frame[j] or not 0.05 <= v.ts[j] - v.ts[i] <= min(1.00001, v.v.max_gap_s):
        return
    if min(len(z), len(y)) < 7 or min(v.ts[q[-1]] - v.ts[q[0]] for q in (z, y)) < 0.235:
        return
    roles = v.role[[i, j]].tolist()
    teams = v.team[[i, j]].tolist()
    known = {t for t in teams if t is not None}
    if len(known) != 1 or 'player' not in roles or not set(roles) <= {'unknown', 'player'}:
        return
    unknown = 'unknown' in roles or None in teams
    if unknown and not (v.raw[i] == v.raw[j] and v.split[j] == 'jump'):
        return
    e = _describe(v, z, y)
    e.update(team=next(iter(known)), role='player', action='visual')
    if v.v.bench is not None:
        lo, hi, side = v.v.bench
        if not np.isfinite(v.xy[[i, j]]).all() or any(
            lo <= x <= hi and abs(yy - side) <= 1.2 for x, yy in v.xy[[i, j]]
        ):
            return dict(e, reason='bench')
    if _edit(e):
        if unknown or e['same_raw'] or e['split'] or e['witnesses']:
            return dict(e, reason='edit_conflict')
        e['gallery'] = _gallery(v, z, y)
        why = _across_edit(e)
    elif not e['step']:
        if e['split'] not in (None, 'jump') or not e['scene_support']:
            return dict(e, reason='geometry')
        e['bracket'] = _anchor_step(v, z, y)
        why = _unsupported(v, z, y, e)
        if why and not (e['bracket'] or 'touchline' in e):
            return dict(e, reason='no_bracket')
    else:
        if unknown:
            return dict(e, reason='unresolved_label')
        w = v.v.frame_width
        e.update(action='join', at_edge=bool(w and any(v.box[k, 0] <= 3 or v.box[k, 2] >= w - 3 for k in [i, j])))
        why = _motion(e)
    if not why:
        return dict(e, reason='insufficient_evidence')
    e['evidence'] = why
    e['components'] = _price(e)
    e['cost'] = sum(e['components'].values())
    if not np.isfinite(e['cost']) or e['cost'] >= UNMATCHED:
        e['reason'] = 'cost'
    return e


def _relay(v, z, y, peer):
    """Check both exits when the tracker exchanged two players during overlap.

    The short, fully covered prefix of a crossing track needs independent
    evidence from its preceding path. It must end before both new exits.
    """
    i, j = z[-1], y[0]
    middle = v.seq[peer]
    k = int(np.searchsorted(v.frame[middle], v.frame[j]))
    before, after = middle[:k], middle[k:]
    if not (
        4 <= k <= 20
        and len(after) >= 40
        and v.frame[after[0]] == v.frame[j]
        and v.split[before[0]] == 'jump'
        and not v.clean[before].any()
        and v.team[after[0]] == v.team[i]
        and v.role[after[0]] == 'player'
    ):
        return
    if len(v.support(i, after[0])) < 2 or len(v.support(before[-1], j)) < 2:
        return
    if max(_shape(v, i, after[0])[0], _shape(v, before[-1], j)[0]) > 0.15:
        return
    primary = _describe(v, z, after)
    if (primary['profile_cosine'] or 0) < 0.85 or sum(primary['profile_kit']) > 38 or min(primary['samples']) < 12:
        return
    start = before[0]
    origins = []
    for end in v.ends_near(v.ts[start] - 0.14, v.ts[start]):
        if (
            v.raw[end] == v.raw[start]
            and len(v.support(end, start)) >= 3
            and v.role[end] == 'player'
            and v.team[end] == v.team[i]
            and _shape(v, end, start)[0] <= 0.15
        ):
            origins.append(v.seq[v.ids[end]])
    if len(origins) != 1:
        return
    origin = origins[0]
    if len({int(v.ids[q[0]]) for q in (origin, z, y, middle)}) != 4:
        return
    legs = [(z, after, primary), (origin, before, _describe(v, origin, before)), (before, y, _describe(v, before, y))]
    for left, right, e in legs:
        if not 0 < e['gap_s'] <= v.v.max_gap_s or v.frame[left[-1]] >= v.frame[right[0]]:
            return
        bracket = _anchor_step(v, left, right)
        if not bracket:
            return
        e.update(
            action='visual',
            evidence='reciprocal_exit',
            bracket=bracket,
            team=v.team[i],
            role='player',
            motion_break=True,
            reason='accepted',
            cut_frame=int(v.frame[j]),
            peer=peer,
        )
    return legs


def _relays(v, rows, reserved, journal):
    if v.v.bench is not None:
        return rows
    proposals = []
    for y in v.seq.values():
        j = y[0]
        if v.split[j] != 'jump' or v.role[j] != 'unknown' or len(y) < 8:
            continue
        for i in v.ends_near(v.ts[j] - 0.18, v.ts[j]):
            if (
                v.raw[i] != v.raw[j]
                or v.role[i] != 'player'
                or v.team[i] is None
                or v.team[j] not in (None, v.team[i])
                or v.step(i, j)
            ):
                continue
            if len(v.support(i, j)) < 2 or _shape(v, i, j)[0] > 0.40:
                continue
            for peer in sorted(_cover(v, i) & _cover(v, j)):
                legs = _relay(v, v.seq[v.ids[i]], y, peer)
                if legs:
                    affected = {e[key] for _, _, e in legs for key in ('source', 'target')}
                    if affected.isdisjoint(reserved):
                        proposals.append((affected, legs))
    if not proposals:
        return rows
    ids = v.ids.copy()
    fragments = v.frag.copy()
    reasons = rows['split_reason'].to_list()
    fresh = int(max(ids.max(), fragments.max())) + 1
    for affected, legs in proposals:
        if sum(not affected.isdisjoint(other) for other, _ in proposals) != 1:
            continue
        prefix = legs[1][1]
        if len(np.unique(fragments[prefix])) != 1:
            continue
        suffix = legs[0][1]
        trial = ids.copy()
        trial[prefix] = fresh
        ix = np.concatenate([v.seq[k] for k in sorted(affected)])
        if not _valid(rows[ix].with_columns(track_id=pl.Series(trial[ix])), v.v):
            continue
        ids = trial
        fragments[prefix] = fresh
        reasons[suffix[0]] = 'reciprocal_exit'
        owner = legs[1][2]['source']
        for n, (_, _, e) in enumerate(legs):
            new_id = fresh if n == 1 else e['target']
            link = [e['source'] if n == 0 else owner, new_id]
            e.update(identity_link=link, result=link, prefix_id=fresh)
            journal.append(e)
        reserved.update(affected)
        fresh += 1
    return rows.with_columns(
        track_id=pl.Series(ids), fragment_id=pl.Series(fragments), split_reason=pl.Series(reasons, dtype=pl.String)
    )


def repair_scenes(rows, venue, features, witnesses, kit, boundaries, continuity, labels, registration=None):
    if rows.is_empty() or features is None or kit is None or not witnesses or venue.H is None:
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
    aliases = local_identities(boundaries + continuity + labels)
    reserved = set(aliases) | set(aliases.values())
    for e in continuity:
        if e['reason'] == 'accepted' and e['action'] == 'split':
            reserved.update(e['result'])
    journal = []
    rows = _relays(v, rows, reserved, journal)
    starts = np.array(sorted(z[0] for k, z in v.seq.items() if k not in reserved), dtype=int)
    t = v.ts
    times = t[starts]
    candidates = {}
    for a, z in v.seq.items():
        if a in reserved:
            continue
        lo, hi = np.searchsorted(times, [t[z[-1]] + 0.05, t[z[-1]] + 1.00002])
        for j in starts[lo:hi]:
            b = int(v.ids[j])
            e = _candidate(v, z, v.seq[b])
            if e is not None:
                journal.append(e)
                if 'reason' not in e:
                    candidates[a, b] = e
    _exclude_lookalikes(candidates, journal)
    out = _apply(v, rows, candidates)
    return out.with_columns(rows['team'], rows['role']), journal
