"""Reassess weak automatic labels around a dropout, using immutable evidence.

A team conflict is never a cost penalty. First verify that one label can be
replaced (cropped shirt, interrupted observation or unreliable role). Only
then admit an edge to the assignment. Never use review IDs or roster data.
"""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import assign_candidates
from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points
from aifootball.perception.boundary_repair import _View, local_identities
from aifootball.perception.continuity import _Node, _record, _shape, _valid
from aifootball.perception.identity_teams import GOAL_ZONE_M, GOALKEEPER_MIN_S
from aifootball.perception.label_repair import TEAMS, LabelEvidence
from aifootball.state.quality import POSITION_TOLERANCE_M

UNMATCHED = 0.80


def _profile(view, path):
    """Look past a prolonged occlusion. Never admit a masked sample."""
    q = path[:160]
    clean = q[view.clean[q] & (np.abs(view.ts[q] - view.ts[q[0]]) < 4.0)][:40]
    if not len(clean):
        return 0, None, None
    _, vectors = view.features.take(clean)
    descriptor = None
    if len(vectors):
        mean = vectors.mean(0)
        norm = np.linalg.norm(mean)
        if norm >= 0.65:
            descriptor = mean / norm
    return len(clean), np.median(view.kit[clean], axis=0), descriptor


def _cover(view, i):
    """Tracks covering a significant part of the box at this exact frame."""
    lo, hi = np.searchsorted(view.ts, [view.ts[i] - 1e-5, view.ts[i] + 1e-5])
    a = view.box[i]
    boxes = view.box[lo:hi]
    overlap = np.maximum(0, np.minimum(a[2:], boxes[:, 2:]) - np.maximum(a[:2], boxes[:, :2])).prod(axis=1)
    valid = (view.frame[lo:hi] == view.frame[i]) & (overlap >= 0.15 * max(1.0, np.prod(a[2:] - a[:2])))
    return set(map(int, view.ids[lo:hi][valid])) - {int(view.ids[i])}


def _border(view, i, j):
    w, h = view.v.frame_width, view.v.frame_height
    box = view.box[[i, j]]
    if w and (max(box[:, 0]) <= 4 or min(box[:, 2]) >= w - 4):
        return 'side'
    if h and min(box[:, 3]) >= h - 4:
        return 'bottom'
    return None


def _isolated(view, i, j):
    lo, hi = np.searchsorted(view.ts, [view.ts[i] - 0.24, view.ts[j] + 0.24])
    other = ~np.isin(view.ids[lo:hi], view.ids[[i, j]])
    d = np.linalg.norm(view.xy[lo:hi][other, None] - view.xy[[i, j]], axis=2)
    return not (d < 1.5).any()


def _anchor_step(view, z, y):
    # For visual aliases only. Reject an unbounded or implausible gap.
    choices = []
    for i in z[:-16:-1]:
        for j in y[:15]:
            step = view.step(i, j)
            if step and step[2] <= 0.8:
                choices.append((step[0], step[2], int(view.frame[i]), int(view.frame[j]), step))
    if choices:
        _, _, a, b, step = min(choices)
        return dict(frames=[a, b], step=step)
    return None


def _exiting_cover(view, j, cover):
    """The same nearby path must survive the pan and still touch the exit."""
    for track in sorted(cover):
        path = view.seq[track]
        n = np.searchsorted(view.frame[path], view.frame[j])
        if n == len(path) or view.frame[path[n]] != view.frame[j]:
            continue
        k = path[n]
        if (
            np.linalg.norm(view.xy[k] - view.xy[j]) <= 1.2
            and (np.minimum(view.box[k, 2:], view.box[j, 2:]) > np.maximum(view.box[k, :2], view.box[j, :2])).all()
        ):
            return track
    return None


@dataclass(frozen=True)
class _Label:
    team: str | None
    role: str


def _gallery(view, inferred):
    """Exclude the paths being compared and never feed corrections back."""
    sources = {}
    labels = {}
    paths = {}
    w, h = view.v.frame_width, view.v.frame_height
    box = view.box
    full = (box[:, 0] > 4) & (box[:, 1] > 4)
    if w:
        full &= box[:, 2] < w - 4
    if h:
        full &= box[:, 3] < h - 4
    for tid, z in view.seq.items():
        sources[tid] = set(view.raw[z])
        if tid in inferred:
            continue
        samples = z[full[z] & view.clean[z]]
        if len(samples) >= 20:
            paths[tid] = samples
            labels[tid] = _Label(view.team[z[0]], view.role[z[0]])
    gallery = LabelEvidence(view, paths, sources, labels, view.v, set())
    colors = np.asarray([np.median(view.kit[paths[k]], axis=0) for k, _ in gallery.references])
    return gallery, colors


def _kit_votes(gallery, colors, profile, excluded):
    used = set(excluded)
    votes = Counter()
    if profile is not None and len(colors):
        scores = np.linalg.norm(colors - profile, axis=-1).mean(axis=(1, 2))
        for index in np.argsort(scores, kind='stable'):
            tid, label = gallery.references[index]
            if scores[index] > 22 or not used.isdisjoint(gallery.sources[tid]):
                continue
            votes[label] += 1
            used.update(gallery.sources[tid])
            if votes.total() >= 9:
                break
    return dict(votes)


def _keeper_anchor(e, view, paths, bank, profiles):
    """Distinguish a stable defending position from a field player near goal."""
    k = e['roles'].index('goalkeeper')
    x = view.xy[paths[k], 0]
    depth = np.minimum(x, view.v.length_m - x)
    if np.isfinite(depth).sum() < 20:
        return None
    if np.nanpercentile(depth, 90) <= GOAL_ZONE_M:
        return k
    # A sustained excursion alone could be a flying keeper. Require two
    # independent kit profiles matching the field team before changing role.
    gallery, colors = bank
    excluded = gallery.sources[e['source']] | gallery.sources[e['target']]
    votes = [_kit_votes(gallery, colors, a, excluded) for a in profiles]
    e['kit_votes'] = votes
    if all(v.get(e['teams'][1 - k], 0) >= 7 for v in votes):
        return 1 - k
    return None


def _player_anchor(e, bank, vectors, profiles, why):
    gallery, colors = bank
    teams = e['teams']
    fallback = max(
        range(2), key=lambda n: (e['roles'][n] == 'player' and teams[n] is not None, e['samples'][n], e['duration'][n])
    )
    partial = why == 'partial_profile'
    if not partial and (set(teams) != set(TEAMS) or e['roles'] != ['player', 'player']):
        return fallback
    excluded = gallery.sources[e['source']] | gallery.sources[e['target']]
    votes = [dict(gallery.votes(v, excluded)) if v is not None else {} for v in vectors]
    e['team_votes'] = votes
    if partial:
        # A long track may already contain an internal switch. Do not extend
        # it when both local descriptors strongly contradict its team.
        if any(t != teams[fallback] and all(v.get(t, 0) >= 7 for v in votes) for t in TEAMS):
            return None
        return fallback
    winners = set()
    for v in votes:
        for team in TEAMS:
            if v.get(team, 0) >= max(4, 0.75 * sum(v.values())):
                winners.add(team)
    if len(winners) == 1:
        return teams.index(winners.pop())
    if len(winners) > 1:
        # A completely truncated middle path can resemble a different kit.
        # The exception is atomic: it requires two agreeing outer anchors.
        if why in ('bottom_crop', 'bottom_exit'):
            k = int(why == 'bottom_exit')
            if votes[k].get(teams[k], 0) >= 7:
                e['requires_pair'] = True
                return k
        return None
    if why == 'clean_consensus':
        colors_vote = [_kit_votes(gallery, colors, a, excluded) for a in profiles]
        e['kit_votes'] = colors_vote
        unanimous = {
            t for v in colors_vote for t in TEAMS if v.get(t, 0) >= 7 and sum(v.get(c, 0) for c in TEAMS if c != t) == 0
        }
        if len(unanimous) == 1:
            return teams.index(unanimous.pop())
    return fallback


def _evidence(e):
    dt = e['gap_s']
    head = e['head_shift']
    n = len(e['witnesses'])
    sim = e['profile_cosine'] or 0
    kit = sum(e['profile_kit'] or [np.inf])
    shared = bool(e['cover'])
    clean = min(e['samples'])
    short = min(e['length'])
    distance = e['distance_m']
    error = e['error_m']
    if 'referee' in e['roles']:
        if not shared or e['border'] or head > 0.45 or dt > 0.5:
            return None
        if e['same_raw'] and n >= 3 and e['height_ratio'] >= 1.5 and clean >= 6 and sim >= 0.65:
            return 'covered_touchline'
        if (n >= 2 and kit <= 30 and sim >= 0.7 and clean >= 4) or (
            n and sim >= 0.78 and clean >= 15 and distance is not None and distance < 1
        ):
            return 'covered_touchline'
        return None
    if 'goalkeeper' in e['roles']:
        k = e['roles'].index('goalkeeper')
        if (
            shared
            and e['step']
            and e['duration'][k] >= GOALKEEPER_MIN_S
            and e['duration'][1 - k] < GOALKEEPER_MIN_S
            and e['goal_depth'] <= 0.25
            and head <= 0.55
            and distance <= 2.6
            and clean >= 10
            and kit <= 40
            and sim >= 0.7
            and (e['cosine'] or 0) >= 0.8
        ):
            return 'keeper_return'
        return None
    if e['same_raw'] and n >= 3 and head <= 0.35 and dt <= 0.2 and clean >= 6 and sim >= 0.78 and kit <= 50:
        return 'source_consensus'
    if not e['step'] or error is None:
        return None
    if e['border']:
        # A partial box at the edge often contains more court than shirt.
        if (
            e['border'] == 'side'
            and e['isolated']
            and kit <= 95
            and clean >= 8
            and short <= 35
            and head <= 0.9
            and distance <= 3.7
            and dt >= 0.3
            and (sim >= 0.75 or sim >= 0.60 and distance < 1.2 and error < 1)
        ):
            return 'lateral_crop'
        if (
            e['border'] == 'bottom'
            and short <= 35
            and distance < 2
            and error < 1
            and clean >= 8
            and (e['same_raw'] and n >= 3 and sim >= 0.68 or sim >= 0.8 and e['isolated'])
        ):
            return 'bottom_crop'
        if (
            e['border'] == 'bottom'
            and e['length'][0] <= 25
            and distance < 2
            and error < 1
            and clean >= 8
            and sim >= 0.70
            and e['height_ratio'] >= 2
            and head <= 4
            and e['duration'][1] >= 3
        ):
            return 'bottom_exit'
        return None
    if not shared:
        if (
            e['roles'][0] == 'unknown'
            and e['exiting_cover'] is not None
            and e['samples'][0] == 0
            and e['samples'][1] >= 20
            and e['length'][0] <= 25
            and e['duration'][1] >= 2
            and e['scene_support'] >= 6
            and n == 0
            and head <= 2.5
            and e['height_ratio'] <= 1.25
            and distance < 1.6
            and error <= 0.65
        ):
            return 'occluder_exit'
        return None
    if (
        e['provisional']
        and n >= 2
        and sim >= 0.70
        and kit <= 35
        and clean >= 8
        and head <= 1.35
        and e['step'][2] < 0.65
    ):
        return 'recovered_profile'
    if 'unknown' in e['roles']:
        if e['scene_support'] < 4 or max(e['samples']) < 12:
            return None
        if (
            clean >= 2
            and dt <= 0.75
            and sim >= 0.70
            and kit <= 55
            and distance < 2.5
            and error < 2.5
            and e['height_ratio'] <= 2.2
        ):
            return 'partial_profile'
        if n >= 2 and head <= 0.4 and distance <= 1.6 and kit <= 40:
            return 'tracked_occlusion'
        if (
            10 <= short <= 30
            and 0.25 <= dt <= 0.51
            and head <= 1.35
            and distance < 2
            and error <= 2.1
            and n == 0
            and clean == 0
        ):
            return 'shared_cover'
        return None
    if (
        dt <= 0.55
        and clean >= 3
        and kit < 35
        and distance < 1.2
        and error < 1.4
        and (sim >= 0.8 or (e['profile_cosine'] is None and head < 0.25))
    ):
        return 'clean_consensus'
    return None


def _candidate(view, z, y, provisional, gallery):
    i, j = z[-1], y[0]
    t = view.ts
    if view.frame[i] >= view.frame[j] or not 0.05 <= t[j] - t[i] <= min(1.00001, view.v.max_gap_s):
        return
    duration = [float(t[q[-1]] - t[q[0]]) for q in (z, y)]
    if min(len(z), len(y)) < 6 or min(duration) < 0.235:
        return
    roles = view.role[[i, j]].tolist()
    teams = view.team[[i, j]].tolist()
    if 'player' not in roles or not any(
        team is not None and role == 'player' for role, team in zip(roles, teams, strict=True)
    ):
        return
    if roles[0] == roles[1] and teams[0] == teams[1] and not provisional:
        return
    e = _record(view, z, y)
    e.update(action='join', roles=roles, teams=teams, provisional=provisional, duration=duration)
    if view.v.bench is not None:
        lo, hi, side = view.v.bench
        if any(lo <= x <= hi and abs(yy - side) <= 1.2 for x, yy in view.xy[[i, j]]):
            return dict(e, reason='bench')
    if not e['step'] and 'referee' not in roles and not e['same_raw']:
        return dict(e, reason='geometry')
    if not e['scene_support'] or view.split[j] not in (None, 'jump', 'appearance', 'path_speed', 'loss'):
        return dict(e, reason='boundary')
    head, scale, _ = _shape(view, i, j)
    border = _border(view, i, j)
    distance = float(np.linalg.norm(view.xy[i] - view.xy[j]))
    left, a, x = _profile(view, z[::-1])
    right, b, yvec = _profile(view, y)
    sim = None if x is None or yvec is None else round(float(x @ yvec), 3)
    kit = (
        None
        if a is None or b is None
        else np.round(np.linalg.norm(a - b, axis=2).mean(axis=1).astype(float), 2).tolist()
    )
    cover = _cover(view, i)
    e.update(
        samples=[left, right],
        profile_kit=kit,
        profile_cosine=sim,
        head_shift=head,
        height_ratio=scale,
        distance_m=distance if np.isfinite(distance) else None,
        border=border,
        isolated=bool(border and _isolated(view, i, j)),
        cover=sorted(cover & _cover(view, j)),
        exiting_cover=_exiting_cover(view, j, cover),
    )
    if 'goalkeeper' in roles and e['step']:
        xx = view.xy[[i, j], 0] / view.v.length_m
        e['goal_depth'] = float(min(max(xx), 1 - min(xx)))
    why = _evidence(e)
    if not why:
        return dict(e, reason='unresolved_label')
    if 'goalkeeper' in roles:
        k = _keeper_anchor(e, view, (z, y), gallery, (a, b))
        if k is None:
            return dict(e, reason='uncertain_keeper')
        if roles[k] == 'player':
            why = 'field_kit'
    else:
        k = _player_anchor(e, gallery, (x, yvec), (a, b), why)
        if k is None:
            return dict(e, reason='opposing_votes')
    if teams[k] is None:
        return dict(e, reason='missing_anchor')
    e.update(evidence=why, role=roles[k], team=teams[k], anchor=int(view.ids[(i, j)[k]]))
    step = e['step']
    if not step:
        anchor = _anchor_step(view, z, y)
        if not anchor:
            return dict(e, reason='no_physical_anchor')
        e.update(action='visual', bracket=anchor)
        step = anchor['step']
    limit = POSITION_TOLERANCE_M + e['gap_s'] * view.v.max_physical_speed
    e['components'] = dict(
        distance=0.20 * step[2],
        prediction=0.15 * min(1.0, e['error_m'] / limit) if e['error_m'] is not None else 0.15,
        reid=0.25 * min(1.0, (1 - sim) / 0.4) if sim is not None else 0.2,
        kit=0.1 * min(1.0, sum(kit) / 65) if kit is not None else 0.08,
        gap=0.1 * e['gap_s'],
        disagreement=0.2 * (1 - len(e['witnesses']) / len(view.w)),
    )
    e['cost'] = sum(e['components'].values())
    if not np.isfinite(e['cost']) or e['cost'] >= UNMATCHED:
        e['reason'] = 'cost'
    return e


def _apply(view, rows, candidates):
    nodes = [_Node(k) for k in sorted(view.seq)]
    order = {n.track_id: i for i, n in enumerate(nodes)}
    graph = {(order[a], order[b]): e for (a, b), e in candidates.items()}
    links = assign_candidates(nodes, graph, UNMATCHED, 0.1)
    incoming = {b for b, _ in links.values()}
    mapping = {}
    teams = {}
    roles = {}
    for root in sorted(links.keys() - incoming):
        path = [root]
        edges = []
        owner = {root: root}
        while path[-1] in links:
            a = path[-1]
            b = links[a][0]
            e = candidates[a, b]
            path.append(b)
            edges.append(e)
            owner[b] = b if e['action'] == 'visual' else owner[a]
        ix = np.concatenate([view.seq[k] for k in path])
        raw = view.raw[ix]
        runs = raw[np.r_[True, raw[1:] != raw[:-1]]]
        team = edges[0]['team']
        role = edges[0]['role']
        reason = None
        if any(
            e.get('requires_pair')
            and e['evidence'] == 'bottom_crop'
            and (n + 1 == len(edges) or edges[n + 1]['evidence'] != 'bottom_exit')
            for n, e in enumerate(edges)
        ):
            reason = 'missing_bracket'
        elif any(
            e['evidence'] == 'bottom_exit'
            and (
                n == 0
                or edges[n - 1]['evidence'] != 'bottom_crop'
                or not edges[n - 1]['same_raw']
                or edges[n - 1]['teams'][0] != e['teams'][1]
            )
            for n, e in enumerate(edges)
        ):
            reason = 'missing_bracket'
        elif any(e['team'] != team or e['role'] != role for e in edges):
            reason = 'chain_labels'
        elif len(np.unique(runs)) != len(runs):
            reason = 'repeated_source'
        elif (np.diff(view.frame[ix]) <= 0).any() or (np.diff(view.ts[ix]) <= 0).any():
            reason = 'overlap'
        elif not _valid(
            rows[ix].with_columns(track_id=pl.col('track_id').replace(owner), team=pl.lit(team), role=pl.lit(role)),
            view.v,
        ):
            reason = 'path_rejected'
        if reason:
            for e in edges:
                e.update(reason=reason)
            continue
        for e in edges:
            current = owner[e['target']]
            e['result'] = [current]
            if e['action'] == 'visual':
                e.update(identity_link=[root, current], motion_break=True, result=[root, current])
        mapping.update(owner)
        teams.update(dict.fromkeys(path, team))
        roles.update(dict.fromkeys(path, role))
    if not mapping:
        return rows
    tid = pl.col('track_id')
    return rows.with_columns(
        track_id=tid.replace(mapping),
        team=tid.replace_strict(teams, default=pl.col('team')),
        role=tid.replace_strict(roles, default=pl.col('role')),
    )


def recover_labels(rows, venue, features, witnesses, kit, boundaries, continuity):
    """Recheck only automatic paths left after the earlier repairs."""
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
    view = _View(
        rows,
        xy,
        replace(features, index=features.index[order]),
        {k: w[order] for k, w in witnesses.items()},
        kit[order],
        venue,
        None,
    )
    aliases = local_identities(boundaries + continuity)
    reserved = set(aliases) | set(aliases.values())
    inferred = set()
    for e in continuity:
        if e['reason'] == 'accepted':
            if e['action'] == 'split':
                reserved.update(e['result'])
            elif e.get('infer'):
                inferred.update(e['result'])
    gallery = _gallery(view, inferred | reserved)
    starts = np.array(sorted(z[0] for k, z in view.seq.items() if k not in reserved), dtype=int)
    t = view.ts
    times = t[starts]
    candidates = {}
    journal = []
    for a, z in view.seq.items():
        if a in reserved:
            continue
        lo, hi = np.searchsorted(times, [t[z[-1]] + 0.05, t[z[-1]] + 1.00001])
        for j in starts[lo:hi]:
            b = int(view.ids[j])
            e = _candidate(view, z, view.seq[b], a in inferred or b in inferred, gallery)
            if e is not None:
                journal.append(e)
                if 'reason' not in e:
                    candidates[a, b] = e
    return _apply(view, rows, candidates), journal
