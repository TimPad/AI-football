"""V50. Verify both owners after a keeper contact, then finish supported roles.

Use the frozen V49 evidence. A label change alone is never permission to
move an ID. A successful handoff needs two complete paths, one terminating
field track, and a duplicate explicitly isolated from both paths.
"""

from collections import Counter, defaultdict

import numpy as np
import polars as pl

from aifootball.perception.keeper_repair import _Court, _coverage
from aifootball.perception.switch_repair import _materialize
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps


def _same(v, z, role, team):
    return len(z) > 0 and np.all(v.role[z] == role) and all(t == team for t in v.team[z])


def _link(v, left, right, owner):
    i, j = left[-1], right[0]
    edge = v.step(i, j)
    if edge is None or not v.camera.continuous(v.frame[[i, j]], v.ts[[i, j]], edge, False):
        return None
    return dict(owner=owner, **edge)


def _paths(v, claims, event):
    """Check that the two boxes at the cut really belong to the same player."""
    keeper, player, *returns = event['tracks']
    team = event['team']
    z, field = v.seq[keeper], v.seq[player]
    cut = np.searchsorted(v.frame[z], event['cut_frame'])
    if cut < 1 or cut + 2 >= len(z) or v.frame[z[cut]] != event['cut_frame']:
        return None
    head, duplicate, tail = z[:cut], z[cut : cut + 2], z[cut + 2 :]
    parts = [v.seq[t] for t in returns]
    if (
        not _same(v, head, 'goalkeeper', team)
        or not _same(v, field, 'player', team)
        or not _same(v, duplicate, 'unknown', None)
        or not _same(v, tail, 'player', team)
        or any(not _same(v, part, 'goalkeeper', team) for part in parts)
        or not np.array_equal(v.frame[duplicate], v.frame[field[-2:]])
        or not np.array_equal(v.ts[duplicate], v.ts[field[-2:]])
        or np.any(v.raw[duplicate] != v.raw[tail[0]])
    ):
        return None
    overlap = _coverage(v.box[duplicate], v.box[field[-2:]])
    offsets = np.linalg.norm(v.xy[duplicate] - v.xy[field[-2:]], axis=1)
    # Containment alone would accept a narrow sliver inside a full player.
    sizes = v.box[[duplicate, field[-2:]], 2:] - v.box[[duplicate, field[-2:]], :2]
    comparable = np.all(sizes.min(axis=0) > 0.5 * sizes.max(axis=0))
    if not (comparable and np.all(overlap > 0.9) and np.all(offsets < 0.35)):
        event['reason'] = 'ambiguous_duplicate'
        return None
    event.update(overlap=overlap.tolist(), offset_m=offsets.tolist())
    # V49 used appearance and the keeper's earlier position. Confirm the
    # replacement series with clean kit samples from each side of the cut.
    ref = head[v.clean[head] & (v.ts[head[-1]] - v.ts[head] <= 2.5)]
    if len(ref) < 12:
        return None
    kit = np.median(v.kit[ref], axis=0)
    event['returns'] = []
    for claim, part in zip(claims, parts, strict=True):
        clean = part[v.clean[part]]
        if len(clean) < 4 or len(part) != claim['observations']:
            return None
        error = np.linalg.norm(np.median(v.kit[clean], axis=0) - kit, axis=2).mean(axis=1)
        if not np.all(error <= 15):
            event['reason'] = 'kit_conflict'
            return None
        event['returns'].append(
            dict(
                track_id=claim['track_id'],
                clean=len(clean),
                kit_error=error.tolist(),
                cosine=claim['evidence']['prior_cosine'],
            )
        )
    # A returned keeper cannot have an intervening third owner.
    route = [head, *parts]
    for a, b in zip(route[:-1], parts, strict=True):
        between = slice(a[-1] + 1, b[0])
        if np.any((v.role[between] == 'goalkeeper') & (v.team[between] == team)):
            event['reason'] = 'occupied'
            return None
    edges = [_link(v, a, b, keeper) for a, b in zip(route[:-1], parts, strict=True)]
    edges.append(_link(v, field, tail, player))
    if any(e is None for e in edges):
        event['reason'] = 'unreachable'
        return None
    event['edges'] = edges
    paths = {keeper: np.concatenate(route), player: np.r_[field, tail]}
    if any(np.any(np.diff(v.frame[q]) <= 0) or np.any(np.diff(v.ts[q]) <= 0) for q in paths.values()):
        event['reason'] = 'overlap'
        return None
    trial = pl.concat([v.rows[q].with_columns(track_id=pl.lit(t, dtype=pl.Int32)) for t, q in paths.items()])
    audit = audit_steps(project_tracks(trial, v.v, exclusive_keepers=True), v.v.max_physical_speed)
    if audit.invalid or audit.jumps:
        event['reason'] = 'projection'
        return None
    event['peak_step_m_s'] = audit.peak
    return paths, duplicate


def _repair(v, context, journal):
    groups = defaultdict(list)
    for e in context:
        if e['reason'] == 'contact_return' and e['changed']:
            s = e['evidence']
            groups[s['previous'], s['field_track'], s['cut_frame'], e['team']].append(e)
    plans = []
    counts = Counter()
    for (keeper, player, cut, team), claims in sorted(groups.items()):
        tracks = [keeper, player, *sorted(e['track_id'] for e in claims)]
        event = dict(
            mode='handoff', reason='inconsistent', tracks=tracks, team=team, cut_frame=cut, ignored=[], edges=[]
        )
        journal.append(event)
        if (
            len(claims) < 2
            or team not in ('A', 'B')
            or len(set(tracks)) != len(tracks)
            or not set(tracks).issubset(v.seq)
            or not set(tracks).isdisjoint(v.reserved)
        ):
            continue
        claims.sort(key=lambda e: v.ts[v.seq[e['track_id']][0]])
        event['tracks'][2:] = [e['track_id'] for e in claims]
        if plan := _paths(v, claims, event):
            plans.append((event, *plan))
            counts.update(tracks)
    if not plans:
        return v.rows
    ids = v.ids.copy()
    fresh = int(max(ids.max(), v.raw.max(), v.frag.max())) + 1
    touched = set()
    paths = {}
    for event, owners, duplicate in plans:
        if any(counts[t] > 1 for t in event['tracks']):
            event['reason'] = 'ambiguous'
            continue
        for tid, z in owners.items():
            ids[z] = tid
        paths.update(owners)
        touched.update(event['tracks'])
        ids[duplicate] = fresh
        event.update(reason='accepted', ignored=[[fresh, int(v.frame[i])] for i in duplicate])
        fresh += 1
    return _materialize(v, v.rows, paths, ids, touched)


def _support(v, anchor, after, terminal, event):
    """A cropped lower box can shift the feet. Check the upper box in a
    stabilized camera frame without adding a single occluded crop to ReID.
    """
    z = np.r_[anchor, after]
    span = v.ts[z] - v.ts[anchor]
    pair = z[[0, -1]]
    if np.any(np.diff(span) <= 0) or span[-1] > 0.5 or not v.inside[z].all():
        return 'unobserved'
    if not v.camera.continuous(v.frame[pair], v.ts[pair], event, False):
        # A detector can miss the whole scene during a pan. Only accept
        # such a gap when the camera recovers as the player exits the view.
        at_edge = min(v.box[z[-1], 0], v.v.frame_width - v.box[z[-1], 2]) < 0.02 * v.v.frame_width
        empty = np.searchsorted(v.frame, v.frame[anchor], side='right') == np.searchsorted(v.frame, v.frame[after[0]])
        if not (terminal and at_edge and empty and v.camera.continuous(v.frame[pair], v.ts[pair], event, True)):
            return 'camera'
    heads = v.camera.heads(v.frame[z], v.box[z])
    if heads is None:
        return 'camera'
    heights = v.box[z, 3] - v.box[z, 1]
    if not np.isfinite(heights).all() or np.any(heights <= 0):
        return 'box'
    shift = np.abs(heads[1:] - heads[0]) / heights[0]
    ratio = heights[1:] / heights[0]
    distance = np.linalg.norm(v.xy[after] - v.xy[anchor], axis=1)
    if not np.isfinite(distance).all():
        return 'geometry'
    event.update(head_shift=shift.tolist(), distance_m=distance.tolist())
    take = []
    limit = 'complete'
    for k, i in enumerate(after):
        lo, hi = (np.searchsorted(v.frame, v.frame[i]), np.searchsorted(v.frame, v.frame[i], side='right'))
        others = np.arange(lo, hi)
        others = others[others != i]
        if np.any((v.role[others] == 'goalkeeper') & (v.team[others] == event['team'])):
            limit = 'occupied'
            break
        if np.any(_coverage(v.box[i : i + 1], v.box[others]) >= 0.6):
            limit = 'foreground'
            break
        if not 0.72 <= ratio[k] <= 1.3 or shift[k, 1] > 0.2 or shift[k, 0] > (0.6 if terminal else 0.1):
            limit = 'box'
            break
        if distance[k] > min(2.0, v.v.max_physical_speed * span[k + 1] + POSITION_TOLERANCE_M):
            limit = 'geometry'
            break
        take.append(i)
    # Never skip a failed frame or resume on the other side of a gap.
    if not take or (terminal and len(take) != len(after)):
        return limit
    event.update(rows=np.array(take), stop=limit, last=int(v.frame[take[-1]]), observations=len(take))
    return 'accepted'


def _following_role(v, source, clean, team):
    """The same raw detector can continue across a split caused by the
    bottom of a cropped box. Require independent appearance on both sides.
    Never join the paths or propagate this decision to another fragment.
    """
    end = source[-1]
    matches = [
        z
        for t, z in v.seq.items()
        if t not in v.reserved and v.raw[z[0]] == v.raw[end] and 0 < v.ts[z[0]] - v.ts[end] <= 0.08
    ]
    if len(matches) != 1:
        return None
    z = matches[0]
    if (
        not 3 <= len(z) <= 10
        or not _same(v, z, 'unknown', None)
        or np.any(v.raw[z] != v.raw[end])
        or not v.inside[z].all()
        or v.ts[z[-1]] - v.ts[end] > 0.45
        or v.rows['split_reason'][int(z[0])] != 'jump'
    ):
        return None
    if np.isin(v.frame[z], v.frame[(v.team == team) & (v.role == 'goalkeeper')]).any():
        return None
    event = dict(
        mode='same_raw_role',
        track_id=int(v.ids[z[0]]),
        source=int(v.ids[end]),
        team=team,
        first=int(v.frame[z[0]]),
        last=int(v.frame[z[-1]]),
        observations=len(z),
    )
    pair = [end, z[-1]]
    if not v.camera.continuous(v.frame[pair], v.ts[pair], event, False):
        return None
    h = v.camera.heads(v.frame[[end, z[0]]], v.box[[end, z[0]]])
    if h is None or np.linalg.norm(h[0] - h[1]) > 0.35 * (v.box[end, 3] - v.box[end, 1]):
        return None
    for i in z:
        a = np.searchsorted(v.frame, v.frame[i])
        b = np.searchsorted(v.frame, v.frame[i], side='right')
        others = np.arange(a, b)
        if np.any(_coverage(v.box[i : i + 1], v.box[others[others != i]]) >= 0.6):
            return None
    active = z[v.clean[z]]
    if len(active) < 3:
        return None
    _, a = v.features.take(clean)
    _, b = v.features.take(active)
    if len(a) < 3 or len(b) < 2:
        return None
    mean = a.mean(axis=0)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    cosine = float(np.min(b @ (mean / norm)))
    shirt = np.median(v.kit[clean, 0], axis=0) - np.median(v.kit[active, 0], axis=0)
    error = float(np.linalg.norm(shirt, axis=1).mean())
    if not (cosine >= 0.85 and error <= 10):
        return None
    event.update(reason='accepted', cosine=cosine, shirt_error=error, clean=len(active))
    return event, z


def _tails(v, context, journal):
    proposals = []
    for e in sorted(context, key=lambda a: a['track_id']):
        tid, team = e['track_id'], e['team']
        if (
            not e['changed']
            or e['reason'] not in ('distinct_kit', 'sustained_presence')
            or tid not in v.seq
            or tid in v.reserved
        ):
            continue
        z = v.seq[tid]
        keeper = (v.role[z] == 'goalkeeper') & (v.team[z] == team)
        for start in np.flatnonzero(keeper[:-1] & (v.role[z[1:]] == 'player')) + 1:
            stop = start
            while stop < len(z) and v.role[z[stop]] == 'player':
                stop += 1
            terminal = stop == len(z)
            anchor = z[start - 1]
            after = z[start:stop]
            if (
                len(after) > 12
                or np.any(v.raw[after] != v.raw[anchor])
                or v.clean[after].any()
                or (not terminal and (not keeper[stop] or v.raw[z[stop]] == v.raw[anchor]))
            ):
                continue
            prev = z[:start]
            clean = prev[
                keeper[:start] & v.clean[prev] & (v.raw[prev] == v.raw[anchor]) & (v.ts[anchor] - v.ts[prev] <= 3)
            ]
            if len(clean) < 6:
                continue
            # At a raw ID exchange only a continuous prefix can be kept.
            if not terminal and np.max(np.diff(v.ts[z[start - 1 : stop + 1]])) > 0.12:
                continue
            event = dict(
                mode='tail' if terminal else 'before_exchange',
                track_id=tid,
                team=team,
                anchor=int(v.frame[anchor]),
                first=int(v.frame[after[0]]),
                clean=len(clean),
                observations=0,
                source=e['reason'],
            )
            event['reason'] = _support(v, anchor, after, terminal, event)
            journal.append(event)
            if event['reason'] == 'accepted':
                proposals.append((event, event.pop('rows')))
                if terminal and (extra := _following_role(v, z, clean, team)):
                    journal.append(extra[0])
                    proposals.append(extra)
    slots = Counter((e['team'], v.frame[i]) for e, q in proposals for i in q)
    return proposals, slots


def repair_keeper_paths(rows, venue, features, kit, registration, motion, contacts, context):
    if (
        not context
        or rows.is_empty()
        or features is None
        or kit is None
        or registration is None
        or venue.H is None
        or not venue.frame_width
        or not venue.frame_height
    ):
        return rows, []
    rows = rows.with_row_index('_position').sort('ts', 'frame_id', 'track_id')
    v = _Court(rows, venue, features, kit, registration, motion)
    for e in contacts:
        if e['reason'] == 'accepted':
            v.reserved.update(e.get('tracks', []))
            v.reserved.update(i for i, _ in e.get('ignored', []))
            for move in e.get('moves', []):
                v.reserved.update((move['owner'], move['source']))
    journal = []
    out = _repair(v, context, journal)
    for event in journal:
        if event['reason'] == 'accepted':
            v.reserved.update(event['tracks'])
    proposals, slots = _tails(v, context, journal)
    if proposals:
        role = out['role'].to_numpy().copy()
        team = out['team'].to_numpy().copy()
        accepted = set()
        for event, q in proposals:
            if event['mode'] == 'same_raw_role' and event['source'] not in accepted:
                event.update(reason='parent_rejected', observations=0)
                continue
            if any(slots[event['team'], v.frame[i]] > 1 for i in q):
                event.update(reason='ambiguous', observations=0)
                continue
            role[q] = 'goalkeeper'
            team[q] = event['team']
            if event['mode'] == 'tail':
                accepted.add(event['track_id'])
        out = out.with_columns(
            pl.Series('role', role, dtype=pl.String), pl.Series('team', team.tolist(), dtype=pl.String)
        )
    return out.sort('_position').drop('_position'), journal
