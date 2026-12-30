"""V43. Recover short motion breaks within frozen automatic visual identities.

Only a complete chronological group can be promoted. No proposal can borrow
another person's exit, change a detection or cross an accepted shot cut.
"""

from collections import defaultdict
from itertools import pairwise

import numpy as np
import polars as pl

from aifootball.geometry.homography import apply_homography
from aifootball.geometry.polygons import points_in_polygon
from aifootball.geometry.undistort import undistort_points
from aifootball.perception.camera_motion import BOX, MATRIX
from aifootball.perception.continuity import _valid
from aifootball.state.quality import POSITION_TOLERANCE_M
from aifootball.state.smooth import MAX_GAP_S

_CONTACT = {
    'covered_head',
    'reciprocal_exit',
    'cropped_feet',
    'source_consensus',
    'covered_touchline',
    'hidden_interval',
    'stationary_exchange',
    'occluded_feet',
}


def _links(events):
    groups = defaultdict(dict)
    for event in events:
        if event['reason'] != 'accepted':
            continue
        links = [event['identity_link']] if 'identity_link' in event else event.get('identity_links', [])
        for root, child in links:
            if child in groups[root]:
                raise ValueError('Repeated motion candidate')
            groups[root][child] = event
    return groups


def remaining_aliases(mapping, journal):
    """Prune retired motion IDs, leaving earlier evidence intact."""
    result = dict(mapping)
    for event in journal:
        if event['reason'] == 'accepted':
            for child in event['tracks'][1:]:
                if result.pop(child) != event['root']:
                    raise ValueError('Visual ownership changed during motion repair')
    return result


class _Camera:
    def __init__(self, registration, venue):
        reg = registration.sort('frame_id')
        self.frames = reg['frame_id'].to_numpy()
        self.time = reg['ts'].to_numpy()
        self.status = reg['status'].to_numpy()
        self.mat = reg.select(MATRIX).to_numpy().reshape(-1, 3, 3)
        w, h = venue.frame_width, venue.frame_height
        self.width = w
        self.probes = np.array([[0.5 * w, 0.5 * h, 1], [0.3 * w, 0.75 * h, 1], [0.7 * w, 0.75 * h, 1]])

    def continuous(self, frames, times, edge, pan):
        a, b = np.searchsorted(self.frames, frames)
        if b >= len(self.frames) or a >= b or not np.array_equal(self.frames[[a, b]], frames):
            return False
        z = slice(a, b + 1)
        if not np.allclose(self.time[[a, b]], times, atol=1e-5, rtol=0) or not np.all(self.status[[a, b]] == 'ok'):
            return False
        dt = np.diff(self.time[z])
        if np.any((dt <= 0) | (dt > 0.12)) or not np.isfinite(dt).all():
            return False
        weak = self.status[z] == 'weak'
        if not np.all((self.status[z] == 'ok') | weak) or (weak.any() and not pan):
            return False
        # A smooth pan can lose absolute registration. Require intermediate
        # camera motion and a weak interval bounded by registered endpoints.
        pts = self.mat[z] @ self.probes.T
        if not np.isfinite(pts).all() or (np.abs(pts[:, 2]) < 1e-8).any():
            return False
        jumps = np.linalg.norm(np.diff(pts[:, :2] / pts[:, 2:], axis=0), axis=1) / self.width
        edge.update(weak=int(weak.sum()), camera_step=round(float(jumps.max()), 6))
        if jumps.max() > 0.08:
            return False
        if pan:
            center = jumps[:, 0]
            return weak.sum() >= 4 and center.sum() > 0.01 and center.max() <= 0.4 * center.sum()
        return True

    def heads(self, frames, box):
        indices = np.searchsorted(self.frames, frames)
        if np.any(indices >= len(self.frames)) or not np.array_equal(self.frames[indices], frames):
            return None
        points = np.c_[box[:, [0, 2]].mean(axis=1), box[:, 1], np.ones(len(box))]
        loc = np.einsum('ijk,ik->ij', self.mat[indices], points)
        if not np.isfinite(loc).all() or (np.abs(loc[:, 2]) < 1e-8).any():
            return None
        return loc[:, :2] / loc[:, 2:]


def _meters(venue, points):
    return apply_homography(venue.H, undistort_points(points, venue.calib))


def _at_bench(venue, xy):
    if venue.bench is None:
        return False
    lo, hi, y = venue.bench
    return bool(((xy[:, 0] >= lo) & (xy[:, 0] <= hi) & (abs(xy[:, 1] - y) <= 1.2)).any())


class _Group:
    def __init__(self, rows, venue, camera):
        self.rows = rows
        self.v = venue
        self.camera = camera
        self.ts = rows['ts'].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.ids = rows['track_id'].to_numpy()
        self.inside = rows['in_pitch'].to_numpy()
        self.box = rows.select(BOX).to_numpy()
        self.height = self.box[:, 3] - self.box[:, 1]
        self.foot = rows.select('foot_x', 'foot_y').to_numpy()
        self.xy = _meters(venue, self.foot)
        self.max_gap = min(venue.max_gap_s, MAX_GAP_S)
        self.parts = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(self.ids)) + 1)

    def plausible(self, xy, i, j):
        dt = self.ts[j] - self.ts[i]
        distance = np.linalg.norm(xy[j] - xy[i])
        return 0 < dt <= self.max_gap and distance <= self.v.max_physical_speed * dt + POSITION_TOLERANCE_M

    def inspect(self, root, events, entry):
        parts = self.parts
        keys = [int(self.ids[q[0]]) for q in parts]
        entry['tracks'] = keys
        if (
            len(parts) != len(events) + 1
            or keys[0] != root
            or set(keys[1:]) != events.keys()
            or np.any(np.diff(self.frame) <= 0)
            or np.any(np.diff(self.ts) <= 0)
            or not np.isfinite(self.ts).all()
        ):
            return 'overlap'
        known = set(self.rows['team']) - {None}
        roles = set(self.rows['role']) - {'unknown'}
        if len(known) != 1 or len(roles) != 1 or not roles <= {'player', 'goalkeeper'}:
            return 'label_conflict'
        team, role = known.pop(), roles.pop()
        entry.update(team=team, role=role)
        if not np.isfinite(self.xy).all() or not (self.height > 0).all():
            return 'geometry'
        for left, right in pairwise(parts):
            i, j = left[-1], right[0]
            event = events[self.ids[j]]
            kind = event.get('evidence', event.get('kind'))
            edge = dict(
                source=int(self.ids[i]),
                target=int(self.ids[j]),
                evidence=kind,
                frames=self.frame[[i, j]].tolist(),
                gap_s=float(self.ts[j] - self.ts[i]),
            )
            entry['edges'].append(edge)
            if kind in ('shot_change', 'edit_gallery'):
                return 'edit'
            pan = kind == 'scene_change'
            if not pan and kind not in _CONTACT:
                return 'unsupported'
            if not pan and kind != 'stationary_exchange' and event.get('scene_support', 0) < 3:
                return 'scene_turnover'
            if event.get('team', team) != team or event.get('role', role) != role:
                return 'label_conflict'
            if any(self.rows['team'][int(k)] is None or self.rows['role'][int(k)] == 'unknown' for k in (i, j)):
                if (
                    event.get('team') != team
                    or event.get('role') != role
                    or kind not in ('covered_head', 'reciprocal_exit')
                ):
                    return 'unknown'
            if edge['gap_s'] > self.max_gap:
                return 'time'
            a, b = left[self.inside[left]], right[self.inside[right]]
            if not len(a) or not len(b):
                return 'outside'
            u, v = a[-1], b[0]
            if not self.camera.continuous(self.frame[[u, v]], self.ts[[u, v]], edge, pan):
                return 'registration'
            if self.ts[v] - self.ts[u] > self.max_gap or _at_bench(self.v, self.xy[[u, v, i, j]]):
                return 'bench_or_gap'
            if (
                not (self.xy[[u, v]] >= -0.5).all()
                or not (self.xy[[u, v]] <= [self.v.length_m + 0.5, self.v.width_m + 0.5]).all()
            ):
                return 'outside'
            edge.update(
                measured_frames=self.frame[[u, v]].tolist(), before_m=float(np.linalg.norm(self.xy[u] - self.xy[v]))
            )
            if not self.plausible(self.xy, u, v):
                if pan or (i, j) != (u, v):
                    return 'speed'
                edge['truncated'] = True
        return None

    def _transport(self, left, right, heads):
        # Transfer a robust head-to-floor offset in registered pixels.
        # The observed head carries the player's displacement through the crop.
        a, b = left[::-1], right
        if self.height[a[0]] < self.height[b[0]]:
            a, b = b, a
        anchor = a[:7]
        anchor = anchor[self.inside[anchor] & (abs(self.ts[anchor] - self.ts[a[0]]) <= 0.32)]
        if len(anchor) < 3 or self.box[b[0], 1] <= 1:
            return None
        offset = np.median(self.foot[anchor] - heads[anchor], axis=0)
        ref = np.median(self.height[anchor])
        if self.height[b[0]] > 0.87 * ref or ref <= 0:
            return None
        age = np.abs(self.ts[b] - self.ts[b[0]])
        # Stop at the first return to full height. Fade the correction on
        # prolonged crops rather than creating a second jump at its end.
        end = np.flatnonzero((self.height[b] >= 0.92 * ref) | (age > 0.85) | (np.diff(age, prepend=0) > 0.16))
        use = b[: end[0]] if len(end) else b
        use = use[self.inside[use]]
        if not len(use):
            return None
        alpha = (
            np.ones(len(use)) if age[-1] <= 0.9 else np.clip((0.85 - np.abs(self.ts[use] - self.ts[b[0]])) / 0.45, 0, 1)
        )
        estimate = heads[use] + offset
        return use, self.foot[use] + alpha[:, None] * (estimate - self.foot[use])

    def _bracket(self, left, right):
        # A combined box can also be too tall. Re-anchor a short unstable
        # interval on sustained detections on either side of the contact.
        options = []
        for i in left[-12:]:
            for j in right[:12]:
                elapsed = self.ts[j] - self.ts[i]
                if elapsed > min(0.55, self.max_gap) or not self.inside[i : j + 1].all():
                    continue
                d = float(np.linalg.norm(self.xy[j] - self.xy[i]))
                if d > self.v.max_physical_speed * elapsed:
                    continue
                ratio = abs(np.log(self.height[i] / self.height[j]))
                if ratio > 0.23:
                    continue
                options.append((d + 0.9 * ratio + elapsed, i, j))
        if not options:
            return None
        _, i, j = min(options)
        use = np.arange(i + 1, j)
        w = (self.ts[use] - self.ts[i]) / (self.ts[j] - self.ts[i])
        return use, self.foot[i] + w[:, None] * (self.foot[j] - self.foot[i])

    def estimate(self, entry):
        edges = entry['edges']
        if not any(edge.get('truncated') for edge in edges):
            return self.foot, 'measured'
        heads = self.camera.heads(self.frame, self.box)
        if heads is None:
            return None, 'registration'
        if len(edges) == 2 and all(e['evidence'] in ('hidden_interval', 'stationary_exchange') for e in edges):
            left, middle, right = self.parts
            i, j = left[-1], right[0]
            if not self.plausible(self.xy, i, j) or not self.inside[[i, j]].all():
                return None, 'outer_step'
            middle = middle[self.inside[middle]]
            w = (self.ts[middle] - self.ts[i]) / (self.ts[j] - self.ts[i])
            feet = self.foot.copy()
            feet[middle] = (
                heads[middle] + (1 - w[:, None]) * (self.foot[i] - heads[i]) + w[:, None] * (self.foot[j] - heads[j])
            )
            return feet, 'hidden_interval'
        feet = self.foot.copy()
        left = self.parts[0]
        if len(edges) > 1 and not all(e['evidence'] == 'reciprocal_exit' for e in edges):
            return None, 'complex_contact'
        # After a reciprocal exit, one physical input may itself have a
        # prefix split. Carry the original height across both fragments.
        right = np.concatenate(self.parts[1:])
        fix = self._transport(left, right, heads)
        if fix is not None:
            use, points = fix
            feet[use] = points
            xy = _meters(self.v, feet)
            if all(self.plausible(xy, a[-1], b[0]) for a, b in pairwise(self.parts)):
                return feet, 'height'
        if len(edges) > 1:
            return None, 'complex_contact'
        # A long step between two otherwise clean, full boxes is not a
        # measurement fault. Do not mask it with interpolated positions.
        i, j = left[-1], right[0]
        if max(self.height[i], self.height[j]) < 1.2 * min(self.height[i], self.height[j]):
            return None, 'no_anchor'
        fix = self._bracket(left, right)
        if fix is None:
            return None, 'no_anchor'
        use, points = fix
        feet = self.foot.copy()
        feet[use] = points
        return feet, 'bracket'

    def publish(self, entry, feet):
        changed = np.flatnonzero((feet != self.foot).any(axis=1))
        if len(changed):
            if (
                not np.isfinite(feet[changed]).all()
                or not points_in_polygon(feet[changed], self.v.require_polygon()).all()
            ):
                return None, 'outside_estimate'
        xy = _meters(self.v, feet)
        # The handoff back to measured feet must not create another jump.
        z = np.flatnonzero(self.inside)
        touched = np.isin(z, changed)
        for k in np.flatnonzero(touched[1:] | touched[:-1]):
            i, j = z[k], z[k + 1]
            if not self.plausible(xy, i, j) and np.linalg.norm(xy[i] - xy[j]) > np.linalg.norm(self.xy[i] - self.xy[j]):
                return None, 'handoff_speed'
        if _at_bench(self.v, xy[changed]):
            return None, 'bench'
        for edge, (a, b) in zip(entry['edges'], pairwise(self.parts), strict=True):
            i, j = a[self.inside[a]][-1], b[self.inside[b]][0]
            edge.update(after_m=float(np.linalg.norm(xy[j] - xy[i])), measured_gap_s=float(self.ts[j] - self.ts[i]))
            if not self.plausible(xy, i, j):
                return None, 'speed'
        out = self.rows.with_columns(
            track_id=pl.lit(entry['root'], dtype=pl.Int32),
            team=pl.lit(entry['team']),
            role=pl.lit(entry['role']),
            foot_x=pl.Series(feet[:, 0], dtype=pl.Float32),
            foot_y=pl.Series(feet[:, 1], dtype=pl.Float32),
        )
        if not _valid(out, self.v):
            return None, 'projection'
        entry['feet'] = [
            dict(frame=int(self.frame[k]), track=int(self.ids[k]), before=self.foot[k].tolist(), after=feet[k].tolist())
            for k in changed
        ]
        return out, 'accepted'


def repair_motion(rows, venue, events, registration=None):
    """Collapse whole groups only, retaining the visual root and all fragments."""
    groups = _links(events)
    if (
        not groups
        or rows.is_empty()
        or venue.H is None
        or registration is None
        or not venue.frame_width
        or not venue.frame_height
    ):
        return rows, []
    camera = _Camera(registration, venue)
    owner = {}
    for root, items in groups.items():
        for tid in (root, *items):
            if tid in owner:
                raise ValueError('Overlapping visual groups')
            owner[tid] = root
    selected = pl.col('track_id').is_in(sorted(owner))
    subsets = (
        rows.filter(selected)
        .sort('ts', 'frame_id', 'track_id')
        .with_columns(_owner=pl.col('track_id').replace(owner))
        .partition_by('_owner', as_dict=True, include_key=False)
    )
    journal = []
    results = []
    for root, items in sorted(groups.items()):
        group = _Group(subsets[root,], venue, camera)
        entry = dict(root=root, edges=[])
        journal.append(entry)
        reason = group.inspect(root, items, entry)
        out = None
        if reason is None:
            feet, method = group.estimate(entry)
            if feet is None:
                reason = method
            else:
                entry['method'] = method
                out, reason = group.publish(entry, feet)
        entry['reason'] = reason
        results.append(group.rows if out is None else out)
    return pl.concat([rows.filter(~selected), *results]).sort('frame_id', 'track_id'), journal


def mark_interpolated(state, tracks, estimates):
    """Mark bracket fills on actual detections, in addition to missing-frame fills."""
    cols = ['track_id', 'frame_id', 'foot_x', 'foot_y']
    keys = cols[:2]
    filled = pl.DataFrame(estimates, schema=tracks.select(cols).schema, orient='row')
    if (
        filled.select(keys).is_duplicated().any()
        or filled.join(tracks.filter(pl.col('in_pitch')), on=cols, how='anti').height
    ):
        raise ValueError('Stale interpolated foot positions')
    known = filled.select(keys).with_columns(_estimated=pl.lit(True))
    out = state.join(known, on=keys, how='left', maintain_order='left', validate='m:1')
    if out['_estimated'].sum() != len(filled):
        raise ValueError('Unmatched interpolated foot positions')
    return out.with_columns(interpolated=pl.col('interpolated') | pl.col('_estimated').fill_null(False)).drop(
        '_estimated'
    )
