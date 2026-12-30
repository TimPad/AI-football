"""V38. Reconcile truncated feet, redundant detections and shot boundaries.

Physical paths stay in media time. A cross-shot appearance match is a separate
local identity link and must never be projected as a continuous trajectory.
"""

from copy import copy
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from aifootball.geometry.homography import apply_homography
from aifootball.geometry.polygons import points_in_polygon
from aifootball.geometry.undistort import undistort_points
from aifootball.perception.camera_motion import MATRIX
from aifootball.perception.contact_routing import _Contacts, _problem
from aifootball.perception.switch_repair import _materialize


@dataclass
class _Change:
    kind: str
    # Each output ID receives a sequence of slices of the immutable input.
    routes: dict[int, tuple[np.ndarray, ...]]
    evidence: dict
    duplicates: list[tuple[int, int]] = field(default_factory=list)
    feet: dict[int, np.ndarray] = field(default_factory=dict)
    identity: tuple[int, int] | None = None


def _match(e, similarity, distance):
    return e['cosine'] is not None and e['cosine'] >= similarity and e['kit'] is not None and sum(e['kit']) <= distance


def _containment(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area = min((a[2:] - a[:2]).prod(), (b[2:] - b[:2]).prod())
    return float(intersection / max(1.0, area))


class _View(_Contacts):
    def __init__(self, rows, xy, features, witnesses, kit, venue, registration):
        super().__init__(rows, xy, features, witnesses, kit, venue)
        self.starts = {int(z[0]) for z in self.seq.values()}
        self.by_end = {int(z[-1]) for z in self.seq.values()}
        self.split = rows['split_reason'].to_numpy()
        self.conf = rows['conf'].to_numpy()
        self.team = rows['team'].to_numpy()
        self.role = rows['role'].to_numpy()
        self.foot = rows.select('foot_x', 'foot_y').to_numpy()
        self.heights = self.box[:, 3] - self.box[:, 1]
        self.reg = None
        if registration is not None:
            reg = registration.sort('frame_id')
            self.reg = reg.select(MATRIX).to_numpy().reshape(-1, 3, 3)
            self.reg_frame = reg['frame_id'].to_numpy()
            self.good = reg['status'].to_numpy() == 'ok'
            self.reg_ts = reg['ts'].to_numpy()

    def clipped_feet(self, before, after):
        """Estimate height from independent unobscured frames on both sides.

        Work in the video plane first, then register the bottom centre once.
        Refuse unbounded extrapolation, large scale changes and border crops.
        """
        t = self.ts
        left = before[-60:]
        right = after[:60]
        a = left[self.clean[left]][-8:]
        b = right[self.clean[right]][:8]
        if min(len(a), len(b)) < 4 or t[b[0]] - t[a[-1]] > 1.6:
            return {}
        h0, h1 = (np.median(self.heights[q]) for q in (a, b))
        if min(h0, h1) < 0.65 * max(h0, h1):
            return {}
        left = left[t[left] > t[a[-1]]]
        right = right[t[right] < t[b[0]]]
        z = np.r_[left, right]
        expected = np.interp(t[z], [t[a[-1]], t[b[0]]], [h0, h1])
        cropped = (self.heights[z] < 0.88 * expected) & ~self.clean[z]
        # Stop on the first full box in either direction. A later short
        # detection is a separate occlusion, with its own height history.
        cropped[: len(left)] = np.logical_and.accumulate(cropped[: len(left)][::-1])[::-1]
        cropped[len(left) :] = np.logical_and.accumulate(cropped[len(left) :])
        z = z[cropped]
        if len(z) < 2:
            return {}
        boxes = self.box[z]
        points = np.column_stack([boxes[:, [0, 2]].mean(1), boxes[:, 1] + expected[cropped]])
        if np.any(boxes[:, 1] <= 1) or (self.v.frame_height and np.any(points[:, 1] >= self.v.frame_height)):
            return {}
        if self.reg is not None:
            ix = np.searchsorted(self.reg_frame, self.frame[z])
            if (ix >= len(self.reg)).any() or not self.good[ix].all() or np.any(self.reg_frame[ix] != self.frame[z]):
                return {}
            proj = np.einsum('ijk,ik->ij', self.reg[ix], np.c_[points, np.ones(len(z))])
            if (np.abs(proj[:, 2]) < 1e-8).any():
                return {}
            points = proj[:, :2] / proj[:, 2:]
        elif self.v.is_ptz:
            return {}
        polygon = self.v.require_polygon() if self.reg is not None else self.v.require_polygon()
        if not np.isfinite(points).all() or not points_in_polygon(points, polygon).all():
            return {}
        return dict(zip(z, points.astype(np.float32), strict=True))

    def occlusions(self):
        # C ends at contact and is split by a jump into the cropped exit B.
        # Only reroute A -> B when C -> A is independently supported as well.
        t = self.ts
        for b, y in self.seq.items():
            first = y[0]
            if self.split[first] != 'jump' or len(y) < 12 or self.clean[first] or self.clean[y[:4]].any():
                continue
            for last in self.ends_near(t[first] - 0.45, t[first] - 0.08):
                c = int(self.ids[last])
                z = self.seq[c]
                if self.raw[last] != self.raw[first] or len(z) < 10:
                    continue
                l, h = np.searchsorted(t, [t[last], t[last] + 0.00001])
                for i in range(l, h):
                    a = int(self.ids[i])
                    x = self.seq[a]
                    k = self.rank[i] + 1
                    if a in (b, c) or k < 8 or k + 8 > len(x) or self.clean[i] or t[x[k]] - t[i] > 0.10:
                        continue
                    if _containment(self.box[i], self.box[last]) < 0.20 or self.step(last, x[k]) is None:
                        continue
                    if self.heights[first] > 0.7 * np.median(self.heights[x[k - 6 : k]]):
                        continue
                    common = set(self.support(i, first)) & set(self.support(last, x[k]))
                    if not common:
                        continue
                    incoming, other = x[:k], x[k:]
                    old = self.describe(incoming, other)
                    alt = self.describe(z, y)
                    ab = self.describe(incoming, y)
                    ca = self.describe(z, other)
                    if not (_match(ab, 0.80, 32) and _match(ca, 0.82, 32) and old['kit'] and alt['kit']):
                        continue
                    if ab['step'] is not None or min(min(ab['clean']), min(ca['clean'])) < 6:
                        continue
                    gain = sum(old['kit']) + sum(alt['kit']) - sum(ab['kit']) - sum(ca['kit'])
                    if gain < 25 or old['cosine'] is None or ab['cosine'] <= old['cosine']:
                        continue
                    feet = self.clipped_feet(incoming, y)
                    if first in feet:
                        yield _Change(
                            'truncated_exit',
                            {a: (incoming, y), c: (z, other)},
                            dict(
                                old=old, alternate=alt, original_exit=ab, kit_gain=round(gain, 3), common=sorted(common)
                            ),
                            feet=feet,
                        )

    def brief_tail(self):
        # The last few occluded samples before an appearance split belong
        # to an already recovered path. Preserve that path in its entirety.
        t = self.ts
        for a, x in self.seq.items():
            for k in np.flatnonzero((np.diff(t[x]) >= 0.3) & (np.diff(self.frag[x]) != 0)) + 1:
                if k < 10 or k + 10 > len(x) or self.split[x[k]] != 'appearance':
                    continue
                for last in self.ends_near(t[x[k]] - 0.09, t[x[k]]):
                    c = int(self.ids[last])
                    z = self.seq[c]
                    if a == c or self.raw[last] != self.raw[x[k]] or len(z) < 12 or len(self.support(last, x[k])) < 3:
                        continue
                    cut = np.searchsorted(t[z], t[x[k - 1]], 'right')
                    if not 1 <= len(z) - cut <= 4 or self.clean[z[cut:]].any() or t[z[cut - 1]] != t[x[k - 1]]:
                        continue
                    if t[z[cut]] - t[x[k - 1]] < 0.25 or len(self.support(x[k - 1], z[cut])) < 2:
                        continue
                    kept = self.describe(x[:k], x[k:])
                    if not _match(kept, 0.8, 35):
                        continue
                    l, h = np.searchsorted(t, [t[last] + 0.04, t[z[cut - 1]] + 1.00001])
                    for u in range(l, h):
                        if u not in self.starts or not self.support(z[cut - 1], u):
                            continue
                        b = int(self.ids[u])
                        y = self.seq[b]
                        if self.team[u] != self.team[last] or self.role[u] != self.role[last] or len(y) < 10:
                            continue
                        alternate = self.describe(z[:cut], y)
                        if (
                            not _match(alternate, 0.7, 35)
                            or alternate['error_m'] is None
                            or alternate['error_m'] > 1.5
                            or not alternate['step']
                            or alternate['step'][2] > 0.5
                        ):
                            continue
                        yield _Change(
                            'short_occlusion',
                            {a: (x[:k], z[cut:], x[k:]), c: (z[:cut], y)},
                            dict(kept=kept, old=self.describe(z[:cut], z[cut:])),
                        )

    def covered_prefix(self):
        # A clean track already has a good continuation after the overlap.
        # An appearance split put its last covered observations on the other
        # player's new ID. Recover just this prefix, keeping both exits.
        t = self.ts
        for b, y in self.seq.items():
            first = y[0]
            if self.split[first] != 'appearance' or len(y) < 12 or self.clean[first]:
                continue
            for j in range(3, min(12, len(y) - 6)):
                if not 0.2 <= t[y[j]] - t[y[j - 1]] <= 0.65 or self.clean[y[:j]].any():
                    continue
                if self.raw[first] != self.raw[y[j]]:
                    continue
                l, h = np.searchsorted(t, [t[first] - 0.09, t[first]])
                for i in range(l, h):
                    a = int(self.ids[i])
                    x = self.seq[a]
                    k = self.rank[i] + 1
                    if a == b or k < 8 or k + 8 > len(x) or self.raw[i] != self.raw[first]:
                        continue
                    if self.split[x[k]] != 'jump' or abs(t[x[k]] - t[y[j]]) > 0.045:
                        continue
                    if len(self.support(i, first)) < 4 or len(self.support(y[j - 1], x[k])) < 2:
                        continue
                    if self.raw[x[k]] == self.raw[i] or t[x[k]] <= t[y[j - 1]]:
                        continue
                    kept = self.describe(x[:k], x[k:])
                    other = self.describe(x[:k], y[j:])
                    if not _match(kept, 0.75, 25) or not other['kit'] or other['cosine'] is None:
                        continue
                    if sum(other['kit']) - sum(kept['kit']) < 40 or kept['cosine'] - other['cosine'] < 0.15:
                        continue
                    yield _Change(
                        'covered_prefix',
                        {a: (x[:k], y[:j], x[k:]), b: (y[j:],)},
                        dict(kept=kept, alternate=other, old=self.describe(y[:j], y[j:])),
                    )

    def duplicate_tail(self):
        # An ending path has two consecutive runs of redundant boxes,
        # first on the emerging ID, then on a second player.
        t = self.ts
        for a, x in self.seq.items():
            if len(x) < 18 or self.split[x[0]] != 'jump' or self.clean[x[:4]].any():
                continue
            lo, hi = np.searchsorted(t, [t[x[0]] - 0.00001, t[x[0]] + 0.00001])
            for start in range(lo, hi):
                b = int(self.ids[start])
                y = self.seq[b]
                k = self.rank[start]
                if a == b or k < 8 or _containment(self.box[start], self.box[x[0]]) < 0.85:
                    continue
                for j in range(k + 4, min(k + 9, len(y) - 7)):
                    if not 0.3 <= t[y[j]] - t[y[j - 1]] <= 1 or self.clean[y[k:j]].any():
                        continue
                    if self.frag[y[j]] == self.frag[y[j - 1]] or np.max(self.conf[y[k:j]]) > 0.7:
                        continue
                    if not np.array_equal(self.frame[y[k:j]], self.frame[x[: j - k]]):
                        continue
                    anchor = self.describe(y[:k], y[j:])
                    if not _match(anchor, 0.85, 25):
                        continue
                    for last in self.ends_near(t[y[j - 1]] + 0.04, t[y[j]]):
                        c = int(self.ids[last])
                        z = self.seq[c]
                        n = np.searchsorted(t[x], t[last], 'right')
                        if c in (a, b) or len(z) < 10 or n < j - k or n >= len(x) - 6 or t[x[n]] - t[last] > 0.09:
                            continue
                        if t[x[n - 1]] >= t[y[j]] or len(self.support(x[n - 1], y[j])) < 2:
                            continue
                        alt = self.describe(z, x[n:])
                        if not _match(alt, 0.84, 30):
                            continue
                        aliases = self.redundant(y[k:j], x, z)
                        if not aliases:
                            continue
                        feet = self.clipped_feet(z, x[n:])
                        if not feet:
                            continue
                        feet.update(self.clipped_feet(np.r_[y[:k], x[:n]], y[j:]))
                        yield _Change(
                            'duplicate_run',
                            {b: (y[:k], x[:n], y[j:]), c: (z, x[n:])},
                            dict(anchor=anchor, original_exit=alt),
                            aliases,
                            feet,
                        )

    def redundant(self, tail, x, z):
        indices = np.searchsorted(self.frame[z], self.frame[tail])
        if (indices >= len(z)).any() or np.any(self.frame[z[indices]] != self.frame[tail]):
            return []
        result = []
        for i, j, h in zip(tail, x[: len(tail)], z[indices], strict=True):
            left = _containment(self.box[i], self.box[j])
            right = _containment(self.box[i], self.box[h])
            if max(left, right) < 0.80 or abs(left - right) < 0.15:
                return []
            result.append((i, j if left > right else h))
        first = sum(self.ids[q] == self.ids[x[0]] for _, q in result)
        if min(first, len(tail) - first) < 2 or any(self.ids[q] != self.ids[x[0]] for _, q in result[:first]):
            return []
        return result

    def edits(self):
        """Recognize a camera discontinuity with near-total loss of shared IDs.

        A single surviving association can be a coincidence. Require mutual
        nearest neighbours by clean ReID, with a margin on both sides.
        """
        if self.reg is None or not self.v.frame_width or not self.v.frame_height:
            return
        center = np.array([0.5 * self.v.frame_width, 0.5 * self.v.frame_height, 1.0])
        q = self.reg @ center
        good = self.good & np.isfinite(q).all(1) & (abs(q[:, 2]) > 1.0e-8)
        q = q[:, :2] / np.where(good, q[:, 2], 1)[:, None]
        delta = np.linalg.norm(np.diff(q, axis=0), axis=1)
        fresh = int(max(self.ids.max(), self.frag.max())) + 1
        cuts = np.flatnonzero(good[:-1] & good[1:] & (delta > 0.25 * self.v.frame_width) & (np.diff(self.reg_ts) < 0.1))
        for ix in cuts:
            stamp = self.reg_ts[ix]
            left = {
                k: z[self.ts[z] <= stamp]
                for k, z in self.seq.items()
                if self.ts[z[0]] <= stamp <= self.ts[z[-1]] + 0.06
            }
            right = {
                k: z[self.ts[z] > stamp]
                for k, z in self.seq.items()
                if self.ts[z[0]] <= stamp + 0.2 and self.ts[z[-1]] > stamp
            }
            common = left.keys() & right.keys()
            if min(len(left), len(right)) < 5 or len(common) != 1:
                continue
            (a,) = common
            pre, suffix = left[a], right[a]
            if self.frame[pre[-1]] != self.reg_frame[ix] or self.frame[suffix[0]] != self.reg_frame[ix + 1]:
                continue
            old = self.describe(pre, suffix)
            if not old['kit'] or min(old['clean']) < 5 or old['kit'][0] < 50:
                continue
            choices = {k: self.describe(pre, z) for k, z in right.items()}
            sims = sorted(((e['cosine'], k) for k, e in choices.items() if e['cosine'] is not None), reverse=True)
            if len(sims) < 3:
                continue
            best, b = sims[0]
            match = choices[b]
            if b == a or not _match(match, 0.85, 45) or min(match['clean']) < 10 or match['kit'][1] > 15:
                continue
            f = right[b][0]
            i = pre[-1]
            if (
                self.team[i] is None
                or self.team[i] != self.team[f]
                or self.role[i] != self.role[f]
                or self.role[i] != 'player'
                or self.frame[f] <= self.frame[i]
            ):
                continue
            reverse = [self.describe(z, right[b])['cosine'] for k, z in left.items() if k != a]
            competing = [v for v in reverse if v is not None]
            if len(competing) < 2:
                continue
            margin = round(best - max(sims[1][0], max(competing)), 3)
            if margin < 0.05:
                continue
            yield _Change(
                'shot_change',
                {a: (pre,), fresh: (suffix,), b: (right[b],)},
                dict(
                    old=old,
                    match=match,
                    margin=margin,
                    shift_px=round(float(delta[ix]), 1),
                    paths=[len(left), len(right)],
                    cut_frame=int(self.reg_frame[ix + 1]),
                ),
                identity=(a, b),
            )
            fresh += 1


def _check(view, rows, change, original, paths, record):
    # A misplaced slice carries the former owner's label. Only whole paths
    # are independent team anchors. No repair here can change a player's role.
    anchors = {tid: view.seq[tid][0] for tid in original}
    if any(view.role[i] != 'player' or view.team[i] is None for i in anchors.values()):
        return 'untrusted_label'
    for owner, parts in change.routes.items():
        if owner not in anchors:  # New, unassigned path after a cut.
            continue
        for part in parts:
            src = view.ids[part[0]]
            if len(part) == len(view.seq[src]) and view.team[part[0]] != view.team[anchors[owner]]:
                return 'team_conflict'
    # Evaluate coordinates on a private trial. A rejected edit must not
    # affect any subsequent hypothesis or the original feature alignment.
    trial = copy(view)
    trial.seq = view.seq.copy()
    if change.duplicates:
        remove = {int(i) for i, _ in change.duplicates}
        if len(remove) != len(change.duplicates):
            return 'duplicate_conflict'
        for i, j in change.duplicates:
            if j in remove or view.frame[i] != view.frame[j] or view.ids[j] not in original:
                return 'duplicate_conflict'
        for tid in original:
            trial.seq[tid] = np.setdiff1d(view.seq[tid], list(remove), assume_unique=True)
    if change.feet:
        ix = np.array(list(change.feet))
        foot = np.stack(list(change.feet.values()))
        xy = apply_homography(view.v.H, undistort_points(foot, view.v.calib))
        if not np.isfinite(xy).all() or (xy < 0).any() or (xy > [view.v.length_m, view.v.width_m]).any():
            return 'projection'
        trial.xy = view.xy.copy()
        trial.xy[ix] = xy
        updated = view.foot.copy()
        updated[ix] = foot
        rows = rows.with_columns(foot_x=pl.Series(updated[:, 0]), foot_y=pl.Series(updated[:, 1]))
        record['feet'] = [
            dict(
                frame=int(view.frame[i]),
                track=int(view.ids[i]),
                before=view.foot[i].tolist(),
                after=updated[i].tolist(),
            )
            for i in ix
        ]
        # Smoothing must not hide a new jump next to a corrected point.
        for path in paths.values():
            changed = np.isin(path, ix)
            for k in np.flatnonzero(changed[:-1] | changed[1:]):
                if trial.step(path[k], path[k + 1]) is None:
                    return 'corrected_step'
    if change.identity:
        a, b = change.identity
        if view.frame[paths[a][-1]] >= view.frame[paths[b][0]] or view.ts[paths[a][-1]] >= view.ts[paths[b][0]]:
            return 'overlap'
    for parts in change.routes.values():
        for before, after in zip(parts, parts[1:], strict=False):
            edge = trial.describe(before, after)
            record['edges'].append(edge)
            if edge['step'] is None:
                return 'geometry'
    return _problem(trial, rows, original, paths)


def _apply(view, rows, candidates, previous):
    ids = view.ids.copy()
    paths = view.seq.copy()
    feet = view.foot.copy()
    keep = np.ones(len(rows), bool)
    journal = []
    touched = set()
    prior = [e for e in previous if e['reason'] == 'accepted']
    for change in candidates:
        segments = [
            [int(view.ids[q[0]]), int(view.rank[q[0]]), int(view.rank[q[-1]]) + 1]
            for parts in change.routes.values()
            for q in parts
        ]
        original = {k for k, _, _ in segments}
        before = next(iter(change.routes.values()))[0]
        at = float(view.ts[before[-1]])
        aliases = [
            dict(
                frame=int(view.frame[i]),
                drop=int(view.ids[i]),
                keep=int(view.ids[j]),
                raw=int(view.raw[i]),
                fragment=int(view.frag[i]),
                box=view.box[i].tolist(),
                kept_box=view.box[j].tolist(),
                containment=round(_containment(view.box[i], view.box[j]), 3),
            )
            for i, j in change.duplicates
        ]
        record = dict(
            kind=change.kind, at=at, segments=segments, edges=[], duplicates=aliases, feet=[], **change.evidence
        )
        journal.append(record)
        if touched & original:
            record['reason'] = 'competing_cut'
            continue
        if any(original.intersection(e['result_ids']) and abs(e['at'] - at) < 1.5 for e in prior):
            record['reason'] = 'previous_change'
            continue
        replacement = {k: np.concatenate(parts) for k, parts in change.routes.items()}
        reason = _check(view, rows, change, original, replacement, record)
        if reason:
            record['reason'] = reason
            continue
        touched.update(original)
        for k in original:
            del paths[k]
        for k, z in replacement.items():
            paths[k] = z
            ids[z] = k
        for i, j in change.duplicates:
            keep[i] = False
        for i, value in change.feet.items():
            feet[i] = value
        record.update(reason='accepted', result_ids=list(replacement), retired=sorted(original - replacement.keys()))
        if change.identity:
            record['identity_link'] = list(change.identity)
            record['motion_break'] = True
    if not touched:
        return rows, journal
    out = _materialize(view, rows, paths, ids, touched).with_columns(
        foot_x=pl.Series(feet[:, 0]), foot_y=pl.Series(feet[:, 1])
    )
    # Anchor team on the retained ID even if the displaced suffix is longer.
    # A new physical path after a cut has no trustworthy team from before it.
    labels = {tid: view.team[view.seq[tid][0]] for tid in sorted(touched) if tid in paths}
    labels.update(dict.fromkeys(sorted(paths.keys() - view.seq.keys())))
    team = pl.col('track_id').replace_strict(labels, default=pl.col('team'), return_dtype=pl.String)
    return out.filter(keep).with_columns(team=team), journal


def repair_boundaries(rows, venue, xy, features, witnesses, kit, previous, registration=None):
    if rows.is_empty() or features is None or kit is None or not witnesses or venue.H is None:
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    view = _View(
        rows,
        xy[order],
        features.aligned(order),
        {name: ids[order] for name, ids in witnesses.items()},
        kit[order],
        venue,
        registration,
    )
    candidates = [*view.edits(), *view.occlusions(), *view.duplicate_tail(), *view.brief_tail(), *view.covered_prefix()]
    return _apply(view, rows, candidates, previous)


def local_identities(journal):
    """Map motion tracks to local visual IDs only. Never assign a roster UUID."""
    return {
        e['identity_link'][1]: e['identity_link'][0]
        for e in journal
        if e['reason'] == 'accepted' and 'identity_link' in e
    }


def with_visual_ids(tracks, sources):
    """Add the local appearance ID while retaining track_id for all motion work."""
    mapping = {int(k): int(v) for k, v in sources.get('visual_ids', {}).items()}
    keys = set(tracks['track_id'].unique())
    if not (mapping.keys() | set(mapping.values())) <= keys or mapping.keys() & set(mapping.values()):
        raise ValueError('Invalid cross-shot identity map')
    result = tracks.with_columns(visual_id=pl.col('track_id').replace(mapping))
    if result.select('visual_id', 'frame_id').is_duplicated().any():
        raise ValueError('Simultaneous observations in a visual identity')
    return result
