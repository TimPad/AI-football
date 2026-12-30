"""Offline repair of ID switches by exchanging continuations, without dropping observations.

The primary association stays frozen during scoring. Other tracking runs only
propose a different exit from a contact. No archived or manual IDs are used.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import TOUCHLINE_M, endpoint
from aifootball.perception.camera_motion import BOX
from aifootball.perception.reciprocal_switches import contact_peaks
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps

SECOND = 1_000_000


@dataclass(frozen=True)
class _Cut:
    left: int
    right: int
    i: int
    j: int


def _transitions(ids, ts, witness):
    """Edges where one independent ID changes primary path between stable runs."""
    z = np.flatnonzero(witness >= 0)
    if not len(z):
        return
    z = z[np.argsort(witness[z], kind='stable')]
    lo = np.r_[0, np.flatnonzero((np.diff(witness[z]) != 0) | (np.diff(ids[z]) != 0) | (np.diff(ts[z]) > 0.22)) + 1]
    hi = np.r_[lo[1:], len(z)]
    ok = (hi - lo >= 4) & (ts[z[hi - 1]] - ts[z[lo]] >= 0.14)
    end, start = z[hi[ok][:-1] - 1], z[lo[ok][1:]]
    valid = (
        (witness[end] == witness[start])
        & (ids[end] != ids[start])
        & (ts[start] > ts[end])
        & (ts[start] - ts[end] <= 1.0)
    )
    yield from zip(end[valid], start[valid], strict=True)


class _Paths:
    def __init__(self, rows, xy, features):
        self.ids = rows['track_id'].to_numpy()
        self.frag = rows['fragment_id'].to_numpy()
        self.raw = rows['raw_track_id'].to_numpy()
        self.ts = rows['ts'].to_numpy()
        self.frame = rows['frame_id'].to_numpy()
        self.box = rows.select(BOX).to_numpy()
        self.lab = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy() * [0.5, 1, 1]
        self.clean = (rows['visibility'].to_numpy() == 'clean') & np.isfinite(self.lab).all(axis=1)
        self.xy = xy
        self.features = features
        self.seq = {}
        self.rank = np.empty(len(rows), int)
        order = np.argsort(self.ids, kind='stable')
        for z in np.split(order, np.flatnonzero(np.diff(self.ids[order])) + 1):
            self.seq[int(self.ids[z[0]])] = z
            self.rank[z] = np.arange(len(z))

    def parts(self, c):
        a, b = self.seq[c.left], self.seq[c.right]
        return a[: c.i][::-1], b[: c.j][::-1], a[c.i :], b[c.j :]

    def candidates(self, witnesses):
        t = self.ts
        options = defaultdict(set)
        for name, w in sorted(witnesses.items()):
            for i, j in _transitions(self.ids, t, w):
                a, b = int(self.ids[i]), int(self.ids[j])
                options[_Cut(a, b, int(self.rank[i]) + 1, int(self.rank[j]))].add(name)
        # Also compare the two assignments at the same instant inside
        # a sustained overlap, even when both tracking directions agree.
        for a, b, us in contact_peaks(self.ids, self.frame, np.rint(t * SECOND).astype('int64'), self.box):
            peak = us / SECOND
            z, q = self.seq[a], self.seq[b]
            if max(t[z[0]], t[q[0]]) > peak - 0.24 or min(t[z[-1]], t[q[-1]]) < peak + 0.24:
                continue
            i, j = np.searchsorted(t[z], peak), np.searchsorted(t[q], peak)
            if i and j and i < len(z) and j < len(q):
                options[_Cut(a, b, int(i), int(j))].add('contact')
        # A new track may appear while a continuous ID follows the other
        # player. Search for the last observation before the occlusion.
        for b, q in self.seq.items():
            first = q[0]
            if t[q[-1]] - t[first] < 0.24 or not np.isfinite(self.xy[first]).all():
                continue
            lo, hi = np.searchsorted(t, [t[first] - 0.85, t[first]])
            window = np.arange(lo, hi)
            distance = np.linalg.norm(self.xy[window] - self.xy[first], axis=1)
            for a in np.unique(self.ids[window[distance <= 2.0]]):
                z = self.seq[a]
                if t[z[0]] > t[first] - 0.35 or t[z[-1]] < t[first] + 0.24:
                    continue
                idx = window[self.ids[window] == a]
                dt = t[first] - t[idx]
                d = np.linalg.norm(self.xy[idx] - self.xy[first], axis=1)
                score = np.where(np.isfinite(d), d / (0.65 + dt * 5) + 0.6 * dt, np.inf)
                last = idx[score.argmin()]
                options[_Cut(int(a), b, int(self.rank[last]) + 1, 0)].add('emergence')
        # A gap can straddle the peak: test a synchronized cut at the
        # last visible observation as well as the auxiliary transition.
        for cut in list(options):
            if not cut.j:
                continue
            for x, y in [(cut.left, cut.right), (cut.right, cut.left)]:
                z, q = self.seq[x], self.seq[y]
                i = cut.i if x == cut.left else cut.j
                if i >= len(z):
                    continue
                lo, hi = np.searchsorted(t[z], [t[z[i]] - 0.6, t[z[i]] + 0.85])
                for split in np.flatnonzero(np.diff(t[z[lo:hi]]) >= 0.22) + lo + 1:
                    for stamp in (t[z[split - 1]] + 0.00001, t[z[split]]):
                        j = np.searchsorted(t[q], stamp)
                        if 0 < j < len(q) and abs(t[q[j]] - t[z[split]]) <= 0.55:
                            options[_Cut(x, y, int(split), int(j))].add('contact')
        grouped = defaultdict(list)
        for cut, names in options.items():
            a, b, c, d = self.parts(cut)
            if any(len(z) < 5 or abs(t[z[-1]] - t[z[0]]) < 0.23999 for z in (a, c, d)):
                continue
            if len(b) and (len(b) < 4 or t[b[0]] - t[b[-1]] < 0.14 or t[b[0]] >= t[c[0]]):
                continue
            if min(t[c[-1]], t[d[-1]]) - max(t[c[0]], t[d[0]]) < 0.20:
                continue
            if len(b) and min(t[a[0]], t[b[0]]) - max(t[a[-1]], t[b[-1]]) < 0.14:
                continue
            when = min(t[c[0]], t[d[0]])
            pair = tuple(sorted([cut.left, cut.right]))
            grouped[pair].append((when, cut, names))
        for pair in sorted(grouped):
            items = sorted(grouped[pair], key=lambda item: (item[0], item[1].left, item[1].i, item[1].j))
            start = 0
            for k in range(1, len(items) + 1):
                if k == len(items) or items[k][0] - items[start][0] > 0.55:
                    yield items[start:k]
                    start = k

    def profile(self, z, anchor, past):
        if not len(z):
            return None, None, 0, 0
        dt = (self.ts[z] - anchor) * (-1 if past else 1)
        h = z[self.clean[z] & (dt > 0.06) & (dt <= 3.0)][:48]
        if len(h) < 3:
            return None, None, len(h), 0
        color = np.median(self.lab[h[:18]], axis=0)
        _, v = self.features.take(h)
        v = v[:14]
        vector = None
        if len(v) >= 2:
            mean = v.mean(axis=0)
            norm = np.linalg.norm(mean)
            if norm >= 0.70:
                vector = mean / norm
        return color, vector, len(h), len(v)

    def geometry(self, a, b):
        i, j = a[0], b[0]
        dt = float(self.ts[j] - self.ts[i])
        if dt <= 0 or self.frame[j] <= self.frame[i]:
            return None
        dist = float(np.linalg.norm(self.xy[i] - self.xy[j]))
        if not np.isfinite(dist):
            return None
        x, v = endpoint(-self.ts[a[:20]], self.xy[a[:20]], True)
        y, u = endpoint(self.ts[b[:20]], self.xy[b[:20]], True)
        velocity = ((u if u is not None else 0) - (v if v is not None else 0)) * 0.5
        pred = float(np.linalg.norm(y - x - dt * velocity))
        return dict(gap_s=dt, distance_m=dist, error_m=pred)

    def score(self, cut, names, venue):
        a, b, c, d = self.parts(cut)
        t = self.ts
        pairs = [(a, d)] + ([(b, c)] if len(b) else [])
        e = dict(
            left_id=cut.left,
            right_id=cut.right,
            frames=[int(self.frame[z[0]]) if len(z) else None for z in (a, b, c, d)],
            times=[float(t[z[0]]) if len(z) else None for z in (a, b, c, d)],
            at=float(t[a[0]]),
            witnesses=sorted(names),
            kind='exchange' if len(b) else 'emergence',
        )
        steps = []
        for x, y in pairs:
            s = self.geometry(x, y)
            if not s or s['gap_s'] > min(venue.max_gap_s, 1.0):
                return dict(e, reason='geometry')
            s['limit_m'] = venue.max_physical_speed * s['gap_s'] + POSITION_TOLERANCE_M
            steps.append(s)
            if s['distance_m'] > s['limit_m']:
                return dict(e, steps=steps, reason='speed')
            points = self.xy[[x[0], y[0]]]
            if venue.bench is None:
                low, high = points[:, 1].min(), points[:, 1].max()
                near = high <= TOUCHLINE_M or low >= venue.width_m - TOUCHLINE_M
            else:
                lo, hi, side = venue.bench
                near = any(lo <= px <= hi and abs(py - side) <= 1.2 for px, py in points)
            if near:
                return dict(e, reason='substitution')
            if not set(self.raw[x]).isdisjoint(self.raw[y]):
                return dict(e, reason='chain_split')
        e['steps'] = steps
        before = min(t[a[0]], t[b[0]]) if len(b) else t[a[0]]
        after = max(t[c[0]], t[d[0]])
        profiles = [self.profile(z, before if j < 2 else after, j < 2) for j, z in enumerate([a, b, c, d])]
        e['clean'] = [q[2] for q in profiles]
        e['samples'] = [q[3] for q in profiles]

        def compare(i, j):
            x, u = profiles[i][:2]
            y, v = profiles[j][:2]
            return dict(
                lab=float(np.linalg.norm(x - y)) if x is not None and y is not None else None,
                reid=float(np.clip(u @ v, -1, 1)) if u is not None and v is not None else None,
            )

        e['straight'] = [compare(0, 2)] + ([compare(1, 3)] if len(b) else [])
        e['cross'] = [compare(0, 3)] + ([compare(1, 2)] if len(b) else [])
        e['motion'] = max(s['error_m'] / (0.65 + 2 * s['gap_s']) for s in steps)
        e['reach'] = max(s['distance_m'] / s['limit_m'] for s in steps)
        direct = [self.geometry(a, c)] + ([self.geometry(b, d)] if len(b) else [])
        e['motion_gain_m'] = sum(s['error_m'] for s in direct if s) - sum(s['error_m'] for s in steps)
        e['stitched'] = int(self.frag[a[0]] != self.frag[c[0]] or len(b) and self.frag[b[0]] != self.frag[d[0]])

        # Short windows guard against an earlier switch or a third
        # player dominating the longer colour profile.
        def near_color(z):
            q = z[self.clean[z] & (np.abs(t[z] - t[z[0]]) <= 1.4)][:5]
            return np.median(self.lab[q], axis=0) if len(q) else None

        first = near_color(a)

        def local_distance(z):
            last = near_color(z)
            return float(np.linalg.norm(first - last)) if first is not None and last is not None else None

        e['local_lab'] = [local_distance(c), local_distance(d)]
        e['lengths'] = [len(z) for z in [a, b, c, d]]
        e['gap_before_s'] = [float(t[c[0]] - t[a[0]])] + ([float(t[d[0]] - t[b[0]])] if len(b) else [])
        return dict(e, reason='scored')


def _evidence(e):
    """Compare the original and swapped exits. Missing descriptors never vote."""
    support = len(set(e['witnesses']) - {'contact', 'emergence'})
    exact = len(set(e['exact']) - {'contact', 'emergence'})
    double = e['kind'] == 'exchange'
    if e['motion'] > 2 or e['reach'] > 1:
        return 'motion'
    straight, cross = e['straight'], e['cross']
    colors = [a['lab'] - b['lab'] for a, b in zip(straight, cross, strict=True) if None not in [a['lab'], b['lab']]]
    cosines = [
        b['reid'] - a['reid'] for a, b in zip(straight, cross, strict=True) if None not in [a['reid'], b['reid']]
    ]
    worst_lab = max((z['lab'] for z in cross if z['lab'] is not None), default=np.inf)
    worst_reid = min((z['reid'] for z in cross if z['reid'] is not None), default=-1)
    gain = sum(colors)
    delta = sum(cosines)
    e.update(lab_gain=gain, reid_gain=delta)
    old, new = e['local_lab']
    better = e['motion_gain_m']
    # A previous stitch is protected unless both endpoints have a
    # substantial clean gallery, the new exit is closer in time and
    # both the position forecast and ReID strongly prefer it.
    replacement = (
        not double
        and e['stitched']
        and e['gap_before_s'][0] > e['steps'][0]['gap_s']
        and min(e['samples'][i] for i in [0, 2, 3]) >= 5
        and worst_reid >= 0.9
        and delta >= 0.1
        and worst_lab < 30
        and e['motion'] < 0.2
        and better > 2
        and e['reach'] < 0.2
    )
    if e['stitched'] and not replacement:
        return 'protected_link'
    if max(e['gap_before_s']) >= 0.18 and better < -0.3 and exact < 3:
        return 'protected_gap'
    if not double and not replacement and new is not None and old is not None and new > old + 5:
        return 'local_conflict'
    proof = None
    if double:
        if (
            len(colors) == 2
            and gain >= 28
            and min(colors) >= -9
            and worst_lab <= 35
            and min(cosines, default=0) >= -0.06
            and (support or len(cosines) == 2 and (delta >= 0.18 or delta >= 0.15 and better >= 0.5))
        ):
            proof = 'mutual_color'
        elif (
            len(cosines) == 2
            and min(cosines) >= 0.045
            and delta >= 0.15
            and worst_reid >= 0.69
            and worst_lab <= 35
            and gain >= 4
            and support
        ):
            proof = 'mutual_reid'
        elif exact >= 3 and len(colors) == 2 and min(colors) >= 15 and worst_lab <= 40 and e['motion'] <= 0.8:
            proof = 'mutual_consensus'
        elif (
            exact >= 3
            and len(colors) == 2
            and min(colors) >= 0
            and worst_lab <= 6
            and better >= 0.5
            and worst_reid >= 0.85
            and e['motion'] <= 0.4
            and e['reach'] < 0.3
        ):
            proof = 'same_kit'
        elif (
            exact >= 2
            and worst_lab <= 25
            and e['motion'] <= 0.8
            and e['reach'] < 0.4
            and (
                min(e['clean']) >= 1
                and gain >= 8
                and delta >= 0.09
                and worst_reid >= 0.85
                or not colors
                and worst_lab <= 15
                and worst_reid >= 0.65
                and max((z['lab'] or 0) for z in straight) >= 45
            )
        ):
            proof = 'partial_exchange'
    else:
        if replacement:
            proof = 'stronger_continuation'
        elif (
            exact >= 3
            and not np.isfinite(worst_lab)
            and straight[0]['reid'] is not None
            and straight[0]['reid'] < 0.70
            and (straight[0]['lab'] or 0) > 25
        ):
            proof = 'occluded_exit'
        elif (
            support >= 3 and exact >= 2 and not colors and worst_lab < 16 and worst_reid >= 0.8 and e['motion'] <= 0.85
        ):
            proof = 'partial_exit'
        elif support >= 2 and worst_lab <= 10 and worst_reid >= 0.94 and gain >= 14 and e['motion'] < 0.8:
            proof = 'distinctive_exit'
        elif (
            worst_lab <= 16
            and worst_reid >= 0.8
            and (gain >= 28 and delta >= -0.015 or gain >= 12 and delta > 0.12)
            and (
                support
                or gain >= 36
                and e['motion'] <= 0.65
                and worst_reid >= 0.80
                and new is not None
                and old is not None
                and old - new > 10
            )
        ):
            proof = 'shirt_change'
        elif support >= 2 and gain >= 10 and worst_lab <= 30 and worst_reid >= 0.8 and delta >= 0.07:
            proof = 'exit_reid'
        elif (
            old is not None
            and new is not None
            and e['motion'] <= 0.55
            and worst_reid >= 0.87
            and delta >= 0.10
            and new <= 12
            and (old - new >= 12 or better > 0.8)
        ):
            proof = 'local_reid'
        elif (
            exact >= 3
            and old is not None
            and old >= 45
            and new is not None
            and new < 10
            and better > 0.2
            and e['reach'] <= 0.3
        ):
            proof = 'local_consensus'
        elif (
            exact >= 3
            and worst_reid >= 0.88
            and new is not None
            and new <= 10
            and better > 0.9
            and e['reach'] <= 0.9
            and delta >= -0.04
        ):
            proof = 'motion_consensus'
    if (
        support >= 3
        and worst_lab <= 22
        and (gain >= 24 and delta >= -0.035 or worst_reid >= 0.8 and gain >= 6 and delta >= 0.065)
    ):
        proof = proof or 'agreement'
    if not proof:
        return 'insufficient_evidence'
    e['proof'] = proof
    e['score'] = round(
        0.65 * support + 0.6 * exact + min(gain, 70) / 32 + 3 * delta - 0.45 * e['motion'] - 0.3 * e['reach'], 3
    )
    return 'proposed'


def _proposals(view, witnesses, venue):
    journal = []
    for group in view.candidates(witnesses):
        names = set.union(*(n for _, _, n in group))
        for _, cut, exact in group:
            e = view.score(cut, names, venue)
            e.update(i=cut.i, j=cut.j, exact=sorted(exact))
            if e['reason'] == 'scored':
                e['reason'] = _evidence(e)
            journal.append(e)
    # Reserve both paths around the contact. No later proposal can spend
    # either exit again, even if the two forward timestamps differ.
    proposed = sorted(
        (e for e in journal if e['reason'] == 'proposed'),
        key=lambda e: (-e['score'], e['at'], e['left_id'], e['right_id']),
    )
    reserved = defaultdict(list)
    for e in proposed:
        pair = (e['left_id'], e['right_id'])
        if any(abs(t - e['at']) < 1.5 for k in pair for t in reserved[k]):
            e['reason'] = 'competing_cut'
        else:
            for k in pair:
                reserved[k].append(e['at'])
    return journal


def _apply(view, rows, venue, journal):
    paths = view.seq.copy()
    ids = view.ids.copy()
    touched = set()
    for e in sorted((e for e in journal if e['reason'] == 'proposed'), key=lambda e: e['at']):
        # Earlier exchanges may have renamed a complete suffix.
        a = view.seq[e['left_id']][e['i'] :]
        b = view.seq[e['right_id']][e['j'] :]
        x, y = int(ids[a[0]]), int(ids[b[0]])
        if x == y or not np.array_equal(paths[x][-len(a) :], a) or not np.array_equal(paths[y][-len(b) :], b):
            e['reason'] = 'competing_cut'
            continue
        left, right = paths[x][: -len(a)], paths[y][: -len(b)]
        if any(len(z) and np.intersect1d(view.raw[z], view.raw[w]).size for z, w in [(left, b), (right, a)]):
            e['reason'] = 'chain_split'
            continue
        new_x, new_y = np.r_[left, b], np.r_[right, a]
        if any((np.diff(view.frame[z]) <= 0).any() or (np.diff(view.ts[z]) <= 0).any() for z in (new_x, new_y)):
            e['reason'] = 'overlap'
            continue
        trial = rows[np.r_[new_x, new_y]].with_columns(
            track_id=pl.Series(np.repeat([x, y], [len(new_x), len(new_y)]), dtype=pl.Int32)
        )
        audit = audit_steps(project_tracks(trial.sort('frame_id', 'track_id'), venue), venue.max_physical_speed)
        if audit.invalid or audit.jumps:
            e['reason'] = 'path_rejected'
            continue
        paths[x], paths[y] = new_x, new_y
        ids[a], ids[b] = y, x
        touched.update((x, y))
        e.update(reason='accepted', result_ids=[x, y])
    return _materialize(view, rows, paths, ids, touched)


def _reassign_fragments(view, rows, ids, touched):
    """Split provenance at each owner change, without inferring any roles."""
    # Source fragments are immutable up to the cut. Only split a fragment
    # that actually has observations on both sides of the new boundary.
    fragment = view.frag.copy()
    reasons = rows['split_reason'].to_list()
    fresh = int(max(fragment.max(), ids.max())) + 1
    for tid in sorted(touched):
        z = view.seq[tid]
        for part in np.split(z, np.flatnonzero((np.diff(ids[z]) != 0) | (np.diff(view.frag[z]) != 0)) + 1):
            if view.rank[part[0]] and view.frag[part[0]] == view.frag[z[view.rank[part[0]] - 1]]:
                fragment[part] = fresh
                fresh += 1
                reasons[part[0]] = 'switch_repair'
    return rows.with_columns(
        track_id=pl.Series(ids),
        fragment_id=pl.Series(fragment),
        split_reason=pl.Series(reasons, dtype=pl.String),
    )


def _materialize(view, rows, paths, ids, touched):
    """Publish validated changes together and preserve fragment provenance."""
    if not touched:
        return rows
    teams, roles = rows['team'].to_numpy().copy(), rows['role'].to_numpy().copy()
    for tid in sorted(touched):
        # Carry the automatic labels of the dominant clean segment.
        if tid not in paths:  # V37 may absorb the entire path into another ID.
            continue
        q = paths[tid]
        parts = np.split(q, np.flatnonzero(np.diff(view.ids[q])) + 1)
        anchor = max(parts, key=lambda u: (int(view.clean[u].sum()), len(u)))[0]
        teams[q], roles[q] = teams[anchor], roles[anchor]
    return _reassign_fragments(view, rows, ids, touched).with_columns(
        team=pl.Series(teams, dtype=pl.String),
        role=pl.Series(roles, dtype=pl.String),
    )


def repair_switches(rows, venue, xy, features, witnesses):
    """Score on frozen paths, then apply each exchange atomically in time order."""
    if rows.is_empty() or features is None or venue.H is None:
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    view = _Paths(rows, xy[order], features.aligned(order))
    journal = _proposals(view, {name: w[order] for name, w in witnesses.items()}, venue)
    return _apply(view, rows, venue, journal), journal
