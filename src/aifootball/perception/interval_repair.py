"""V36. Compare alternative exits on frozen paths and apply disjoint changes atomically.

Each proposal exchanges two continuations, optionally exchanging them back at a
second verified cut. Clothing is measured independently on each clean segment.
"""

from collections import defaultdict

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import TOUCHLINE_M
from aifootball.perception.reciprocal_switches import contact_peaks
from aifootball.perception.switch_repair import _Cut, _materialize, _Paths, _transitions
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps


def _candidates(view, witnesses, venue):
    """Test fragment starts, tracker disagreements and synchronized cuts near a contact."""
    t = view.ts
    ids = view.ids
    xy = view.xy
    result = defaultdict(set)
    # An emerging path or a fragment boundary can reveal a missed exit.
    for right, q in view.seq.items():
        if t[q[-1]] - t[q[0]] < 0.22:
            continue
        for j in np.r_[0, np.flatnonzero(np.diff(view.frag[q])) + 1]:
            if t[q[-1]] - t[q[j]] < 0.22:
                continue
            first = q[j]
            stamp = t[first]
            if not np.isfinite(xy[first]).all():
                continue
            lo, hi = np.searchsorted(t, [stamp - 1.00001, stamp])
            z = np.arange(lo, hi)
            dt = stamp - t[z]
            dist = np.linalg.norm(xy[z] - xy[first], axis=1)
            ok = z[(dist <= 2.8) & (dist <= venue.max_physical_speed * dt + POSITION_TOLERANCE_M)]
            for left in np.unique(ids[ok]):
                if left == right:
                    continue
                a = view.seq[left]
                if t[a[-1]] - stamp < 0.11 or stamp - t[a[0]] < 0.24:
                    continue
                for prev in ok[ids[ok] == left]:
                    i = view.rank[prev] + 1
                    if t[prev] - t[a[0]] < 0.20 or t[a[i]] < stamp - 0.5:
                        continue
                    if j and (t[q[j - 1]] >= t[a[i]] or t[a[i]] - t[q[j - 1]] > 1):
                        continue
                    result[_Cut(int(left), right, int(i), int(j))].add('split' if j else 'start')
    # Auxiliary runs may disagree about the exact frame. Search nearby
    # synchronized cuts, keeping both projected steps feasible.
    peaks = defaultdict(list)
    for name, witness in sorted(witnesses.items()):
        for i, j in _transitions(ids, t, witness):
            a, b = int(ids[i]), int(ids[j])
            if view.rank[i] + 1 >= len(view.seq[a]):
                continue
            result[_Cut(a, b, int(view.rank[i]) + 1, int(view.rank[j]))].add(name)
            peaks[tuple(sorted([a, b]))].append((t[i], name))
    for a, b, us in contact_peaks(ids, view.frame, np.rint(t * 1e6).astype('int64'), view.box):
        peaks[a, b].append((us / 1e6, 'peak'))
    for (left, right), times in peaks.items():
        z, q = view.seq[left], view.seq[right]
        for peak, _ in times:
            lo, hi = np.searchsorted(t[z], [peak - 0.45, peak + 0.51])
            if hi == lo:
                continue
            ia = np.arange(max(3, lo), min(hi, len(z) - 3))
            ib = np.searchsorted(t[q], t[z[ia]])
            ok = (ib >= 3) & (ib < len(q) - 3)
            ia, ib = ia[ok], ib[ok]
            if not len(ia):
                continue
            li, lj, ri, rj = z[ia - 1], q[ib - 1], z[ia], q[ib]
            dt1 = t[rj] - t[li]
            dt2 = t[ri] - t[lj]
            speed = venue.max_physical_speed
            r1 = np.linalg.norm(xy[li] - xy[rj], axis=1) / (POSITION_TOLERANCE_M + speed * dt1)
            r2 = np.linalg.norm(xy[lj] - xy[ri], axis=1) / (POSITION_TOLERANCE_M + speed * dt2)
            cost = np.maximum(r1, r2) + np.abs(t[ri] - peak) * 0.8
            rank = np.flatnonzero((r1 <= 1) & (r2 <= 1) & (dt1 <= 1) & (dt2 <= 1) & (dt1 > 0) & (dt2 > 0))
            for k in rank[np.argsort(cost[rank], kind='stable')[:2]]:
                result[_Cut(left, right, int(ia[k]), int(ib[k]))].add('sync')
    return result


def _evidence(view, kit_samples, cut, venue, witnesses):
    """Order throughout is A, B, A continuation, B continuation. Missing profiles never vote."""
    t = view.ts
    a, b, h, d = view.parts(cut)
    if min(len(a), len(h), len(d)) < 3 or 0 < len(b) < 3:
        return
    before = min(t[a[0]], t[b[0]]) if len(b) else t[a[0]]
    after = max(t[h[0]], t[d[0]])
    if after - before > 1.1 or t[h[-1]] - after < 0.10 or t[d[-1]] - after < 0.1:
        return
    pairs = [(a, d)] + ([(b, h)] if len(b) else [])
    steps = []
    for x, y in pairs:
        i, j = x[0], y[0]
        dt = t[j] - t[i]
        if not (0 < dt <= min(venue.max_gap_s, 1.00001)) or view.frame[i] >= view.frame[j]:
            return
        pts = view.xy[[i, j]]
        if not np.isfinite(pts).all():
            return
        reach = float(np.linalg.norm(pts[0] - pts[1]) / (venue.max_physical_speed * dt + POSITION_TOLERANCE_M))
        if reach > 1:
            return
        if venue.bench is None:
            near = pts[:, 1].max() <= TOUCHLINE_M or pts[:, 1].min() >= venue.width_m - TOUCHLINE_M
        else:
            lo, hi, side = venue.bench
            near = any(lo <= px <= hi and abs(py - side) <= 1.2 for px, py in pts)
        if near:
            return
        steps.append((float(dt), reach))

    def segment(z, pre):
        if not len(z):
            return []
        q = z[:65]
        rel = (t[q] - (before if pre else after)) * (-1 if pre else 1)
        return q[(rel >= 0) & (rel < 1.6) & view.clean[q]][:18]

    parts = (a, b, h, d)
    clean = [segment(z, k < 2) for k, z in enumerate(parts)]
    profiles = [np.median(kit_samples[ix], axis=0) if len(ix) else None for ix in clean]

    def dist(i, j):
        if profiles[i] is None or profiles[j] is None:
            return [-1, -1]
        return [round(float(d), 2) for d in np.linalg.norm(profiles[i] - profiles[j], axis=2).mean(axis=1)]

    # All three comparisons use the same order: original A, original B,
    # exchanged A, exchanged B. The last kit pair measures exit separation.
    assignments = ((0, 2), (1, 3), (0, 3), (1, 2))
    transitions = [(parts[i], parts[j]) for i, j in assignments]
    kit = [dist(i, j) for i, j in assignments] + [dist(2, 3)]

    def support(x, y):
        if len(x) < 2 or len(y) < 2:
            return 0
        return sum(
            int(
                z[x[0]] >= 0
                and z[x[0]] == z[y[0]]
                and np.sum(z[x[:8]] == z[x[0]]) >= 3
                and np.sum(z[y[:8]] == z[x[0]]) >= 3
            )
            for z in witnesses.values()
        )

    votes = [support(x, y) for x, y in transitions]

    def geom(x, y):
        q = view.geometry(x, y)
        return round(q['error_m'], 3) if q and np.isfinite(q['error_m']) else None

    errors = [geom(x, y) if len(x) else None for x, y in transitions]
    return dict(
        left_id=cut.left,
        right_id=cut.right,
        i=cut.i,
        j=cut.j,
        at=float(t[a[0]]),
        start=float(before),
        stop=float(after),
        frames=[int(view.frame[z[0]]) if len(z) else None for z in parts],
        steps=steps,
        clean=[len(z) for z in clean],
        kit=kit,
        votes=votes,
        errors=errors,
        raw=[int(view.raw[z[0]]) if len(z) else None for z in parts],
        frag=[int(view.frag[z[0]]) if len(z) else None for z in parts],
        old=[float(t[h[0]] - t[a[0]]), float(t[d[0]] - t[b[0]]) if len(b) else 0],
        duration=[round(float(abs(t[z[-1]] - t[z[0]])), 3) if len(z) else 0 for z in parts],
    )


def _emergence(e):
    """One new ID and two persistent, different exits."""
    a, _, c, d = e['raw']
    direct, _, cross, _ = e['votes']
    old, _, new, _, sep = e['kit']
    t0, _, t2, _ = e['errors']
    gap, reach = e['steps'][0]
    # Avoid stranding the second player after a simultaneous dropout.
    # Longer gaps need a reciprocal assignment with two established paths.
    if gap > 0.5:
        return
    if min(e['clean'][0], *e['clean'][2:]) < 5 or min(e['duration'][0], *e['duration'][2:]) < 0.5:
        return
    shirt, shorts = old[0] - new[0], old[1] - new[1]
    if a == d:
        if (
            c != a
            and cross >= 4
            and direct == 0
            and gap <= 0.10
            and reach < 0.3
            and t2 < min(0.35, t0)
            and shirt + shorts >= -6
        ):
            return 'raw_consensus'
        return
    if reach > 0.65:
        return
    if e['old'][0] >= 0.75 and not direct and gap < 0.5 and sum(old) - sum(new) > 5 and sum(new) < 25 and t2 < t0 + 0.2:
        return 'earlier_exit'
    if (
        gap <= 0.12
        and t2 <= 0.2
        and reach < 0.13
        and shirt >= 9
        and sep[0] >= 30
        and sum(new) < 35
        and sum(old) > sum(new)
    ):
        return 'close_exit'
    if cross >= 2 and shorts > 14 and shirt >= 0 and new[1] <= 14 and t2 < 0.8:
        return 'shorts_consensus'
    # Without supporting tracker votes, require longer clean profiles.
    if min(e['duration'][0], *e['duration'][2:]) < 1.2 or min(e['clean'][0], *e['clean'][2:]) < 8:
        return
    if shirt >= 20 and shorts >= -4 and new[0] <= 27 and sep[0] >= 28 and (t2 < 0.8 or t2 <= t0):
        return 'shirt'
    if shorts > 14 and shirt >= -3 and new[1] <= 14 and t2 < 0.8 and new[0] <= 25 and max(sep) >= 25 and sum(sep) >= 45:
        return 'shorts'
    if (
        max(new) <= 32
        and shorts >= 13
        and old[1] >= 30
        and sep[1] >= 27
        and sep[0] >= 30
        and shirt >= -10
        and t2 < 0.65
    ):
        return 'both_regions'


def _exchange(e):
    """Two active IDs. Check the effect on both players before replacing either exit."""
    direct_a, direct_b, cross_a, cross_b = e['votes']
    t0, t1, t2, t3 = e['errors']
    old, other, new, second, sep = e['kit']
    reach = max(v[1] for v in e['steps'])
    gap = max(v[0] for v in e['steps'])
    if min(e['duration'][2:]) < 0.6:
        return
    # Color alone cannot replace a link already made between fragments.
    if min(e['clean']) >= 5:
        if (
            e['frag'][:2] == e['frag'][2:]
            and min(sum(old) - sum(new), sum(other) - sum(second)) > 15
            and max(sum(new), sum(second)) < 28
        ):
            return 'mutual_kit'
        if (
            min(e['old']) >= 0.3
            and max(e['old']) >= 0.48
            and max(t2, t3) < 0.65
            and t0 + t1 - t2 - t3 > 0.7
            and sum(old) + sum(other) > sum(new) + sum(second) + 14
            and max(new[0], second[0]) < 13
        ):
            return 'mutual_motion'
    if max(direct_a, direct_b) > 1 or min(cross_a, cross_b) < 2 or reach > 0.35 or gap < 0.3:
        return
    if min(cross_a, cross_b) >= 3 and t0 + t1 - t2 - t3 > 0.25 and sum(sep) > 40 and max(t2, t3) < 0.6:
        return 'mutual_consensus'
    if (
        max(e['clean'][:2]) == 0
        and min(e['clean'][2:]) >= 8
        and sum(sep) > 55
        and cross_a + cross_b >= 5
        and max(t2, t3) < 1.0
        and reach < 0.25
    ):
        return 'hidden_approach'


def _proof(e):
    if e['errors'][0] is None or e['errors'][2] is None:
        return
    if not e['j']:
        return _emergence(e)
    if None not in e['errors']:
        return _exchange(e)


def _interval(start, end):
    """A raw path was diverted for a short interval. Require evidence on both cuts."""
    a, _, c, d = start['raw']
    if a != d or c == d or start['j'] or start['votes'][2] < 2 or start['steps'][0][0] > 0.14:
        return False
    if not 0.2 < end['start'] - start['at'] < 1.4 or min(end['i'] - start['i'], end['j']) < 3:
        return False
    if end['raw'] != [c, d, c, d] or max(end['votes'][:2]) > 1 or sum(end['votes'][2:]) < 4:
        return False
    if min(end['duration'][2:]) < 0.6 or min(end['clean'][2:]) < 5 or sum(end['kit'][4]) < 50:
        return False
    if max(s[1] for s in end['steps']) > 0.4 or None in end['errors']:
        return False
    return max(end['errors'][2:]) < 0.8 and (
        min(end['votes'][2:]) >= 3 or start['votes'][2] >= 4 and max(end['votes'][2:]) >= 3
    )


def _proposals(view, kit, witnesses, venue):
    by_pair = defaultdict(list)
    for cut, names in _candidates(view, witnesses, venue).items():
        e = _evidence(view, kit, cut, venue, witnesses)
        if e is not None:
            e['names'] = sorted(names)
            by_pair[cut.left, cut.right].append(e)
    result = []
    for pair in sorted(by_pair):
        choices = by_pair[pair]
        for e in choices:
            proof = _proof(e)
            if not e['j'] and e['raw'][0] == e['raw'][3] and e['errors'][2] is not None:
                exits = [q for q in choices if _interval(e, q)]
                if exits:
                    end = min(exits, key=lambda q: (-sum(q['votes'][2:]), sum(q['errors'][2:]), q['i'], q['j']))
                    proof = 'bounded'
                    e = dict(e, until_i=end['i'], until_j=end['j'], exit=end.copy())
            if not proof:
                continue
            # A clipped incoming detection may contain only a head or sleeve.
            if not e['j'] and proof != 'bounded':
                first = view.seq[e['right_id']][0]
                if min(view.box[first, :2]) <= 1:
                    continue
            # Break ties in favor of a short step and a small prediction residual.
            score = 2 * sum(e['votes'][2:]) - e['errors'][2] - 2 * e['steps'][0][0] - max(v[1] for v in e['steps'])
            result.append(dict(e, proof=proof, score=round(score, 6), reason='proposed'))
    return sorted(
        result,
        key=lambda e: (e['proof'] != 'bounded', -e['score'], e['at'], e['left_id'], e['right_id'], e['i'], e['j']),
    )


def _path_problem(view, rows, venue, event, new_paths):
    for path in new_paths:
        if np.any(np.diff(view.frame[path]) <= 0) or np.any(np.diff(view.ts[path]) <= 0):
            return 'overlap'
        raw = view.raw[path]
        runs = raw[np.r_[True, raw[1:] != raw[:-1]]]
        if len(np.unique(runs)) != len(runs):
            return 'chain_split'
    if event['raw'][0] == event['raw'][3]:
        # Only undo an earlier split for consecutive observations of that raw path.
        if event['proof'] not in ('raw_consensus', 'bounded'):
            return 'chain_split'
        seq = np.flatnonzero(view.raw == event['raw'][0])
        i = event['i']
        if np.diff(np.searchsorted(seq, new_paths[0][i - 1 : i + 1]))[0] != 1:
            return 'chain_split'
    if event['j'] and event['raw'][1] == event['raw'][2]:
        return 'chain_split'
    trial = rows[np.concatenate(new_paths)].with_columns(
        track_id=pl.Series(np.repeat([event['left_id'], event['right_id']], list(map(len, new_paths))), dtype=pl.Int32)
    )
    audit = audit_steps(project_tracks(trial.sort('frame_id', 'track_id'), venue), venue.max_physical_speed)
    if audit.invalid or audit.jumps:
        return 'path_rejected'


def _apply(view, rows, venue, journal, previous):
    ids = view.ids.copy()
    paths = view.seq.copy()
    touched = set()
    prior = [e for e in previous if e['reason'] == 'accepted']
    for e in journal:
        x, y = e['left_id'], e['right_id']
        if x in touched or y in touched:
            e['reason'] = 'competing_cut'
            continue
        if any(
            {x, y}.intersection(q['result_ids']) and e['start'] - 1.4 <= q['at'] <= e.get('exit', e)['stop'] + 1.4
            for q in prior
        ):
            e['reason'] = 'prior_repair'
            continue
        a, b = paths[x], paths[y]
        i, j = e['i'], e['j']
        u, v = e.get('until_i', len(a)), e.get('until_j', len(b))
        first, second = np.r_[a[:i], b[j:v], a[u:]], np.r_[b[:j], a[i:u], b[v:]]
        reason = _path_problem(view, rows, venue, e, (first, second))
        if reason:
            e['reason'] = reason
            continue
        paths[x], paths[y] = first, second
        ids[first], ids[second] = x, y
        touched.update((x, y))
        e.update(reason='accepted', result_ids=[x, y])
    return _materialize(view, rows, paths, ids, touched)


def repair_intervals(rows, venue, xy, features, witnesses, kit, previous):
    """Align the auxiliary data exactly once after the preceding association pass."""
    if rows.is_empty() or features is None or venue.H is None or kit is None:
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    view = _Paths(rows, xy[order], features.aligned(order))
    journal = _proposals(view, kit[order], {name: w[order] for name, w in witnesses.items()}, venue)
    return _apply(view, rows, venue, journal, previous), journal
