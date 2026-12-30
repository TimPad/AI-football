"""Chronological, one-to-one assignment for automatic stitching and review.

OVERLAP_S is retained only for old packages and human confirmations.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching

from aifootball.state.quality import POSITION_TOLERANCE_M

MAX_GAP_S = 20.0
OVERLAP_S = 1.0
TOUCHLINE_M = 0.6
VMAX_MS = 10.0
CUT = 12.0
MARGIN = 2.0


@dataclass(frozen=True)
class Track:
    track_id: int
    team: str | None
    role: str
    t0: float
    t1: float
    p0: np.ndarray
    p1: np.ndarray
    v0: np.ndarray | None = None
    v1: np.ndarray | None = None
    color0: np.ndarray | None = None
    color1: np.ndarray | None = None
    reid0: np.ndarray | None = None
    reid1: np.ndarray | None = None
    source: int | None = None
    entry: bool = True
    exit: bool = True
    first_frame: int | None = None
    last_frame: int | None = None


def endpoint(ts, xy, first):
    """Fit the last contiguous observations at the timestamp of the endpoint."""
    if not first:
        ts, xy = ts[::-1], xy[::-1]
    t = ts - ts[0]
    n = int(np.searchsorted(abs(t), 0.4, side='right'))
    invalid = np.flatnonzero(~np.isfinite(xy[:n]).all(axis=1))
    if len(invalid):
        n = int(invalid[0])
    gaps = np.flatnonzero(abs(np.diff(t[:n])) > 0.2)
    if gaps.size:
        n = int(gaps[0] + 1)
    if n < 3 or abs(t[n - 1]) < 0.075:
        return xy[0], None
    # Median of pair slopes, excluding very short, noisy baselines.
    i, j = np.triu_indices(n, 1)
    keep = abs(t[j] - t[i]) >= 0.06
    i, j = i[keep], j[keep]
    v = np.median((xy[j] - xy[i]) / (t[j] - t[i])[:, None], axis=0)
    if np.linalg.norm(v) > 12:
        return xy[0], None
    pos = np.median(xy[:n] - t[:n, None] * v, axis=0)
    if np.linalg.norm(pos - xy[0]) > 0.65:
        return xy[0], None
    return pos, v


def track_ends(state):
    if 'interpolated' in state.columns:
        state = state.filter(~pl.col('interpolated'))
    out = {}
    for (tid,), g in state.sort('track_id', 'ts').partition_by('track_id', as_dict=True).items():
        if len(g) < 3 or g['role'].n_unique() != 1 or g['team'].n_unique() != 1:
            continue
        role, team = g['role'][0], g['team'][0]
        if role not in ('player', 'goalkeeper') or team not in ('A', 'B'):
            continue
        ts = g['ts'].to_numpy()
        xy = g.select('x_m', 'y_m').to_numpy()
        if not np.isfinite(ts).all() or not np.isfinite(xy).all() or np.any(np.diff(ts) <= 0):
            continue
        p0, v0 = endpoint(ts, xy, True)
        p1, v1 = endpoint(ts, xy, False)
        out[tid] = Track(
            tid,
            team,
            role,
            float(ts[0]),
            float(ts[-1]),
            p0,
            p1,
            v0,
            v1,
            first_frame=g['frame_id'][0] if 'frame_id' in g.columns else None,
            last_frame=g['frame_id'][-1] if 'frame_id' in g.columns else None,
        )
    return out


def evaluate_pair(a, b, width_m, *, max_gap=MAX_GAP_S, speed=VMAX_MS, automatic=False, bench=None):
    gap = b.t0 - a.t1
    e = {'from': a.track_id, 'to': b.track_id, 'end_s': a.t1, 'start_s': b.t0, 'gap_s': gap}
    if not 0 < gap <= max_gap or (
        a.last_frame is not None and b.first_frame is not None and b.first_frame <= a.last_frame
    ):
        return dict(e, reason='time')
    if a.role != b.role or a.role not in ('player', 'goalkeeper'):
        return dict(e, reason='role')
    if a.team != b.team or a.team not in ('A', 'B'):
        return dict(e, reason='team')
    if a.source is not None and a.source == b.source:
        return dict(e, reason='split')
    if not a.exit or not b.entry:
        return dict(e, reason='outside')
    delta = b.p0 - a.p1
    d = float(np.linalg.norm(delta))
    if not np.isfinite(d):
        return dict(e, reason='invalid_geometry')
    e['distance_m'] = d
    e['limit_m'] = speed * gap + POSITION_TOLERANCE_M
    if d > e['limit_m']:
        return dict(e, reason='speed')
    # Without a marked substitution zone, guard either touchline.
    ys = a.p1[1], b.p0[1]
    if bench is None:
        near = max(ys) <= TOUCHLINE_M or min(ys) >= width_m - TOUCHLINE_M
    else:
        lo, hi, side = bench
        near = any(lo <= p[0] <= hi and abs(p[1] - side) <= 1.2 for p in (a.p1, b.p0))
    if near:
        return dict(e, reason='substitution')
    if automatic and (a.color1 is None or b.color0 is None):
        return dict(e, reason='no_clean_sample')
    lab = 0.0
    if a.color1 is not None and b.color0 is not None:
        lab = float(np.linalg.norm((a.color1 - b.color0) * [0.5, 1, 1]))
        e['lab'] = lab
        if lab > 29:
            return dict(e, reason='appearance')
    sim = None
    if a.reid1 is not None and b.reid0 is not None:
        sim = float(np.clip(a.reid1 @ b.reid0, -1.0, 1.0))
        e['reid_cosine'] = sim
        if sim < 0.38:
            return dict(e, reason='reid')
    # Bidirectional prediction. Uncertainty grows during a loss of contact.
    errors = []
    for name, v in [('forward_m', a.v1), ('backward_m', b.v0)]:
        if v is not None:
            e[name] = float(np.linalg.norm(delta - v * gap))
            errors.append(e[name])
    uncertainty = 0.48 + 1.6 * gap + 2 * gap**2
    prediction = float(np.mean(errors)) if errors else d
    angle = 0.0
    if a.v1 is not None and b.v0 is not None and min(np.linalg.norm(a.v1), np.linalg.norm(b.v0)) > 1.5:
        angle = 1.0 - float(np.clip(a.v1 @ b.v0 / (np.linalg.norm(a.v1) * np.linalg.norm(b.v0)), -1.0, 1.0))
    motion = prediction / uncertainty + 0.55 * angle / (1 + gap)
    if automatic:
        parts = {
            'position': 0.20 * d / (0.7 + 3.0 * gap),
            'prediction': 0.30 * motion,
            'color': 0.22 * lab / 19,
            'reid': 0.28 * (1 - sim) / 0.42 if sim is not None else 0.14,
            'gap': 0.10 * gap,
        }
    else:
        parts = {'position': d, 'prediction': min(motion, 3.0), 'gap': 0.4 * gap}
    return dict(
        e, reason='candidate', motion=motion, prediction_m=prediction, components=parts, cost=sum(parts.values())
    )


def _matching(component, cut, exclude=None):
    """Minimum assignment within a connected conflict, including private dummy columns."""
    left = {i: k for k, i in enumerate(sorted({i for i, j in component}))}
    right = {j: k for k, j in enumerate(sorted({j for i, j in component}))}
    # Zero in sparse graphs means absent. Offset every option equally.
    graph = [(left[i], right[j], e['cost'] + 1.0) for (i, j), e in component.items() if (i, j) != exclude]
    graph.extend((i, len(right) + i, cut + 1.0) for i in range(len(left)))
    rr, cc, vv = zip(*graph, strict=True)
    matrix = csr_matrix((vv, (rr, cc)), shape=(len(left), len(right) + len(left)))
    rows, cols = min_weight_full_bipartite_matching(matrix)
    lhs, rhs = list(left), list(right)
    chosen = {(lhs[i], rhs[j]) for i, j in zip(rows, cols, strict=True) if j < len(right)}
    return chosen, float(matrix[rows, cols].sum()) - len(left)


def _components(candidates, n):
    # Starts and ends are separate nodes. A middle fragment can have both links.
    src, dst = zip(*candidates, strict=True)
    graph = csr_matrix((np.ones(len(src)), (src, np.asarray(dst) + n)), shape=(2 * n, 2 * n))
    _, labels = connected_components(graph, directed=False)
    parts = defaultdict(dict)
    for pair, event in candidates.items():
        parts[labels[pair[0]]][pair] = event
    return parts.values()


def solve(tracks, width_m, *, max_gap=MAX_GAP_S, speed=VMAX_MS, automatic=False, bench=None, min_gap=0.0):
    """Sparse linear assignment. One private no-match column for each end."""
    ordered = sorted(tracks.values(), key=lambda t: (t.t0, t.track_id))
    starts = [a.t0 for a in ordered]
    n = len(ordered)
    if n < 2:
        return {}, []
    cut, margin = (0.88, 0.105) if automatic else (CUT, MARGIN)
    events = []
    candidates = {}
    for i, a in enumerate(ordered):
        lower = bisect_right(starts, a.t1 + min_gap)
        for j in range(lower, bisect_right(starts, a.t1 + max_gap)):
            b = ordered[j]
            e = evaluate_pair(a, b, width_m, max_gap=max_gap, speed=speed, automatic=automatic, bench=bench)
            events.append(e)
            if 'cost' not in e:
                continue
            cost = e['cost']
            if cost >= cut:
                e['reason'] = 'no_match'
                continue
            candidates[i, j] = e
    return assign_candidates(ordered, candidates, cut, margin), events


def assign_candidates(ordered, candidates, cut, margin):
    """Solve a prefiltered graph indexed by positions in ordered, recording every decision in place."""
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for (i, j), event in candidates.items():
        outgoing[i].append((event['cost'], j))
        incoming[j].append((event['cost'], i))
    if not candidates:
        return {}
    links = {}
    for component in _components(candidates, len(ordered)):
        if len(component) == 1:
            chosen = set(component)
            best = next(iter(component.values()))['cost']
        else:
            chosen, best = _matching(component, cut)
        for (i, j), e in component.items():
            rivals = [(v, i, k) for v, k in outgoing[i] if k != j] + [(v, k, j) for v, k in incoming[j] if k != i]
            rival = min(rivals, default=None)
            e['rival_cost'] = None if rival is None else rival[0]
            if rival is not None:
                e['rival'] = [ordered[rival[1]].track_id, ordered[rival[2]].track_id]
            e['unmatched_cost'] = cut
            if (i, j) not in chosen:
                e['reason'] = 'competing'
                continue
            # Re-solve without this edge. A locally cheaper rival may leave a
            # different player unmatched, so compare entire assignments.
            alternative = cut if rival is None else _matching(component, cut, exclude=(i, j))[1]
            e['assignment_margin'] = alternative - best
            if rival is not None and e['assignment_margin'] < margin:
                e['reason'] = 'ambiguous'
                continue
            e['reason'] = 'accepted'
            links[ordered[i].track_id] = (ordered[j].track_id, e['cost'])
    return links


def link_cost(a, b, width_m):
    return evaluate_pair(a, b, width_m).get('cost')


def link_tracks(tracks, width_m):
    return solve(tracks, width_m)[0]


def chains(tracks, links):
    has_prev = {nxt for nxt, _ in links.values()}
    if len(has_prev) != len(links):
        raise ValueError('Multiple predecessors')
    seen = set()
    for start in sorted(set(tracks) - has_prev):
        chain, joins, tid = [start], [], start
        seen.add(start)
        sources = {tracks[start].source}
        while tid in links:
            nxt, c = links[tid]
            a, b = tracks[tid], tracks[nxt]
            if nxt in seen or b.t0 <= a.t1 or a.team != b.team or a.role != b.role:
                raise ValueError('Invalid identity path')
            seen.add(nxt)
            if b.source is not None and b.source in sources:
                yield chain, joins
                chain, joins, sources = [nxt], [], set()
            else:
                joins.append({'from': tid, 'to': nxt, 'cost': round(float(c), 6)})
                chain.append(nxt)
            sources.add(b.source)
            tid = nxt
        yield chain, joins
    if seen != set(tracks):
        raise ValueError('Cycle in identity graph')


def _reviewable(tracks, fragments, journal):
    """Do not undo a split (even transitively) or use a clipped period as an endpoint."""
    owners = defaultdict(set)
    sources = defaultdict(list)
    for row in fragments:
        owners[row['raw_track_id']].add(row['track_id'])
        sources[row['track_id']].append(row)
    for tid, track in tracks.items():
        rows = sources[tid]
        split = any(len(owners[r['raw_track_id']]) > 1 for r in rows)
        clipped = any(
            r.get('start_s', track.t0) < track.t0 - 1e-5
            or r.get('end_s', track.t1) > track.t1 + 1e-5
            or (track.first_frame is not None and r['first_frame'] < track.first_frame)
            or (track.last_frame is not None and r['last_frame'] > track.last_frame)
            for r in rows
        )
        if split or clipped or not rows:
            if journal is not None:
                journal.append({'track_id': tid, 'reason': 'split' if split else 'clipped' if clipped else 'no_source'})
            continue
        yield tid, track


def track_groups(state, width_m, known=None, *, min_gap=0.0, speed=VMAX_MS, bench=None, fragments=None, journal=None):
    tracks = track_ends(state)
    if known is not None:
        tracks = {i: t for i, t in tracks.items() if i in known}
    if fragments is not None:
        tracks = dict(_reviewable(tracks, fragments, journal))
    links, events = solve(tracks, width_m, min_gap=min_gap, speed=speed, bench=bench)
    if journal is not None:
        journal.extend(events)
    return [{'track_ids': c, 'links': j} for c, j in chains(tracks, links) if len(c) > 1]
