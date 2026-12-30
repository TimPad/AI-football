"""Conservative recovery passes on complete, immutable paths."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import Track, assign_candidates, endpoint, evaluate_pair
from aifootball.perception.label_repair import NEIGHBORS, LabelEvidence, check_bridges, consistent_labels
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps

# Seconds. Only extend the visual window *inside* the terminal fragment.
PROFILE_WINDOW = 3.0
MIN_SUPPORT = 0.24
UNMATCHED_COST = 0.88
ASSIGNMENT_MARGIN = 0.105
STATIONARY_SPEED = 1.0  # m/s
ACCELERATION_ALLOWANCE = 8.0  # m/s², heuristic for short gaps between slow endpoints
REVISIT = frozenset({'appearance', 'no_clean_sample', 'no_match', 'competing', 'ambiguous'})


@dataclass(frozen=True)
class _Tip:
    clean: int
    delay: float
    colors: np.ndarray
    vector: np.ndarray | None
    samples: int
    rivals: np.ndarray | None


def _descriptor(indices, features, limit=12):
    _, v = features.take(indices)
    if len(v) < 2:
        return None, len(v)
    v = v[:limit]
    avg = v.mean(axis=0)
    norm = np.linalg.norm(avg)
    return (avg / norm if norm >= 0.70 else None), len(v)


class _Profiles:
    """All arrays indexed by capture time. Descriptors remain tied to detector rows."""

    def __init__(self, rows, xy, features):
        self.ids = rows['track_id'].to_numpy()
        self.frag = rows['fragment_id'].to_numpy()
        self.ts = rows['ts'].to_numpy()
        self.clean = rows['visibility'].to_numpy() == 'clean'
        self.lab = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy() * [0.5, 1, 1]
        self.xy = xy
        self.features = features
        self.tips = {}

    def _rivals(self, k, side):
        # Even a continuous neighbour with no free endpoint can be a better
        # visual explanation. Include both teams and unclassified people.
        lo, hi = np.searchsorted(self.ts, self.ts[k] + np.array([-0.05, 1.3] if side == 1 else [-1.3, 0.05]))
        idx = np.arange(lo, hi)
        idx = idx[self.clean[idx] & (self.ids[idx] != self.ids[k])]
        rivals = []
        for tid in np.unique(self.ids[idx]):
            z = idx[self.ids[idx] == tid][::side]
            if not (np.linalg.norm(self.xy[z] - self.xy[k], axis=1) <= 5.0).any():
                continue
            v, _ = _descriptor(z[self.frag[z] == self.frag[z[0]]], self.features)
            if v is not None:
                rivals.append(v)
        return np.stack(rivals) if rivals else None

    def tip(self, seq, side):
        k = seq[0] if side == 1 else seq[-1]
        if (k, side) not in self.tips:
            ok = seq[
                self.clean[seq] & (self.frag[seq] == self.frag[k]) & (abs(self.ts[seq] - self.ts[k]) <= PROFILE_WINDOW)
            ][::side]
            vector, count = _descriptor(ok, self.features)
            self.tips[k, side] = _Tip(
                len(ok),
                float(abs(self.ts[ok[0]] - self.ts[k])) if len(ok) else 0.0,
                self.lab[ok[:20]],
                vector,
                count,
                self._rivals(k, side),
            )
        return self.tips[k, side]

    def label_tips(self, a, b, e):
        left, right = self.tip(a, -1), self.tip(b, 1)
        if left.vector is None or right.vector is None:
            return left, right
        # Recheck weak profiles at a second scale. A close rival must be
        # resolved locally. A longer history can accidentally match another
        # player who occupied that track before a crossing.
        sim = float(left.vector @ right.vector)
        if not 0.74 <= sim < 0.90:
            return left, right
        rival = _competitor(left, right)
        if sim >= 0.80 and (rival is None or not sim <= rival <= sim + 0.03):
            return left, right
        windows = ((1.0, 6),) if sim >= 0.8 else ((1.0, 6), (3 * PROFILE_WINDOW, 36))
        for window, limit in windows:
            vectors = []
            for seq, side in ((a, -1), (b, 1)):
                k = seq[0] if side == 1 else seq[-1]
                z = seq[
                    self.clean[seq] & (self.frag[seq] == self.frag[k]) & (abs(self.ts[seq] - self.ts[k]) <= window)
                ][::side]
                vector, n = _descriptor(z, self.features, limit=limit)
                if vector is None:
                    break
                vectors.append((vector, n))
            if len(vectors) < 2:
                continue
            extended = float(vectors[0][0] @ vectors[1][0])
            revised = replace(left, vector=vectors[0][0]), replace(right, vector=vectors[1][0])
            competitor = _competitor(*revised)
            if competitor is not None and extended - competitor < (0.01 if sim >= 0.8 else 0.03):
                continue
            if extended >= max(0.82, sim + 0.025):
                e.update(local_cosine=sim, window_s=window, window_samples=[n for _, n in vectors])
                return revised
        return left, right


def _competitor(left, right):
    rivals = [
        float(np.max(tip.rivals @ other.vector))
        for tip, other in [(left, right), (right, left)]
        if tip.rivals is not None
    ]
    return max(rivals, default=None)


def _score(e, a, b, left, right):
    e.update(clean=[left.clean, right.clean], descriptors=[left.samples, right.samples])
    if min(left.clean, right.clean) < 3:
        return 'no_clean_sample'
    if left.vector is None or right.vector is None:
        return 'no_reid'
    # Distant views on both sides of a long contact cannot establish which
    # player occupied the last occluded box with sparse ReID or conflicting labels.
    e['blind_s'] = left.delay + e['gap_s'] + right.delay
    if e['blind_s'] > PROFILE_WINDOW and ('evidence' in e or min(left.samples, right.samples) < 3):
        return 'stale_profile'
    lab = float(np.linalg.norm(np.median(left.colors, axis=0) - np.median(right.colors, axis=0)))
    sim = float(np.clip(left.vector @ right.vector, -1, 1))
    rival = _competitor(left, right)
    e.update(lab=lab, reid_cosine=sim, competitor_cosine=rival)
    margin = sim - (-1.0 if rival is None else rival)
    if e.get('corner') and (sim < 0.90 or margin < 0.15 or rival is None):
        return 'cropped'
    if sim < 0.76:
        return 'appearance'
    if (
        e.get('evidence') == 'consensus'
        and sim >= 0.86
        and margin >= 0.04
        and all(v.get(e['team'], 0) == NEIGHBORS for v in e['votes'])
    ):
        # A shirt near the crop boundary can have unreliable lightness.
        # Keep the chroma veto and require a decisive independent consensus.
        chroma = float(np.linalg.norm(np.median(left.colors[:, 1:], 0) - np.median(right.colors[:, 1:], 0)))
        e['chroma'] = chroma
        if lab <= 29 or (chroma <= 12 and sim >= 0.9 and margin >= 0.1):
            lab = max(chroma, 0.4 * lab)
    if lab > 29:
        # A player turning can expose two different colours. A large
        # discrepancy needs repeated compatible samples and a decisive ReID.
        distances = np.linalg.norm(left.colors[:, None] - right.colors[None, :], axis=2)
        q25 = float(np.quantile(distances, 0.25))
        e['lab_q25'] = q25
        if margin >= 0.10 and sim >= 0.83 and q25 <= 29 and (lab <= 50 or sim >= 0.92):
            lab = min(lab, (lab + q25) / 2)
        elif lab > 50 or (lab > 35 and sim < 0.88) or (e['gap_s'] > 0.7 and sim < 0.88 and margin < 0.10):
            return 'appearance'
    e['effective_lab'] = lab
    gap = e['gap_s']
    delta = b.p0 - a.p1
    error = e['prediction_m']
    if a.v1 is not None and b.v0 is not None:
        error = float(np.linalg.norm(delta - 0.5 * (a.v1 + b.v0) * gap))
    mid = error / (0.4 + gap + gap**2)
    d = e['distance_m'] / (0.65 + 3 * gap)
    pred = e['prediction_m'] / (0.48 + 1.6 * gap + 2 * gap**2)
    e.update(midpoint_m=error)
    if max(pred, d) > 1.65 or mid > 2.65:
        return 'motion'
    if a.v1 is not None and b.v0 is not None:
        # For two nearly stationary ends a sprint-speed gate alone allows
        # switching to a standing neighbour. Accelerating then braking over
        # equal halves of the gap contributes at most a * gap² / 4.
        speed = float(max(np.linalg.norm(a.v1), np.linalg.norm(b.v0)))
        if speed <= STATIONARY_SPEED:
            limit = POSITION_TOLERANCE_M + speed * gap + ACCELERATION_ALLOWANCE * gap**2 / 4
            # Suppress the extra veto within two independent foot-anchor tolerances.
            limit = max(limit, 2 * POSITION_TOLERANCE_M)
            if e['distance_m'] > limit:
                e.update(stationary_limit_m=limit, endpoint_speed_m_s=speed)
                return 'stationary_jump'
    if rival is not None and margin < 0.01:
        # A nearby lookalike is only tolerable when both endpoint fits
        # independently predict a short, unambiguous continuation.
        if (
            margin < -0.06
            or (e['blind_s'] > 2.0 and sim < 0.90)
            or rival >= 0.96
            or lab > 16
            or sim < 0.8
            or a.v1 is None
            or b.v0 is None
            or max(pred, mid, d) > 1.1
        ):
            return 'distractor'
        e['motion_tiebreak'] = True
    components = dict(
        position=0.14 * d,
        prediction=0.18 * pred,
        midpoint=0.09 * mid,
        color=0.16 * lab / 29,
        reid=0.28 * (1 - sim) / 0.3,
        gap=0.06 * gap,
    )
    e.update(components=components, cost=sum(components.values()))
    return 'candidate' if e['cost'] < UNMATCHED_COST else 'no_match'


def _apply(rows, venue, links, sources, proposals):
    """Commit a complete chain only if projection preserves all first-pass links."""
    parents = {b for b, _ in links.values()}
    mapping = {}
    chains = {}
    for root in sorted(set(links) - parents):
        path = [root]
        seen = set(sources[root])
        while path[-1] in links:
            tid = path[-1]
            nxt, _ = links[tid]
            if not seen.isdisjoint(sources[nxt]):
                proposals[tid, nxt]['reason'] = 'chain_split'
                seen.clear()
                path = []
            seen.update(sources[nxt])
            path.append(nxt)
            if len(path) > 1:
                mapping[nxt] = path[0]
                chains.setdefault(path[0], []).append(proposals[tid, nxt])
    # Assignment or a repeated raw source can cut one side of a bridge.
    # Roll back any incomplete bridge together with its dependent chain.
    for root, edges in list(chains.items()):
        counts = Counter(e['bridge'] for e in edges if 'bridge' in e)
        if any(n != 2 for n in counts.values()):
            for e in edges:
                e['reason'] = 'bridge_incomplete'
                del mapping[e['right_id']]
            del chains[root]
    if not mapping:
        return rows
    affected = rows.filter(pl.col('track_id').is_in(list(chains) + list(mapping)))

    def remap(df):
        return df.with_columns(pl.col('track_id').replace(mapping))

    audit = audit_steps(project_tracks(remap(affected), venue), venue.max_physical_speed)
    if audit.invalid:
        raise ValueError('Invalid recovered path')
    for root in {jump['track_id'] for jump in audit.jumps}:
        for e in chains[root]:
            e['reason'] = 'path_rejected'
            del mapping[e['right_id']]
    return remap(rows) if mapping else rows


def _boundary_risk(e, ts, raw, boxes, venue, i, j):
    # Reject cuts/replays: all neighbouring identities disappear together.
    before_bounds = np.searchsorted(ts, ts[i] + np.array([-0.25, 1.0e-5]))
    after_bounds = np.searchsorted(ts, ts[j] + np.array([-1.0e-5, 0.25]))
    before, after = set(raw[slice(*before_bounds)]), set(raw[slice(*after_bounds)])
    e['scene_support'] = [len(before), len(after), len(before & after)]
    if min(len(before), len(after)) >= 3 and before.isdisjoint(after):
        return 'scene_reset'
    if venue.frame_width and venue.frame_height:
        x1, _, x2, y2 = boxes[[i, j]].T
        side = (x1 <= 3) | (x2 >= venue.frame_width - 3)
        bottom = y2 >= venue.frame_height - 3
        # Foot anchoring is unreliable when only a head or shoulder remains.
        e['corner'] = bool((side & bottom).all())
        if bottom.any() and (side | bottom).all() and e['distance_m'] > 1.6:
            return 'cropped'
    return None


def recover_gaps(rows, venue, xy, features, events):
    """Only revisit soft rejections at free ends. No change to labels or existing links."""
    return _recover(rows, venue, xy, features, events)


def repair_labels(rows, venue, xy, features, events, inferred):
    """Third pass for automatically classified observations only."""
    return _recover(rows, venue, xy, features, events, inferred=inferred)


def _recover(rows, venue, xy, features, events, *, inferred=None):
    reasons = REVISIT if inferred is None else {'role', 'team'}
    if rows.is_empty() or not any(e['reason'] in reasons for e in events):
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    view = _Profiles(rows, xy[order], features.aligned(order))
    ids, ts, frag = view.ids, view.ts, view.frag
    boxes = rows.select('x1', 'y1', 'x2', 'y2').to_numpy()
    frames = rows['frame_id'].to_numpy()
    raw = rows['raw_track_id'].to_numpy()
    teams, roles = rows['team'].to_numpy(), rows['role'].to_numpy()
    sources = {}
    seq = {}
    tracks = {}
    first = {}
    last = {}
    indices = np.argsort(ids, kind='stable')
    for z in np.split(indices, np.flatnonzero(np.diff(ids[indices])) + 1):
        i, j = z[0], z[-1]
        if len(z) < 5 or ts[j] - ts[i] < MIN_SUPPORT - 1e-5:
            continue
        tid = int(ids[i])
        p0, v0 = endpoint(ts[z], view.xy[z], True)
        p1, v1 = endpoint(ts[z], view.xy[z], False)
        tracks[tid] = Track(
            tid,
            teams[i],
            roles[i],
            float(ts[i]),
            float(ts[j]),
            p0,
            p1,
            v0,
            v1,
            first_frame=int(frames[i]),
            last_frame=int(frames[j]),
        )
        seq[tid] = z
        sources[tid] = set(raw[z])
        first[int(frag[i])] = tid
        last[int(frag[j])] = tid
    ordered = sorted(tracks.values(), key=lambda x: (x.t0, x.track_id))
    pos = {t.track_id: i for i, t in enumerate(ordered)}
    journal = []
    proposals = {}
    graph = {}
    resolver = LabelEvidence(view, seq, sources, tracks, venue, inferred) if inferred is not None else None
    for prior in events:
        if prior['reason'] not in reasons:
            continue
        u, v = prior['from'], prior['to']
        if u not in last or v not in first:
            continue
        i, j = last[u], first[v]
        a, b = tracks[i], tracks[j]
        if (b.t0 - a.t1) * venue.target_fps <= 1.5 or i == j:
            continue
        evidence = {}
        event = {'from': u, 'to': v, 'left_id': i, 'right_id': j, 'previous': prior['reason']}
        if resolver is not None:
            gap = b.t0 - a.t1
            if gap > min(1.0, venue.max_gap_s):
                continue
            evidence.update(original_roles=[a.role, b.role], original_teams=[a.team, b.team])
            distance = float(np.linalg.norm(b.p0 - a.p1))
            if not sources[i].isdisjoint(sources[j]):
                reason = 'chain_split'
            elif not np.isfinite(distance):
                reason = 'invalid_geometry'
            elif distance > venue.max_physical_speed * gap + POSITION_TOLERANCE_M:
                reason = 'speed'
            else:
                left, right = view.label_tips(seq[i], seq[j], evidence)
                reason = resolver.resolve(
                    evidence,
                    a,
                    b,
                    view.tip(seq[i], -1),
                    view.tip(seq[j], 1),
                    float(left.vector @ right.vector) if left.vector is not None and right.vector is not None else None,
                )
            if reason:
                event.update(gap_s=gap, end_s=a.t1, start_s=b.t0, reason=reason, **evidence)
                if np.isfinite(distance):
                    event.update(distance_m=distance, limit_m=venue.max_physical_speed * gap + POSITION_TOLERANCE_M)
                journal.append(event)
                continue
            a, b = (replace(t, role=evidence['role'], team=evidence['team']) for t in (a, b))
        e = evaluate_pair(
            a, b, venue.width_m, max_gap=min(1.0, venue.max_gap_s), speed=venue.max_physical_speed, bench=venue.bench
        )
        e.update(event)
        e.update(evidence)
        journal.append(e)
        if e['reason'] != 'candidate':
            continue
        # The generic geometric check was evaluated without appearance.
        e.pop('cost')
        e.pop('components')
        if not sources[i].isdisjoint(sources[j]):
            e['reason'] = 'chain_split'
            continue
        if resolver is None:
            left, right = view.tip(seq[i], -1), view.tip(seq[j], 1)
        e['reason'] = _boundary_risk(e, ts, raw, boxes, venue, seq[i][-1], seq[j][0]) or _score(e, a, b, left, right)
        if e['reason'] == 'candidate':
            proposals[i, j] = e
            graph[pos[i], pos[j]] = e
    if resolver is not None:
        consistent_labels(graph)
        check_bridges(graph, view, seq, sources)
    links = assign_candidates(ordered, graph, UNMATCHED_COST, ASSIGNMENT_MARGIN)
    rows = _apply(rows, venue, links, sources, proposals)
    if resolver is not None:
        # Relabel only after assignment and projection rollback. Each surviving
        # chain is indexed by the left endpoint of its first accepted edge.
        accepted = [e for e in proposals.values() if e['reason'] == 'accepted']
        if accepted:
            rows = rows.with_columns(
                pl.col('track_id')
                .replace_strict({e['left_id']: e[name] for e in accepted}, default=pl.col(name), return_dtype=pl.String)
                .alias(name)
                for name in ('role', 'team')
            )
    return rows, journal
