"""Offline segmentation and calibrated assignment. No roster or review data as input."""

from dataclasses import dataclass, field, replace

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from aifootball.analytics.identity_links import Track, chains, endpoint, evaluate_pair, solve
from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points
from aifootball.perception import DEFAULT_IDENTITY_VERSION, IDENTITY_VERSIONS
from aifootball.perception.camera_motion import BOX
from aifootball.perception.contact_repair import contact_changes
from aifootball.perception.gap_recovery import recover_gaps, repair_labels
from aifootball.perception.identity_teams import assign_roles, assign_teams, infer_short_teams
from aifootball.perception.path_validation import validate_paths
from aifootball.perception.switch_repair import repair_switches
from aifootball.perception.visibility import visibility


@dataclass(frozen=True)
class Features:
    """Original, independent descriptors only. -1 marks an absent or reused sample."""

    vectors: np.ndarray
    index: np.ndarray

    def aligned(self, order):
        if self.index.shape != (len(order),) or self.vectors.ndim != 2 or self.index.dtype.kind not in 'iu':
            raise ValueError('Invalid ReID dimensions')
        if np.any((self.index < -1) | (self.index >= len(self.vectors))):
            raise ValueError('Invalid ReID index')
        return Features(self.vectors, self.index[order])

    def take(self, indices):
        index = self.index[indices]
        keep = index >= 0
        vectors = self.vectors[index[keep]].astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1)
        valid = np.isfinite(norms) & (norms > 1e-6)
        return indices[keep][valid], vectors[valid] / norms[valid, None]


def read_features(path, rows, *, detections=None):
    """Match independent crops by the exact frame and detector rectangle, before sorting."""
    with np.load(path, allow_pickle=False) as data:
        frames, boxes, vectors = (data[k] for k in ('frame_id', 'boxes', 'vectors'))
    if (
        frames.ndim != 1
        or frames.dtype.kind not in 'iu'
        or boxes.shape != (len(frames), 4)
        or vectors.ndim != 2
        or len(vectors) != len(frames)
        or not vectors.shape[1]
        or vectors.dtype.kind != 'f'
        or not np.isfinite(boxes).all()
    ):
        raise ValueError('Malformed ReID feature bank')
    keys = ['frame_id', *BOX]
    keys_df = pl.DataFrame({'frame_id': frames, **dict(zip(BOX, boxes.T, strict=True))}).cast(rows.select(keys).schema)
    source = rows if detections is None else detections.filter(pl.col('cls') == 'person')
    if keys_df.is_duplicated().any() or keys_df.join(source.select(keys), on=keys, how='anti').height:
        raise ValueError('Ambiguous or unmatched ReID observations')
    aligned = rows.select(keys).join(
        keys_df.with_row_index('_vec'), on=keys, how='left', validate='1:1', maintain_order='left'
    )
    return Features(vectors, aligned['_vec'].cast(pl.Int64).fill_null(-1).to_numpy())


@dataclass(frozen=True)
class Association:
    rows: pl.DataFrame
    decisions: list[dict]
    contacts: list[dict] = field(default_factory=list)
    inferred: dict = field(default_factory=dict)
    recovery: list[dict] = field(default_factory=list)
    label_repairs: list[dict] = field(default_factory=list)
    switch_repairs: list[dict] = field(default_factory=list)
    interval_repairs: list[dict] = field(default_factory=list)
    contact_repairs: list[dict] = field(default_factory=list)
    boundary_repairs: list[dict] = field(default_factory=list)
    continuity_repairs: list[dict] = field(default_factory=list)
    label_continuity: list[dict] = field(default_factory=list)
    scene_repairs: list[dict] = field(default_factory=list)
    stoppage_repairs: list[dict] = field(default_factory=list)
    motion_repairs: list[dict] = field(default_factory=list)
    keeper_repairs: list[dict] = field(default_factory=list)
    keeper_contacts: list[dict] = field(default_factory=list)
    keeper_roles: list[dict] = field(default_factory=list)
    keeper_recovery: list[dict] = field(default_factory=list)
    keeper_intervals: list[dict] = field(default_factory=list)
    keeper_edges: list[dict] = field(default_factory=list)
    keeper_context: list[dict] = field(default_factory=list)
    keeper_paths: list[dict] = field(default_factory=list)
    keeper_crossings: list[dict] = field(default_factory=list)
    keeper_sequences: list[dict] = field(default_factory=list)
    field_exchanges: list[dict] = field(default_factory=list)
    contact_recoveries: list[dict] = field(default_factory=list)


def _boundaries(ts, xy, lab, clean, features, speed, max_gap):
    """Use only clean samples on either side. Locate the cut inside the uncertain interval."""
    dt = np.diff(ts)
    displacement = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    excess = displacement - speed * dt
    cuts = {}
    # Avoid cutting for a single bad foot anchor which immediately returns.
    jumps = np.flatnonzero((dt > max_gap) | ((excess > 1.3) & np.isfinite(excess))) + 1
    for i in jumps:
        if dt[i - 1] <= max_gap and any(
            0 <= a < b < len(ts) and np.linalg.norm(xy[b] - xy[a]) <= speed * (ts[b] - ts[a]) + 0.65
            for a, b in [(i - 2, i), (i - 1, i + 1)]
        ):
            continue
        cuts[i] = 'loss' if dt[i - 1] > max_gap else 'jump'
    good = np.flatnonzero(clean)
    if len(good) < 10:
        return cuts
    values = lab[good] * [0.5, 1.0, 1.0]
    windows = sliding_window_view(values, 5, axis=0)
    centers = np.median(windows, axis=2)
    scatter = np.median(np.linalg.norm(windows - centers[:, :, None], axis=1), axis=1)
    diff = np.linalg.norm(centers[5:] - centers[:-5], axis=1)
    strength = diff - 1.6 * (scatter[5:] + scatter[:-5])
    candidates = []
    for k in np.flatnonzero((diff >= 30) & (strength >= 18)):
        if ts[good[k + 4]] - ts[good[k]] > 0.7 or ts[good[k + 9]] - ts[good[k + 5]] > 0.7:
            continue
        l, r = good[k + 4], good[k + 5]
        # A torso can change colour as a player turns. Require support beyond
        # the detection window, and a plausible moment of loss or contact.
        before = values[max(0, k - 12) : k + 5]
        after = values[k + 5 : k + 22]
        if min(len(before), len(after)) < 8:
            continue
        x, y = np.median(before, 0), np.median(after, 0)
        if np.linalg.norm(x - y) < max(30, 0.8 * diff[k]):
            continue

        def support(window, own, other):
            margin = np.linalg.norm(window - other, axis=1) - np.linalg.norm(window - own, axis=1)
            return np.mean(margin > 8) >= 0.80

        if not support(before, x, y) or not support(after, y, x):
            continue
        if r == l + 1 and dt[l] < 0.12 and not excess[l] > 0.15 and (diff[k] < 45 or scatter[k] + scatter[k + 5] > 4):
            continue
        candidates.append((float(strength[k]), l, r, 'appearance'))
    if features is not None:
        # A persistent ReID change across a contact can separate same-kit players.
        ix, vec = features.take(good)
        if len(ix) >= 6:
            v = vec[:-2] + vec[1:-1] + vec[2:]
            length = np.linalg.norm(v, axis=1)
            v /= np.maximum(length[:, None], 1e-6)
            score = np.sum(v[:-3] * v[3:], axis=1)
            for k in np.flatnonzero((score < 0.52) & (length[:-3] > 2.52) & (length[3:] > 2.52)):
                l, r = ix[k + 2], ix[k + 3]
                if ts[ix[k + 5]] - ts[ix[k]] <= 1.8 and not clean[l:r].all():
                    candidates.append((float(40 * (1 - score[k])), l, r, 'reid_change'))
    for _, l, r, reason in sorted(candidates, key=lambda x: (-x[0], x[1])):
        k = l + 1 + int(np.argmax(np.nan_to_num(excess[l:r], nan=-1e6) + dt[l:r]))
        if not any((l < i <= r) or abs(ts[k] - ts[i]) < 0.45 for i in cuts):
            cuts[k] = reason
    return cuts


def _profile(indices, lab, features, first):
    ids = indices if first else indices[::-1]
    if len(ids) < 3:
        return None, None
    color = np.median(lab[ids[:9]], axis=0)
    vector = None
    if features is not None:
        _, vec = features.take(ids[:24])
        if len(vec) >= 2:
            avg = vec[:6].mean(0)
            norm = np.linalg.norm(avg)
            if norm > 0.60:
                vector = avg / norm
    return color, vector


def _slices(ids):
    bounds = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1, len(ids)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        yield slice(a, b)


def _infer_from_neighbors(tracks, venue, inferred):
    """Borrow a label once, from an independently labeled endpoint only."""
    gap = venue.max_gap_s
    ordered = sorted(tracks.values(), key=lambda x: (x.t0, x.track_id))
    starts = np.array([a.t0 for a in ordered])
    votes = {}
    for a in ordered:
        if a.role not in ('player', 'unknown', 'goalkeeper'):
            continue
        lo, hi = np.searchsorted(starts, [a.t1, a.t1 + gap], side='right')
        for b in ordered[lo:hi]:
            if (a.role == 'unknown') == (b.role == 'unknown'):
                continue
            unknown, known = (a, b) if a.role == 'unknown' else (b, a)
            if (
                known.role not in ('player', 'goalkeeper')
                or known.team not in ('A', 'B')
                or known.track_id in inferred
                or unknown.team not in (None, known.team)
            ):
                continue
            trial = replace(unknown, role=known.role, team=known.team)
            pair = (trial, b) if unknown is a else (a, trial)
            e = evaluate_pair(
                *pair, venue.width_m, max_gap=gap, speed=venue.max_physical_speed, automatic=True, bench=venue.bench
            )
            if 'cost' not in e or e['cost'] >= 0.88:
                continue
            votes.setdefault(unknown.track_id, []).append((e['cost'], known.track_id, e))
    resolved = {}
    for tid, choices in votes.items():
        choices.sort(key=lambda v: v[:2])
        cost, peer, event = choices[0]
        anchor = tracks[peer]
        sim = event.get('reid_cosine')
        if (
            cost > 0.71
            or (sim is not None and sim < 0.68)
            or event['lab'] > (19 if sim is not None and sim >= 0.80 else 13)
        ):
            continue
        if anchor.role == 'goalkeeper' and (sim is None or sim < 0.8):
            continue
        if any(
            (tracks[k].role, tracks[k].team) != (anchor.role, anchor.team) and v - cost < 0.18
            for v, k, _ in choices[1:]
        ):
            continue
        resolved[tid] = dict(method='endpoint', anchor=peer, role=anchor.role, team=anchor.team, cost=cost)
    return resolved


def associate_people(
    raw,
    venue,
    *,
    detections=None,
    embeddings=None,
    identity_version=DEFAULT_IDENTITY_VERSION,
    witnesses=None,
    kit=None,
    registration=None,
):
    """Embeddings are aligned to raw input rows. Keep original IDs and reasons locally."""
    if identity_version not in IDENTITY_VERSIONS:
        raise ValueError('Unknown identity version')
    generation = int(identity_version[1:])
    rows = raw.with_row_index('_position').sort('track_id', 'ts', 'frame_id')
    if rows.is_empty():
        return Association(
            rows.drop('_position').with_columns(
                raw_track_id=pl.col('track_id'),
                fragment_id=pl.col('track_id'),
                visibility=pl.lit('clean'),
                split_reason=pl.lit(None, dtype=pl.String),
            ),
            [],
        )
    if rows.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate tracker observation')
    features = embeddings
    if isinstance(features, np.ndarray):
        if len(features) != len(rows):
            raise ValueError('ReID length mismatch')
        features = Features(features, np.arange(len(rows)))
    if features is not None:
        features = features.aligned(rows['_position'].to_numpy())
    if generation >= 36:
        from aifootball.perception.kit_samples import SHAPE

        if features is None or kit is None or venue.H is None:
            raise ValueError(f'{identity_version.upper()} requires calibrated coordinates, ReID and kit samples')

        if kit.shape != (len(rows), *SHAPE) or not np.isfinite(kit).all():
            raise ValueError('Invalid kit descriptors')
        kit = kit[rows['_position'].to_numpy()]
    aligned = {}
    if generation >= 35 and features is not None:
        for name, ids in (witnesses or {}).items():
            if ids.shape != (len(rows),) or ids.dtype.kind not in 'iu':
                raise ValueError('Invalid auxiliary track IDs')
            aligned[name] = ids[rows['_position'].to_numpy()]
    rows = rows.drop('_position')
    vis = visibility(rows, detections)
    clean = vis == 'clean'
    raw_id = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    frame = rows['frame_id'].to_numpy()
    if not np.isfinite(ts).all() or np.any((np.diff(raw_id) == 0) & ((np.diff(ts) <= 0) | (np.diff(frame) <= 0))):
        raise ValueError('Invalid tracking clock')
    lab = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy()
    xy = np.full((len(rows), 2), np.nan)
    if venue.H is not None:
        xy = apply_homography(venue.H, undistort_points(rows.select('foot_x', 'foot_y').to_numpy(), venue.calib))
    inside = rows['in_pitch'].fill_null(False).to_numpy().copy()
    if venue.H is not None:
        inside &= (
            np.isfinite(xy).all(1)
            & (xy >= -0.5).all(1)
            & (xy <= np.array([venue.length_m, venue.width_m]) + 0.5).all(1)
        )

    xy[~inside] = np.nan
    reasons = [None] * len(rows)
    for sl in _slices(raw_id):
        feat = Features(features.vectors, features.index[sl]) if features is not None else None
        cuts = _boundaries(ts[sl], xy[sl], lab[sl], clean[sl], feat, venue.max_physical_speed, venue.max_gap_s)
        for i, reason in cuts.items():
            reasons[sl.start + i] = reason
    contacts = []
    contact_time = {}
    inferred = {}
    if identity_version != 'v31' and venue.H is not None:
        candidates = rows.with_columns(
            raw_track_id=pl.col('track_id'), split_reason=pl.Series(reasons, dtype=pl.String)
        )
        repairs = contact_changes(candidates, xy, clean, features, venue.max_physical_speed)
        # Replace independent visual boundaries by one common contact time.
        for _, prior, _ in repairs:
            for k in prior:
                reasons[k] = None
        for pair, _, proof in repairs:
            contacts.append(proof)
            for k in pair:
                contact_time[k] = proof['peak_s']
                reasons[k] = 'contact_exchange' if len(pair) == 2 else 'contact_' + proof['evidence']

    # Allocate IDs once, after all boundaries have been reconciled.
    ids = raw_id.copy()
    first_id = int(raw_id.max()) + 1
    points = np.flatnonzero([reason is not None for reason in reasons])
    for sl in _slices(raw_id):
        left, right = np.searchsorted(points, [sl.start, sl.stop])
        for index in range(left, right):
            stop = points[index + 1] if index + 1 < right else sl.stop
            ids[points[index] : stop] = first_id + index
    rows = rows.with_columns(
        raw_track_id=pl.col('track_id'),
        track_id=pl.Series(ids),
        fragment_id=pl.Series(ids),
        split_reason=pl.Series(reasons, dtype=pl.String),
        visibility=pl.Series(vis),
    )
    # A caller may already have supplied trusted team/role labels.
    auto_labels = rows['team'].null_count() == len(rows) and rows['role'].eq('unknown').all()
    if auto_labels:
        rows = assign_roles(assign_teams(rows, venue.min_team_observations), venue).sort('raw_track_id', 'ts')
        if identity_version != 'v31' and venue.H is not None:
            rows, inferred = infer_short_teams(rows, venue.min_team_observations)
    if venue.H is None:
        return Association(rows.sort('frame_id', 'track_id'), [{'reason': 'uncalibrated'}])
    teams, roles = rows['team'].to_numpy(), rows['role'].to_numpy()
    tracks = {}
    for sl in _slices(ids):
        a, b = sl.start, sl.stop - 1
        tid = int(ids[a])
        if not (np.all(teams[sl] == teams[a]) and np.all(roles[sl] == roles[a])):
            raise ValueError('Contradictory labels within a fragment')
        ok = np.flatnonzero(clean[sl]) + a
        left = ok[ts[ok] <= ts[a] + 0.95]
        right = ok[ts[ok] >= ts[b] - 0.95]
        # A visual change may start while ByteTrack still reports one clean box.
        # Build the endpoint profile outside the transition, on its own fragment.
        if a in contact_time:
            stable = ok[(ts[ok] >= contact_time[a] + 0.13) & (ts[ok] <= ts[a] + 2.1)]
            if len(stable) >= 3:
                left = stable
        if b + 1 in contact_time and b + 1 < len(raw_id) and raw_id[b] == raw_id[b + 1]:
            stable = ok[(ts[ok] <= contact_time[b + 1] - 0.13) & (ts[ok] >= ts[b] - 2.1)]
            if len(stable) >= 3:
                right = stable
        c0, r0 = _profile(left, lab, features, True)
        c1, r1 = _profile(right, lab, features, False)
        p0, v0 = endpoint(ts[sl], xy[sl], True)
        p1, v1 = endpoint(ts[sl], xy[sl], False)
        tracks[tid] = Track(
            tid,
            teams[a],
            roles[a],
            float(ts[a]),
            float(ts[b]),
            p0,
            p1,
            v0,
            v1,
            c0,
            c1,
            r0,
            r1,
            int(raw_id[a]),
            bool(inside[a]),
            bool(inside[b]),
            int(frame[a]),
            int(frame[b]),
        )
    if identity_version != 'v31' and auto_labels:
        resolved = _infer_from_neighbors(tracks, venue, inferred)
        if resolved:
            for tid, label in resolved.items():
                tracks[tid] = replace(tracks[tid], team=label['team'], role=label['role'])
            rows = rows.with_columns(
                *[
                    pl.col('track_id')
                    .replace_strict(
                        {i: l[name] for i, l in resolved.items()}, default=pl.col(name), return_dtype=pl.String
                    )
                    .alias(name)
                    for name in ('role', 'team')
                ]
            )
            inferred.update(resolved)
    links, events = solve(
        tracks,
        venue.width_m,
        max_gap=venue.max_gap_s,
        speed=venue.max_physical_speed,
        automatic=True,
        bench=venue.bench,
    )
    mapping = {}
    accepted = set()
    for path, edges in chains(tracks, links):
        mapping.update(dict.fromkeys(path, path[0]))
        accepted.update((e['from'], e['to']) for e in edges)
    for e in events:
        if e['from'] in inferred or e['to'] in inferred:
            e['inferred'] = [k for k in (e['from'], e['to']) if k in inferred]
        if e['reason'] == 'accepted' and (e['from'], e['to']) not in accepted:
            e['reason'] = 'chain_split'
    rows = rows.with_columns(track_id=pl.col('track_id').replace_strict(mapping, return_dtype=pl.Int32))
    # validate_paths may reorder rows or create fragments. Keep the original
    # indices into the independent feature bank and projected foot coordinates.
    second_pass = generation >= 33 and features is not None
    if second_pass:
        rows = rows.with_row_index('_sample')
    rows = validate_paths(rows, venue, events)
    recovery = []
    label_repairs = []
    switches = []
    intervals = []
    routing = []
    boundaries = []
    continuity = []
    rechecked = []
    scenes = []
    stoppages = []
    motion = []
    keepers = []
    keeper_contacts = []
    keeper_roles = []
    keeper_recovery = []
    keeper_intervals = []
    keeper_edges = []
    keeper_context = []
    keeper_paths = []
    keeper_crossings = []
    keeper_sequences = []
    field_exchanges = []
    contact_recoveries = []
    if second_pass:
        rows, recovery = recover_gaps(rows, venue, xy, features, events)
        if generation >= 34 and auto_labels:
            rows, label_repairs = repair_labels(rows, venue, xy, features, events, inferred)
        if generation >= 35 and auto_labels:
            rows, switches = repair_switches(rows, venue, xy, features, aligned)
        if generation >= 36 and auto_labels and kit is not None:
            from aifootball.perception.interval_repair import repair_intervals

            rows, intervals = repair_intervals(rows, venue, xy, features, aligned, kit, switches)
            if generation >= 37:
                from aifootball.perception.contact_routing import repair_contacts

                rows, routing = repair_contacts(rows, venue, xy, features, aligned, kit, intervals)
                if generation >= 38:
                    from aifootball.perception.boundary_repair import repair_boundaries

                    rows, boundaries = repair_boundaries(rows, venue, xy, features, aligned, kit, routing, registration)
                    if generation >= 39:
                        from aifootball.perception.continuity import reconcile

                        rows, continuity = reconcile(rows, venue, features, aligned, kit, boundaries, registration)
                        if generation >= 40:
                            from aifootball.perception.label_continuity import recover_labels

                            rows, rechecked = recover_labels(
                                rows, venue, features, aligned, kit, boundaries, continuity
                            )
        if generation >= 41 and auto_labels:
            from aifootball.perception.scene_repair import repair_scenes

            rows, scenes = repair_scenes(
                rows, venue, features, aligned, kit, boundaries, continuity, rechecked, registration
            )
            if generation >= 42:
                from aifootball.perception.stoppage_repair import repair_stoppages

                rows, stoppages = repair_stoppages(
                    rows, venue, features, aligned, kit, boundaries, continuity, rechecked, scenes, registration
                )
            if generation >= 43:
                from aifootball.perception.motion_repair import repair_motion

                rows, motion = repair_motion(
                    rows, venue, boundaries + continuity + rechecked + scenes + stoppages, registration
                )
            if generation >= 44:
                from aifootball.perception.keeper_repair import repair_keepers

                rows, keepers = repair_keepers(rows, venue, features, kit, registration, motion)
            if generation >= 45:
                from aifootball.perception.keeper_contact import repair_keeper_contacts
                from aifootball.perception.keeper_roles import resolve_goalkeepers

                rows, keeper_contacts = repair_keeper_contacts(
                    rows, venue, features, kit, registration, motion, keepers
                )
                rows, keeper_roles = resolve_goalkeepers(rows, venue, features, kit, registration, motion)
                if generation >= 46:
                    from aifootball.perception.keeper_recovery import recover_keepers

                    rows, keeper_recovery = recover_keepers(
                        rows, venue, features, kit, registration, motion, keeper_roles
                    )
                if generation >= 47:
                    from aifootball.perception.keeper_intervals import refine_keeper_intervals

                    rows, keeper_intervals = refine_keeper_intervals(
                        rows, venue, features, kit, registration, motion, keeper_roles, keeper_recovery
                    )
                if generation >= 48:
                    from aifootball.perception.keeper_edges import recover_keeper_edges

                    rows, keeper_edges = recover_keeper_edges(rows, venue, kit, registration, keeper_intervals)
                if generation >= 49:
                    from aifootball.perception.keeper_context import resolve_keeper_context

                    rows, keeper_context = resolve_keeper_context(
                        rows, venue, features, kit, registration, motion, keeper_roles
                    )
                if generation >= 50:
                    from aifootball.perception.keeper_handoff import repair_keeper_paths

                    rows, keeper_paths = repair_keeper_paths(
                        rows, venue, features, kit, registration, motion, keepers + keeper_contacts, keeper_context
                    )
                if generation >= 51:
                    from aifootball.perception.keeper_crossings import repair_keeper_crossings

                    rows, keeper_crossings = repair_keeper_crossings(
                        rows,
                        venue,
                        features,
                        kit,
                        registration,
                        motion,
                        keepers + keeper_contacts + keeper_paths,
                        keeper_edges,
                        keeper_context,
                        keeper_intervals,
                    )
                if generation >= 52:
                    from aifootball.perception.keeper_sequences import repair_keeper_sequences

                    rows, keeper_sequences = repair_keeper_sequences(
                        rows,
                        venue,
                        features,
                        kit,
                        registration,
                        motion,
                        keepers + keeper_contacts + keeper_paths + keeper_crossings,
                    )
                if generation >= 53:
                    from aifootball.perception.field_exchanges import repair_field_exchanges

                    rows, field_exchanges = repair_field_exchanges(
                        rows,
                        venue,
                        features,
                        kit,
                        registration,
                        motion,
                        keepers + keeper_contacts + keeper_paths + keeper_crossings + keeper_sequences,
                    )
                if generation >= 54:
                    from aifootball.perception.contact_recovery import recover_contacts

                    rows, contact_recoveries = recover_contacts(
                        rows,
                        venue,
                        features,
                        kit,
                        registration,
                        motion,
                        keepers
                        + keeper_contacts
                        + keeper_paths
                        + keeper_crossings
                        + keeper_sequences
                        + field_exchanges,
                    )
        rows = rows.drop('_sample')
    return Association(
        rows.sort('frame_id', 'track_id'),
        events,
        contacts,
        inferred,
        recovery,
        label_repairs,
        switches,
        intervals,
        routing,
        boundaries,
        continuity,
        rechecked,
        scenes,
        stoppages,
        motion,
        keepers,
        keeper_contacts,
        keeper_roles,
        keeper_recovery,
        keeper_intervals,
        keeper_edges,
        keeper_context,
        keeper_paths,
        keeper_crossings,
        keeper_sequences,
        field_exchanges,
        contact_recoveries,
    )
