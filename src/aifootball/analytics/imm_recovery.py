"""Reconsider rejected IMM proposals using the cause of the gap. No writes or review labels."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from aifootball.analytics.appearance_chains import outfit
from aifootball.analytics.imm_cascade import Support, boundary_support, candidates, cascade, chain_conflicts


def duplicate_seam(left, right, cadence):
    """At most two identical timestamps at the seam of two old anonymous group members."""
    if min(len(left), len(right)) < 3 or cadence <= 0:
        return False
    if left[0, 0] > right[0, 0]:
        left, right = right, left
    if not (left[0, 0] < right[0, 0] <= left[-1, 0] < right[-1, 0]):
        return False
    if left[-1, 0] - right[0, 0] > cadence * 1.1:
        return False
    a = left[left[:, 0] >= right[0, 0]]
    b = right[right[:, 0] <= left[-1, 0]]
    if not 1 <= len(a) <= 2 or not np.array_equal(a[:, 0], b[:, 0]):
        return False
    x, y = a[:, 1:3], a[:, 3:5]
    u, v = b[:, 1:3], b[:, 3:5]
    union_parts = (y - x).prod(axis=1) + (v - u).prod(axis=1)
    intersection = np.maximum(0, np.minimum(y, v) - np.maximum(x, u)).prod(axis=1)
    return bool(np.all((intersection > 0) & (intersection >= 0.6 * (union_parts - intersection))))


def part_agreement(left, right):
    """Pair distinct samples once, then require agreement across multiple parts of the kit."""
    if min(len(left), len(right)) < 3:
        return (0.0,) * 4

    def parts(crops):
        kit, shoes = map(np.stack, zip(*(outfit(frame[None]) for frame in crops), strict=True))
        # V23 normalizes the concatenation of the three individual clothing histograms.
        return np.stack([*np.split(kit * np.sqrt(3), 3, axis=1), shoes])

    sims = parts(left) @ parts(right).transpose(0, 2, 1)
    i, j = linear_sum_assignment(sims.mean(axis=0), maximize=True)
    return tuple(map(float, np.median(sims[:, i, j], axis=1)))


@dataclass(frozen=True)
class Context:
    edge: bool
    feet_clipped: bool
    pan: float
    camera_quality: float


def context(pair, obs, frame_size):
    """Compare raw displacement and camera-compensated displacement at 70% of bbox height."""
    a, b = np.asarray(pair['left']), np.asarray(pair['right'])
    width, height = frame_size
    scale = np.median(np.r_[a[:, 4] - a[:, 2], b[:, 4] - b[:, 2]])
    if scale <= 0 or min(width, height) <= 0:
        raise ValueError('Invalid geometry')

    def endpoint(box):
        _, l, t, r, bottom = box
        point = np.array([(l + r) / 2, 0.3 * t + 0.7 * bottom]) / scale
        return point, np.array([l, width - r, height - bottom]) / scale

    x, u = endpoint(a[-1])
    y, v = endpoint(b[0])
    common = (np.minimum(u, v) <= 0.05) & (np.maximum(u, v) <= 0.75)
    stabilized = np.asarray(obs['right'][0][1:]) - np.asarray(obs['left'][-1][1:])
    return Context(bool(common.any()), bool(common[2]), float(np.linalg.norm(y - x - stabilized)), obs['cam'])


@dataclass(frozen=True)
class Evidence:
    local: Support
    parts: tuple[float, ...]
    view: Context

    def rule(self, row, *, anchored, backed):
        """A bridge needs an independent anchor. A free link needs a physical explanation."""
        s = self.local
        if (
            s.distance is None
            or s.distance < 0
            or not np.isfinite(
                [s.distance, s.kit, s.boots, s.stability, *self.parts, self.view.pan, self.view.camera_quality]
            ).all()
        ):
            return None
        if anchored:
            if (
                backed
                and s.distance <= 2
                and row['sim'] >= 0.6
                and s.stability >= 0.7
                and s.boots >= 0.5
                and s.kit >= 0.6
            ):
                return 'bridge'
            return None
        # A cropped sleeve or a hidden boot can corrupt an entire local average.
        if sum(v >= 0.7 for v in self.parts) < 2 or sum(v >= 0.6 for v in self.parts) < 3:
            return None
        very_close = s.distance <= 0.25 and min(s.boots, s.kit) >= 0.8
        if s.stability < 0.7 and not very_close:
            return None
        shirt, shorts, _, shoes = self.parts
        upper_body = self.view.feet_clipped and min(shirt, shorts) >= 0.85 and s.distance <= 0.5
        if s.boots < 0.5 and shoes < 0.6 and not upper_body:
            return None
        if self.view.edge:
            return 'edge'
        if self.view.pan >= 2.0 and self.view.camera_quality >= 0.7:
            return 'pan'
        if row['gap'] <= 0.5 and row['BiKF'] >= 0.6 and s.distance <= 0.5:
            return 'short'
        return None


def recover(rows, snapshot, pairs, observations, crops, boxes, cadence, frame_size, cutoff):
    """Compute reference and recovery in one match. Secondary proposals never promote one another."""
    owners = {int(i): a['player_id'] for i, a in snapshot['ass'].items()}

    def support(r):
        return boundary_support(observations[r['key']], crops(r['a']), crops(r['b']))

    proposals, controls, rejected = cascade(rows, snapshot, support, cutoff)
    primary = proposals['guarded']
    pool = proposals['union'] - primary
    reference = controls['guarded']
    _, _, secondary, _ = candidates(rows, cutoff)
    check = (controls['union'] - reference) & secondary
    conflicts = chain_conflicts(
        [r for r in rows if r['key'] in proposals['union'] and rejected.get(r['key']) != 'rival'],
        snapshot['run']['tracks'],
        owners,
        snapshot['protected'],
        duplicate=lambda i, j: duplicate_seam(boxes[i], boxes[j], cadence),
    )
    # Only the opposite side of a V25 link may corroborate the new boundary.
    anchors = defaultdict(set)
    for r in rows:
        k = r['key']
        if k not in primary or k in conflicts or r['label'] != 'anchor':
            continue
        for end, other in [('a', 'b'), ('b', 'a')]:
            if r[end] not in owners and owners.get(r[other]):
                anchors[r[end], end].add(owners[r[other]])

    accepted, details = {}, {}
    for r in rows:
        k = r['key']
        if k not in pool and k not in check:
            continue
        if k in conflicts or rejected.get(k) == 'rival':
            continue
        backed = any(
            owners.get(r[known]) and anchors[r[free], known] == {owners[r[known]]}
            for free, known in [('a', 'b'), ('b', 'a')]
        )
        e = Evidence(
            support(r), part_agreement(crops(r['a']), crops(r['b'])), context(pairs[k], observations[k], frame_size)
        )
        details[k] = e
        method = e.rule(r, anchored=r['label'] == 'anchor', backed=backed)
        if method:
            accepted[k] = method
    return dict(
        base=primary,
        recovered={k: accepted[k] for k in pool if k in accepted},
        rejected=rejected,
        conflicts=conflicts,
        evidence=details,
        controls=reference,
        extra_controls=check & accepted.keys(),
    )
