"""Offline, delayed adjudication of already ranked contact boundaries.

Read clean anchors independently for each end of a contact. No assignment,
review team, or classifier output is fed back into a visual profile.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.perception.reciprocal_switches import _iou
from aifootball.perception.teammate_switches import Switch, _Match, appearance


@dataclass(frozen=True)
class Decision:
    track_id: int
    frame_id: int
    veto: str | None
    single: bool
    accepted: bool
    evidence: str
    clean_before: int
    clean_after: int
    partner: int | None = None


def _distance(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean())


def _colour(patches):
    return patches[:, 5:21, 4:12].reshape(len(patches), 2, -1, 3).mean((0, 2))


class _Episode:
    def __init__(self, m, box, order, patches, cut, veto, conf, width):
        self.cut = cut
        self.veto = veto
        a, b = np.searchsorted(m.ids, [cut.track_id, cut.track_id + 1])
        hit = np.flatnonzero(m.frame[a:b] == cut.frame_id)
        if len(hit) != 1 or hit[0] == 0:
            raise ValueError('Expected a unique interior contact boundary')
        i = a + hit[0]
        self.time = m.time[i]
        self.window = k = np.arange(*np.add(a, np.searchsorted(m.time[a:b], self.time + np.array([-2.4, 2.4]))))

        def profile(indices):
            px = patches[order[indices]]
            features = appearance(np.empty((len(indices), 0)), px).reshape(-1, 5, 13) * 5
            return features.mean(0)

        clean = k[m.clean[k] & (abs(m.time[k] - self.time) >= 0.24)]
        left = clean[clean < i][-12:]
        right = clean[clean >= i][:12]
        self.before = profile(left) if len(left) >= 3 else None
        self.after = profile(right) if len(right) >= 3 else None
        self.counts = len(left), len(right)
        self.partner = None
        self.evidence = veto or 'baseline'
        self.single = veto is None
        delay = m.time[k] - self.time
        # The middle can contain partial occlusions. Keep it separate from
        # clean anchors and never use it to update the original template.
        self.middle = k[(delay > 0.16) & (delay < 1.2) & (m.overlap[k] < 0.28) & (m.height[k] >= 55) & (conf[k] > 0.50)]
        self.late = clean[m.time[clean] > self.time + 1.35][:12]
        self.start_colour = _colour(patches[order[left]]) if len(left) >= 3 else None
        self.mid_colour = _colour(patches[order[self.middle]]) if len(self.middle) >= 3 else None
        self.end_colour = _colour(patches[order[self.late]]) if len(self.late) >= 3 else None
        if cut.reason not in ('motion_exchange', 'short_return'):
            post = k[(delay >= 0) & (delay < 0.65)]
            h = m.height[i - 1 : i + 1]
            adjacent = box[i - 1 : i + 1]
            prone = ((adjacent[:, 2] - adjacent[:, 0]) / h > 1.25).all()
            clipped = ((box[post, 0] < 3) | (box[post, 2] > width - 3)).sum() >= 2
            # Repeated detections on a paused image are one observation.
            frozen = (
                len(post) >= 8
                and np.ptp(box[post[:8]], axis=0).max() <= 2
                and np.mean(np.abs(np.diff(patches[order[post[:8]]].astype(float), axis=0))) < 4
            )
            if frozen:
                self.single, self.evidence = False, 'still_frame'
            elif not len(right) and clipped and m.jump[i] < 0.18:
                self.single, self.evidence = False, 'clipped_exit'
            elif not len(right) and prone and np.max(abs(adjacent[0, 1::2] - adjacent[1, 1::2])) < 0.1 * max(h):
                self.single, self.evidence = False, 'horizontal_crop'
            elif veto == 'kit_continuity' and self.before is not None and len(self.middle) >= 3 and len(self.late) >= 3:
                mid, end = profile(self.middle), profile(self.late)
                if (
                    _distance(self.before, end) < 0.4
                    and min(_distance(mid, self.before), _distance(mid, end)) > 0.55
                    and m.jump[i] > 0.17
                    and m.dt[post].max() >= 0.2
                ):
                    self.single, self.evidence = True, 'temporary_change'
        self.accepted = self.single
        if self.evidence in ('kit_continuity', 'merged_edge') and cut.reason != 'short_return':
            # If a long loss follows a very short track, allow up to four
            # views as weak evidence only when the neighbour can be verified
            # independently on both sides. Never seed the clean profile with it.
            origin = left
            if len(origin) < 2 and m.dt[i] > 0.55 and len(right) >= 6:
                origin = k[(k < i) & (m.time[k] >= m.time[i - 1] - 0.3) & (conf[k] > 0.45)][-4:]
                if len(origin) < 3:
                    return
            if len(origin) >= 2:
                touching = k[(delay >= 0) & (delay < 1.1) & (m.overlap[k] > 0.50)]
                self._neighbour(m, touching, profile(origin), profile)

    def _neighbour(self, m, touching, origin, profile):
        """Check if the track has landed on an already tracked person."""
        partners = m.ids[m.partner[touching]]
        for other in np.unique(partners):
            hit = touching[partners == other]
            if len(hit) < 2:
                continue
            u, v = np.searchsorted(m.ids, [other, other + 1])
            around = np.arange(*np.add(u, np.searchsorted(m.time[u:v], self.time + np.array([-1.6, 1.6]))))
            visible = around[m.clean[around]]
            prior = visible[m.time[visible] < self.time][-12:]
            later = visible[m.time[visible] > m.time[hit[0]]][:12]
            if min(len(prior), len(later)) < 3:
                continue
            diverted = profile(hit)
            src, dst = profile(prior), profile(later)
            if (
                _distance(src, dst) < 0.5
                and min(_distance(origin, f) for f in (src, dst, diverted)) > 0.6
                and max(_distance(diverted, f) for f in (src, dst)) < 0.45
            ):
                self.accepted = True
                self.partner = int(other)
                self.evidence = 'duplicate_tail' if not self.counts[1] else 'diversion'
                break

    def result(self):
        return Decision(
            self.cut.track_id,
            self.cut.frame_id,
            self.veto,
            self.single,
            self.accepted,
            self.evidence,
            *self.counts,
            self.partner,
        )


def _joint(a, b, m, box):
    """Match two disjoint continuations or keep both original trajectories."""
    if a.cut.track_id == b.cut.track_id:
        return None
    if a.before is None or b.before is None:
        return None
    _, u, v = np.intersect1d(m.frame[a.window], m.frame[b.window], assume_unique=True, return_indices=True)
    x, y = a.window[u], b.window[v]
    # Simultaneous coordinates remove camera pan. We need evidence of contact
    # here, but clean appearance samples need not share a single timestamp.
    near = (m.time[x] >= min(a.time, b.time) - 0.55) & (m.time[x] <= max(a.time, b.time) + 0.55)
    if not near.any() or _iou(box[x[near]], box[y[near]]).max() < 0.18:
        return None
    # A track may switch back before the first fully unobstructed view.
    # Compare upper and lower torso in the interim and then after the exit.
    for name, p, q in [('exchange', a.mid_colour, b.mid_colour), ('direct', a.end_colour, b.end_colour)]:
        if p is None or q is None:
            continue

        def delta(f, g):
            return float(np.mean(abs(f - g)))

        direct = [delta(a.start_colour, p), delta(b.start_colour, q)]
        cross = [delta(a.start_colour, q), delta(b.start_colour, p)]
        best, other = (cross, direct) if name == 'exchange' else (direct, cross)
        if max(best) < 32 and min(other) > max(best) + 8 and np.mean(other) - np.mean(best) > 20:
            return float(np.mean(other) - np.mean(best)) / 100, name
    if a.after is None or b.after is None:
        return None
    direct = [_distance(a.before, a.after), _distance(b.before, b.after)]
    cross = [_distance(a.before, b.after), _distance(b.before, a.after)]
    for name, best, other in [('exchange', cross, direct), ('direct', direct, cross)]:
        gain = float(np.mean(other) - np.mean(best))
        if max(best) < 0.48 and min(other) > max(best) and gain >= 0.16:
            return gain, name
    return None


def decide_contacts(
    tracks: pl.DataFrame,
    patches: np.ndarray,
    proposals: list[Switch],
    rejected: list[Switch],
    *,
    frame_size=(1920, 1080),
) -> tuple[list[Switch], list[Decision]]:
    """Evaluate the same ranked pool as review_occlusions, before manual protection."""
    veto = {(c.track_id, c.frame_id): c.reason for c in rejected}
    keys = {(c.track_id, c.frame_id) for c in proposals}
    if len(keys) != len(proposals) or len(veto) != len(rejected) or not veto.keys() <= keys:
        raise ValueError('Inconsistent contact proposals')
    if not proposals:
        return [], []
    rows = tracks.with_row_index('_pos').sort('track_id', 'ts')
    m = _Match(rows, frame_size, use_review_teams=False)
    m.clean &= rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
    box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
    order = rows['_pos'].to_numpy()
    conf = rows['conf'].to_numpy()
    events = [
        _Episode(m, box, order, patches, c, veto.get((c.track_id, c.frame_id)), conf, frame_size[0]) for c in proposals
    ]
    # The initial detector can return an atomic pair (diversion, return)
    # on the very same track. Never reclassify only half of that pair.
    fixed = set()
    for i, e in enumerate(events):
        if e.cut.reason == 'short_return':
            if not i or events[i - 1].cut.track_id != e.cut.track_id:
                raise ValueError('Missing start of a return')
            fixed.update([i - 1, i])
            for event in events[i - 1 : i + 1]:
                event.single = event.accepted = event.veto is None
                event.evidence = event.veto or 'baseline'
                event.partner = None
        if e.cut.reason == 'motion_exchange' or e.evidence in (
            'still_frame',
            'clipped_exit',
            'horizontal_crop',
            'anchored_crop',
            'blurred_edge',
            'stationary_box',
        ):
            fixed.add(i)
    pairs = []
    chronological = sorted((i for i in range(len(events)) if i not in fixed), key=lambda i: events[i].time)
    for pos, i in enumerate(chronological):
        a = events[i]
        for offset in range(pos - 1, -1, -1):
            j = chronological[offset]
            b = events[j]
            if a.time - b.time > 1.1:
                break
            score = _joint(a, b, m, box)
            if score is not None:
                gain, reason = score
                pairs.append((-gain, i, j, reason))
    for _, i, j, reason in sorted(pairs):
        a, b = events[i], events[j]
        if a.partner is not None or b.partner is not None:
            continue
        a.partner, b.partner = b.cut.track_id, a.cut.track_id
        a.evidence = b.evidence = reason
        a.accepted = b.accepted = reason == 'exchange'
    return [e.cut for e in events if e.accepted], [e.result() for e in events]
