"""Additional offline boundaries for a single recording at 25–30 Hz.

Decisions use boxes, timestamps and colour patches only. The draft team is
copied onto the proposal after selection, never used to detect a switch.
"""

import numpy as np
import polars as pl

from aifootball.perception.identity_switches import SECOND
from aifootball.perception.occlusion_checks import contact_rejection
from aifootball.perception.reciprocal_switches import contact_peaks
from aifootball.perception.teammate_switches import Switch, _Match, appearance


def _distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-8)


def _motion(time, relative):
    centered = time - time.mean()
    velocity = centered @ relative / max(centered @ centered, 1e-8)
    return relative.mean(0) - velocity * time.mean(), velocity


class _Contacts:
    def __init__(self, rows, features, frame_size):
        self.m = _Match(rows, frame_size, use_review_teams=False)
        self.ids = self.m.ids.astype(np.int64)
        self.t = self.m.time
        self.valid = (rows['role'].is_in(['player', 'goalkeeper']) & rows['in_pitch']).fill_null(False).to_numpy()
        self.lab = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy().astype(float) * [0.5, 1, 1]
        self.size = frame_size
        self.conf = rows['conf'].to_numpy()
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        self.center = (self.box[:, :2] + self.box[:, 2:]) / 2
        self.features = features
        idx = np.arange(len(rows))
        self.start = np.maximum.accumulate(np.where(self.ids != np.roll(self.ids, 1), idx, 0))
        self.stop = np.minimum.accumulate(np.where(self.ids != np.roll(self.ids, -1), idx + 1, len(rows))[::-1])[::-1]

    def _window(self, track, peak):
        a, b = np.searchsorted(self.ids, [track, track + 1])
        return np.arange(*np.add(a, np.searchsorted(self.t[a:b], [peak - 1.5, peak + 1.5])))

    def exchanges(self):
        # At a swap the two tracks appear to bounce off each other. Relative
        # positions cancel a pan. Compare only simultaneous clear observations.
        m = self.m
        t = self.t
        v = self.valid
        clean = m.clean & v
        for a, b, stamp in contact_peaks(self.ids[v], m.frame[v], np.rint(t[v] * SECOND).astype(np.int64), self.box[v]):
            peak = stamp / SECOND
            first, second = self._window(a, peak), self._window(b, peak)
            _, f, s = np.intersect1d(m.frame[first], m.frame[second], assume_unique=True, return_indices=True)
            x, y = first[f], second[s]
            good = clean[x] & clean[y]
            left = np.flatnonzero(good & (t[x] < peak - 0.12))[-10:]
            right = np.flatnonzero(good & (t[x] > peak + 0.12))[:10]
            if min(len(left), len(right)) < 4 or max(peak - t[x[left[-1]]], t[x[right[0]]] - peak) > 0.9:
                continue
            relative = (self.center[x] - self.center[y]) * 2 / (m.height[x] + m.height[y])[:, None]
            p, u = _motion(t[x[left]] - peak, relative[left])
            q, w = _motion(t[x[right]] - peak, relative[right])
            if (
                min(np.linalg.norm(u), np.linalg.norm(w)) < 0.35
                or _unit(u) @ _unit(w) > -0.7
                or np.linalg.norm(p + q) > 0.7
                or _unit(relative[left].mean(0)) @ _unit(relative[right].mean(0)) < 0.55
            ):
                continue
            profiles = []
            for k in first, second:
                for window in (k[clean[k] & (t[k] < peak - 0.12)][-22:], k[clean[k] & (t[k] > peak + 0.12)][:22]):
                    profiles.append(self.features[window].mean(0))
            before, after, other, end = profiles
            direct = [_distance(before, after).mean(), _distance(other, end).mean()]
            swapped = [_distance(before, end).mean(), _distance(other, after).mean()]
            gain = np.mean(direct) - np.mean(swapped)
            if gain >= 0.05 and min(direct) > max(swapped) and max(swapped) < 0.55:
                i = x[np.argmin(abs(t[x] - peak))]
                j = y[np.argmin(abs(t[x] - peak))]
                yield gain, (i, j), 'motion_exchange'

    def _candidates(self):
        """Contrast adjacent runs against variation within each run."""
        m = self.m
        t = self.t
        pos = np.arange(len(t))
        overlap = np.zeros(len(t))
        for offset in range(-5, 7):
            same = (self.ids == np.roll(self.ids, offset)) & (abs(t - np.roll(t, offset)) < 0.45)
            overlap = np.maximum(overlap, np.roll(m.overlap, offset) * same)
        k = pos[
            (pos - self.start >= 2)
            & (self.stop - pos >= 2)
            & self.valid
            & (m.height >= 44)
            & (self.conf >= 0.18)
            & (overlap >= 0.2)
            & (m.dt < 1.1)
        ]
        # 2–10 observations on either side. Do not reach across a second gap.
        left = np.maximum(self.start[k], k - 10)
        right = np.minimum(self.stop[k], k + 10)
        for step in range(2, 10):
            a, b = k - step, k + step
            left = np.where((a >= left) & (t[k - 1] - t[a] > 0.58), a + 1, left)
            right = np.where((b < right) & (t[b.clip(max=len(t) - 1)] - t[k] > 0.58), b, right)
        keep = (right - left >= 9) & (k - left >= 2) & (right - k >= 2)
        left, k, right = left[keep], k[keep], right[keep]
        weights = np.array([0.15, 0.35, 0.25, 0.16, 0.09])
        # Batch to avoid holding a second match of full-rate patches in RAM.
        for start in range(0, len(k), 2048):
            batch = slice(start, start + 2048)
            l, i, r = left[batch], k[batch], right[batch]

            def mean(a, b):
                offsets = np.arange(10)
                indices = a[:, None] + offsets
                mask = indices < b[:, None]
                return (self.features[np.where(mask, indices, 0)] * mask[:, :, None, None]).sum(1) / (b - a)[
                    :, None, None
                ]

            before, after = mean(l, i), mean(i, r)
            first = (l + i) // 2
            last = (i + r) // 2
            variation = (_distance(mean(l, first), mean(first, i)) + _distance(mean(i, last), mean(last, r))) * 0.5
            difference = _distance(before, after)
            stable = (difference - variation) @ weights
            score = 0.6 * (difference @ weights) + 0.4 * stable
            for n in np.flatnonzero((score >= 0.33) & (stable > 0.08)):
                yield int(i[n]), overlap[i[n]], score[n], stable[n], before[n], after[n]

    def _profile(self, indices, at):
        m = self.m
        k = indices[
            (abs(self.t[indices] - self.t[at]) < 1.15)
            & self.valid[indices]
            & (self.conf[indices] >= 0.24)
            & (m.height[indices] >= 40)
        ]
        if len(k) < 2:
            return None
        clear = k[m.clean[k]]
        return self.features[clear if len(clear) >= 4 else k].mean(0)

    def _return(self, i, before):
        # A visible diversion followed by a second physical discontinuity.
        # Neither the end of the contact nor a change in pose alone suffices.
        m = self.m
        for j in range(i + 4, min(i + 18, self.stop[i] - 3)):
            if not (0.35 <= self.t[j] - self.t[i] <= 1 and m.dt[j] >= 0.2 and m.jump[j] >= 0.25):
                continue
            mid = self.features[i:j].mean(0)
            end = self.features[j : min(j + 22, self.stop[i])].mean(0)
            direct = _distance(before, end).mean()
            if min(_distance(mid, before).mean(), _distance(mid, end).mean()) > max(0.48, direct + 0.1):
                return j
        return None

    def short(self):
        m = self.m
        for i, contact, score, stable, before, after in self._candidates():
            if not self.valid[i - 1]:
                continue
            adjacent = self.box[i - 1 : i + 1]
            if (adjacent[:, :2] < 3).any() or (adjacent[:, 2:] > np.asarray(self.size) - 3).any():
                continue
            left = slice(max(self.start[i], i - 10), i)
            right = slice(i, min(self.stop[i], i + 10))
            # Suppress head-only boxes, clipped silhouettes and zooms.
            ratio = np.median(m.height[right]) / np.median(m.height[left])
            if not 0.55 <= ratio <= 1.85 or m.scale[i] > 0.9:
                continue
            colors = [self.lab[side] for side in [left, right]]
            colors = [a[np.isfinite(a).all(1)] for a in colors]
            if min(map(len, colors)) < 2:
                continue
            lab_change = _distance(*(np.median(a, axis=0) for a in colors))
            if lab_change < 10 and m.jump[i] < 0.4:
                continue
            pre = self._profile(np.arange(max(self.start[i], i - 32), i), i - 1)
            post = self._profile(np.arange(i, min(self.stop[i], i + 32)), i)
            if pre is None or post is None:
                continue
            shift = _distance(pre, post)
            drift = _distance(pre, before).mean() + _distance(post, after).mean()
            if drift > 0.7 or shift.mean() < 0.49 or max(shift[1:3]) < 0.52:
                continue
            tail = min(self.stop[i] - i, i - self.start[i]) <= 7
            if (
                tail
                and (contact >= 0.4 or lab_change >= 22)
                and score >= 0.49
                and shift.mean() >= 0.58
                and drift <= 0.46
                and min(shift[1:3]) > 0.55
            ):
                reason = 'short_tail'
            elif (
                0.28 <= m.dt[i] <= 0.85
                and 0.12 < m.jump[i] < 1.1
                and contact >= 0.45
                and shift[1] > 0.5
                and (m.dt[i] < 0.5 or lab_change >= 25)
            ):
                reason = 'occlusion_gap'
            elif (
                score >= 0.42
                and stable >= 0.22
                and shift.mean() >= 0.54
                and m.jump[i] > 0.17
                and (min(shift[1:3]) > 0.55 or shift[2] > 1.0)
                and (contact >= 0.4 or shift[2] > 1.0 or lab_change >= 20)
                and (m.dt[i] < 0.25 or contact >= 0.45)
                and (score >= 0.5 or m.jump[i] >= 0.20)
            ):
                reason = 'short_contact'
            else:
                continue
            second = self._return(i, before) if score >= 0.5 and m.jump[i] >= 0.17 else None
            yield score, (i,) if second is None else (i, second), reason

    def rejection(self, i, patches, order):
        sides = []
        for k in (np.arange(i - 1, max(self.start[i], i - 20) - 1, -1), np.arange(i, min(self.stop[i], i + 20))):
            # Do not let the next loss of the track colour this contact.
            k = k[abs(self.t[k] - self.t[k[0]]) < 0.65]
            gaps = np.flatnonzero(abs(np.diff(self.t[k])) > 0.45)
            sides.append(k[: gaps[0] + 1] if len(gaps) else k)
        before, after = sides
        return contact_rejection(
            patches[order[before]],
            patches[order[after]],
            self.box[before],
            self.box[after],
            min(self.conf[k[:6]].mean() for k in sides),
        )


def ranked_occlusions(
    tracks: pl.DataFrame, patches: np.ndarray, *, frame_size=(1920, 1080)
) -> tuple[list[Switch], list[Switch]]:
    """Return every ranked boundary and the subset vetoed by the first check."""
    if patches.shape != (len(tracks), 32, 16, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected one BGR patch of size 16×32 per observation')
    if tracks.is_empty():
        return [], []
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate observations')
    ordered = tracks.with_row_index('_pos').sort('track_id', 'ts')
    if not np.isfinite(ordered.select('track_id', 'ts', 'frame_id', 'x1', 'y1', 'x2', 'y2', 'conf').to_numpy()).all():
        raise ValueError('Invalid observations')
    # Reuse the five regional histograms on the same scale as sqrt(frequency).
    features = appearance(np.empty((len(tracks), 0), np.float32), patches).reshape(-1, 5, 13) * 5
    order = ordered['_pos'].to_numpy()
    recording = _Contacts(ordered, features[order], frame_size)
    m = recording.m
    seen = {}
    chosen = []
    rejected = []
    for group in (recording.exchanges(), recording.short()):
        for _, indices, reason in sorted(group, key=lambda e: -e[0]):
            if any(any(abs(m.time[i] - t) <= 1.0 for t in seen.get(m.ids[i], ())) for i in indices):
                continue
            # Apply the veto after ranking. Retain the exclusion interval
            # so that a weaker neighbour cannot replace a rejected contact.
            veto = None if reason == 'motion_exchange' else recording.rejection(indices[0], patches, order)
            for n, i in enumerate(indices):
                seen.setdefault(m.ids[i], []).append(m.time[i])
                code = 'short_return' if n and reason != 'motion_exchange' else reason
                key = (int(m.ids[i]), int(m.frame[i]), ordered['review_team'][int(i)])
                chosen.append(Switch(*key, code))
                if veto:
                    rejected.append(Switch(*key, veto))
    return sorted(chosen, key=lambda c: (c.track_id, c.frame_id)), sorted(
        rejected, key=lambda c: (c.track_id, c.frame_id)
    )


def review_occlusions(
    tracks: pl.DataFrame, patches: np.ndarray, *, frame_size=(1920, 1080)
) -> tuple[list[Switch], list[Switch]]:
    """Return accepted boundaries and withheld candidates with their veto reason."""
    ranked, rejected = ranked_occlusions(tracks, patches, frame_size=frame_size)
    veto = {(c.track_id, c.frame_id) for c in rejected}
    return [c for c in ranked if (c.track_id, c.frame_id) not in veto], rejected


def find_occlusions(tracks: pl.DataFrame, patches: np.ndarray, *, frame_size=(1920, 1080)) -> list[Switch]:
    """Propose cuts before manual protection. Pass to apply_splits on a copy."""
    return review_occlusions(tracks, patches, frame_size=frame_size)[0]
