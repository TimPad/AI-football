"""Find missed identity changes outside the original occlusion proposal pool."""

from collections import defaultdict

import numpy as np
import polars as pl

from aifootball.perception.occlusion_checks import _kit
from aifootball.perception.teammate_switches import Switch, _Match, appearance


def _distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


class _Discovery:
    def __init__(self, rows, patches, frame_size):
        m = self.m = _Match(rows, frame_size, use_review_teams=False)
        self.t = m.time
        self.ids = m.ids.astype(np.int64)
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        self.centres = (self.box[:, :2] + self.box[:, 2:]) * 0.5
        self.conf = rows['conf'].to_numpy()
        self.valid = (
            rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
            & rows['in_pitch'].fill_null(False).to_numpy()
        )
        self.inside = (self.box[:, :2] > 3).all(1) & (self.box[:, 2:] < np.array(frame_size) - 3).all(1)
        self.patches = patches
        self.order = rows['_pos'].to_numpy()
        self.ready = self.valid & (m.height >= 44) & (self.conf >= 0.18)
        self.edges = np.flatnonzero(
            self.ready
            & np.roll(self.ready, 1)
            & (self.ids == np.roll(self.ids, 1))
            & (m.dt > 0)
            & (m.dt <= 1.25)
            & ((m.dt >= 0.20) | (m.jump >= 0.16) | (m.overlap >= 0.44) & (m.jump >= 0.08))
        )
        self.edges = self.edges[self.edges > 0]
        self.features = None

    def _window(self, i, seconds=0.68):
        lo, hi = np.searchsorted(self.ids, [self.ids[i], self.ids[i] + 1])
        a, b = lo + np.searchsorted(self.t[lo:hi], [self.t[i - 1] - seconds, self.t[i] + seconds])
        return np.arange(a, i), np.arange(i, b)

    def profiles(self):
        # Compute histograms only for samples involved in a plausible break.
        indices = np.unique(np.clip(self.edges[:, None] + np.arange(-22, 22), 0, len(self.t) - 1))
        self.features = np.zeros((len(self.t), 5, 13), dtype=np.float32)
        for start in range(0, len(indices), 8192):
            k = indices[start : start + 8192]
            self.features[k] = appearance(np.empty((len(k), 0)), self.patches[self.order[k]]).reshape(-1, 5, 13) * 5

    def _stable(self, k):
        h = self.features[k]
        avg = h.mean(0)
        return avg, _distance(h, avg).mean()

    def observations(self):
        m = self.m
        for i in self.edges:
            if m.scale[i] > 0.7 or not (self.inside[i] or self.inside[i - 1]):
                continue
            left, right = self._window(i)
            left, right = left[-20:], right[:20]
            one = left[self.ready[left] & self.inside[left]]
            two = right[self.ready[right] & self.inside[right]]
            if min(len(one), len(two)) == 0:
                continue
            a, b = one[-5:], two[:5]
            before, pre = self._stable(a)
            after, post = self._stable(b)
            change = _distance(before, after)
            direct = change.mean()
            if direct < 0.32:
                continue
            u = one[m.clean[one]]
            v = two[m.clean[two]]
            origin = self.features[u[-12:] if len(u) >= 4 else one[-10:]].mean(0)
            end = self.features[v[:12] if len(v) >= 4 else two[:10]].mean(0)
            far = _distance(origin, end)
            drift = (_distance(before, origin) + _distance(after, end)).mean()
            contact = max(m.overlap[a].max(), m.overlap[b].max())
            strength = direct - (pre + post) * 0.5
            yield i, left, right, u, v, change, far, drift, contact, strength

    def _distinct(self, left, right):
        # Hue evidence survives zoom and exposure changes. For achromatic
        # outfits require a strong brightness shift in two separate regions.
        u, v = self.patches[self.order[left[-12:]]], self.patches[self.order[right[:12]]]
        old, new = _kit(u), _kit(v)
        match = np.minimum(old, new).sum(1)

        def central(x):
            return x[:, 5:21, 4:12].reshape(len(x), 2, -1, 3).mean((0, 2))

        old_body, new_body = central(u), central(v)
        shift = old_body - new_body
        colour = np.linalg.norm(shift - shift.mean(1, keepdims=True), axis=1)
        change = np.linalg.norm(shift, axis=1)
        # A patch can pick up an opponent's shirt without changing target.
        # Require a change across the torso and hips, or a switch between
        # two very different brightness levels (e.g. black and white).
        difference = abs(old - new).sum(1)
        if max(match[:2]) > 0.33 or max(match[:2]) > 0.25 and max(colour) < 80:
            return False
        chroma = max(colour) > 30 and min(colour) > 16 and difference[0] + difference[2] > 0.90
        contrast = (
            change[0] > 95
            and change[1] > 40
            and (max(colour) > 15 or min(change) > 140)
            and match[0] < 0.16
            and min(old_body[0].mean(), new_body[0].mean()) < 68
        )
        return chroma or contrast

    def individual(self):
        m = self.m
        for i, left, right, u, v, change, far, drift, contact, strength in self.observations():
            jump, gap = m.jump[i], m.dt[i]
            score = 0.5 * (far.mean() + change.mean()) + 0.4 * strength - 0.2 * drift
            if (
                min(len(u), len(v)) >= 3
                and far.mean() >= 0.57
                and min(far[1:3]) > 0.55
                and strength > 0.14
                and (gap >= 0.25 or jump > 0.18 or contact > 0.44)
                and drift < 0.78
                and (contact > 0.15 or min(len(u), len(v)) >= 8)
            ):
                reason = 'reacquired_profile'
            elif (
                min(len(left), len(right)) <= 6
                and m.scale[i] < 0.50
                and contact > 0.28
                and jump > 0.26
                and change.mean() > 0.53
                and min(change[1:3]) > 0.40
                and strength > 0.24
                and drift < 0.55
            ):
                reason = 'edge_jump'
            elif (
                contact > 0.42
                and jump > 0.25
                and m.scale[i] < 0.36
                and far.mean() > 0.50
                and change.mean() > 0.52
                and min(change[1:3]) > 0.45
                and strength > 0.22
            ):
                reason = 'contact_jump'
            else:
                continue
            if self.inside[i - 1] and self.inside[i] and self._distinct(left, right):
                yield score, (i,), reason

    def diversions(self):
        # A horizontal box (e.g. a save) briefly becomes a standing figure
        # and then reverts. Require the two breaks and a return in appearance.
        m = self.m
        ratio = (self.box[:, 2] - self.box[:, 0]) / m.height
        for i in self.edges[(m.jump[self.edges] > 0.2) & (m.overlap[self.edges] > 0.25)]:
            if ratio[i - 1] < 1.05 or ratio[i] > 0.7 or m.dt[i] > 0.55 or m.height[i] < 1.4 * m.height[i - 1]:
                continue
            left, right = self._window(i)
            for j in right[2:10]:
                if (
                    ratio[j] < 1.05
                    or m.jump[j] < 0.2
                    or m.height[j] > 0.75 * m.height[i]
                    or self.t[j] - self.t[i] > 0.5
                ):
                    continue
                pre = self.features[left[-4:]].mean(0)
                middle = self.features[i:j].mean(0)
                post = self.features[right[right >= j][:4]].mean(0)
                contrast = min(_distance(pre, middle).mean(), _distance(middle, post).mean())
                if contrast > max(0.45, _distance(pre, post).mean() + 0.1):
                    yield contrast, (i, j), 'brief_diversion'
                break

    def handoffs(self):
        # A tracker may briefly place two boxes on one player. Look for an
        # abrupt collision followed by the other box jumping away, or for
        # a final detection that lands directly on a continuing neighbour.
        m = self.m
        for i in self.edges[(m.overlap[self.edges] >= 0.50) & (m.jump[self.edges] > 0.32) & (m.dt[self.edges] < 0.14)]:
            j = m.partner[i]
            if j < 0 or not self.ready[j] or not self.inside[i] or m.scale[i] > 0.48:
                continue
            if (i + 1 == len(self.t) or self.ids[i] != self.ids[i + 1]) and m.jump[i] > 0.42 and m.overlap[i] > 0.58:
                left, _ = self._window(i)
                if len(left) >= 5 and m.overlap[i - 1] < 0.26:
                    yield m.jump[i], (i,), 'terminal_overlap'
            for y in range(j + 1, min(j + 4, len(self.t))):
                if self.ids[j] != self.ids[y] or self.t[y] - self.t[j] > 0.14:
                    break
                if m.jump[y] < 0.28 or m.scale[y] > 0.48 or not self.ready[y]:
                    continue
                # Both jumps must reverse relative location. Ignore synchronous
                # pans or a pair of boxes collapsing in the same direction.
                u = self.centres[i] - self.centres[i - 1]
                v = self.centres[y] - self.centres[y - 1]
                if u @ v > -0.45 * np.linalg.norm(u) * np.linalg.norm(v):
                    continue
                if m.overlap[y] >= m.overlap[i] or m.overlap[i - 1] >= m.overlap[i]:
                    continue
                yield m.jump[i] + m.jump[y], (i, y), 'staggered_exchange'
                break

    def exchanges(self):
        # A simultaneous loss may hide the entire intersection. Compare
        # relative positions at the ends of the gap to cancel common pan.
        m = self.m
        k = self.edges[(m.dt[self.edges] >= 0.14) & (m.dt[self.edges] < 0.85) & (m.scale[self.edges] < 0.4)]
        k = k[np.argsort(self.t[k])]
        for z, i in enumerate(k):
            for j in k[z + 1 :]:
                if self.t[j] - self.t[i] > 0.09:
                    break
                if self.ids[i] == self.ids[j] or abs(self.t[i - 1] - self.t[j - 1]) > 0.09:
                    continue
                a, b = self._window(i, 0.45)
                c, d = self._window(j, 0.45)
                rel = []
                for x, y in [(a, c), (b, d)]:
                    _, p, q = np.intersect1d(m.frame[x], m.frame[y], return_indices=True)
                    x, y = x[p], y[q]
                    rel.append(2 * (self.centres[x] - self.centres[y]) / (m.height[x] + m.height[y])[:, None])
                previous, following = rel
                if min(len(previous), len(following)) < 3:
                    continue
                start = previous[-3:].mean(0)
                end = following[:3].mean(0)
                # Reject an ordinary crossing if the players were already
                # converging rapidly before disappearing and then separating.
                if (
                    len(previous) >= 6
                    and len(following) >= 6
                    and np.linalg.norm(previous[-6:-3].mean(0)) > np.linalg.norm(start) + 0.14
                    and np.linalg.norm(following[3:6].mean(0)) > np.linalg.norm(end) + 0.14
                ):
                    continue
                gain = np.linalg.norm(start - end) - np.linalg.norm(start + end)
                if (
                    gain < 0.65
                    or np.linalg.norm(start + end) > 0.42
                    or min(np.linalg.norm(start), np.linalg.norm(end)) < 0.32
                    or max(np.linalg.norm(start), np.linalg.norm(end)) > 1.6
                ):
                    continue
                p, q, h, w = [self.features[x].mean(0) for x in (a[-10:], b[:10], c[-10:], d[:10])]
                straight = _distance(p, q).mean() + _distance(h, w).mean()
                swap = _distance(p, w).mean() + _distance(h, q).mean()
                if swap <= straight + 0.08 and swap < 1.10:
                    yield gain, (i, j), 'gap_exchange'


def discover_switches(
    tracks: pl.DataFrame, patches: np.ndarray, ranked: list[Switch], *, frame_size=(1920, 1080)
) -> list[Switch]:
    """Additional proposals for a single recording. Apply manual protection afterwards."""
    if patches.shape != (len(tracks), 32, 16, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected BGR observations')
    if tracks.is_empty():
        return []
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate observations')
    rows = tracks.with_row_index('_pos').sort('track_id', 'ts')
    if not np.isfinite(rows.select('track_id', 'frame_id', 'ts', 'x1', 'y1', 'x2', 'y2', 'conf').to_numpy()).all():
        raise ValueError('Invalid observations')
    search = _Discovery(rows, patches, frame_size)
    search.profiles()
    seen = defaultdict(list)
    for cut in ranked:
        lo, hi = np.searchsorted(search.ids, [cut.track_id, cut.track_id + 1])
        k = np.flatnonzero(search.m.frame[lo:hi] == cut.frame_id)
        if len(k) != 1:
            raise ValueError('Unknown prior proposal')
        seen[cut.track_id].append(search.t[lo + k[0]])
    cuts = []
    for group in (search.diversions(), search.exchanges(), search.handoffs(), search.individual()):
        for _, indices, reason in sorted(group, key=lambda z: -z[0]):
            if reason == 'brief_diversion' and any(
                abs(s - search.t[i]) <= 1 for i in indices for s in seen[search.ids[i]]
            ):
                continue
            for i in indices:
                track = int(search.ids[i])
                if reason != 'brief_diversion' and any(abs(s - search.t[i]) <= 1 for s in seen[track]):
                    continue
                cuts.append(Switch(track, int(search.m.frame[i]), rows['review_team'][int(i)], reason))
                seen[track].append(search.t[i])
    return sorted(cuts, key=lambda c: (c.track_id, c.frame_id))
