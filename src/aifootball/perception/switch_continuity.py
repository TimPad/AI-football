"""Check spatial continuity and recover transfers between overlapping boxes."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import polars as pl

from aifootball.perception.teammate_switches import Switch, _Match


class _Paths:
    def __init__(self, rows, frame_size):
        self.m = m = _Match(rows, frame_size, use_review_teams=False)
        self.width = frame_size[0]
        self.ids = m.ids.astype(np.int64)
        self.box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
        self.x = (self.box[:, 0] + self.box[:, 2]) / 2
        self.w = self.box[:, 2] - self.box[:, 0]
        self.conf = rows['conf'].to_numpy()
        self.valid = (
            rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
            & rows['in_pitch'].fill_null(False).to_numpy()
            & (self.conf >= 0.18)
            & (m.height >= 44)
        )
        # Short bridge tracks may end before the role classifier assigns a label.
        self.bridge_sample = self.valid | (
            (rows['role'] == 'unknown').fill_null(False).to_numpy()
            & rows['in_pitch'].fill_null(False).to_numpy()
            & (self.conf >= 0.5)
            & (m.height >= 44)
        )
        self.steps = np.flatnonzero(
            self.valid & np.roll(self.valid, 1) & (self.ids == np.roll(self.ids, 1)) & (m.dt > 0) & (m.dt < 0.15)
        )
        self.steps = self.steps[self.steps > 0]

    def bounds(self, track):
        return np.searchsorted(self.ids, [track, track + 1])

    def index(self, cut):
        a, b = self.bounds(cut.track_id)
        pos = np.flatnonzero(self.m.frame[a:b] == cut.frame_id)
        if len(pos) != 1 or not pos[0]:
            raise ValueError('Expected an interior track observation')
        return a + pos[0]

    def bridge(self, i, partner):
        """A third, short track covers the gap, connecting both endpoints."""
        m = self.m
        a, b = self.bounds(self.ids[partner])
        if partner != a or b - a < 3 or m.overlap[i - 1] < 0.4 or not self.bridge_sample[a:b].all():
            return False
        if not 0 < m.time[i] - m.time[b - 1] <= 0.1 or np.max(m.dt[a + 1 : b]) > 0.14:
            return False
        chain = np.r_[i - 1, a:b, i]
        # Check both joins and the intermediate path. An isolated contact
        # at the start is not enough to assert continuity.
        displacement = np.diff(self.box[chain], axis=0)
        return np.max(np.abs(displacement) / m.height[chain[:-1], None]) < 0.28 and np.max(
            m.height[chain]
        ) < 1.25 * np.min(m.height[chain])

    def crossing(self, i, partner, stop):
        """A partially hidden box reappears on the far side of the same neighbour."""
        m = self.m
        j = m.partner[i]
        if (
            j < 0
            or self.ids[j] != self.ids[partner]
            or m.overlap[i - 1] < 0.4
            or self.w[i] >= 0.65 * self.w[i - 1]
            or m.scale[i] > 0.2
            or stop - i < 5
        ):
            return False
        if (self.x[i - 1] - self.x[partner]) * (self.x[i] - self.x[j]) >= 0:
            return False
        if np.max(m.dt[partner + 1 : j + 1], initial=0) > 0.14:
            return False
        after = np.arange(i, min(stop, i + 25))
        reveal = after[(m.time[after] - m.time[i] < 0.9) & (m.overlap[after] < 0.12)]
        return bool(
            len(reveal) >= 3
            and np.median(self.w[reveal]) > 1.3 * self.w[i]
            and abs(self.box[i - 1, 1] - self.box[i, 1]) < 0.15 * m.height[i]
        )

    def continuation(self, i, reason):
        # Do not veto individual halves of exchanges or paired returns.
        if reason not in ('short_tail', 'short_contact', 'occlusion_gap'):
            return None
        m = self.m
        start, stop = self.bounds(self.ids[i])
        h = m.height[i]
        if (
            stop - i <= 6
            and m.overlap[i] > 0.40
            and h > 1.2 * m.height[i - 1]
            and self.conf[i:stop].mean() < 0.55
            and self.w[i] < 1.25 * self.w[i - 1]
            and abs(self.box[i, 1] - self.box[i - 1, 1]) < 0.12 * h
            and abs(self.x[i] - self.x[i - 1]) < 0.22 * h
            and m.time[stop - 1] - m.time[i] < 0.25
        ):
            return 'partial_body'
        if reason != 'occlusion_gap' or not 0.14 < m.dt[i] <= 0.8 or m.jump[i] >= 1:
            return None
        j = m.partner[i - 1]
        if j >= 0 and self.bridge(i, j):
            return 'bridged_gap'
        if j >= 0 and self.crossing(i, j, stop):
            return 'passing_behind'
        if stop - i <= 20 and i - start >= 4 and m.scale[i] < 0.22 and m.time[stop - 1] - m.time[i] < 0.6:
            # Follow a consistent outward pan all the way to the clipped edge.
            for edge, direction in [(self.box[:, 0], -1), (self.width - self.box[:, 2], 1)]:
                if (
                    edge[i] < 0.08 * h
                    and np.count_nonzero(edge[i:stop] < 4) >= 2
                    and np.all(direction * np.diff(self.x[i - 4 : i + 1]) > 0)
                    and np.min(direction * (self.x[i:stop] - self.x[i])) > -0.1 * h
                ):
                    return 'outward_exit'
        return None

    def transfers(self):
        """The last few boxes copy another track after leaving a first overlap."""
        m = self.m
        steps = self.steps
        for i in steps[(m.jump[steps] > 0.25) & (m.overlap[steps] > 0.48) & (m.overlap[steps - 1] > 0.4)]:
            start, stop = self.bounds(self.ids[i])
            if not 2 <= stop - i <= 6 or i - start < 4 or m.time[stop - 1] - m.time[i] > 0.25:
                continue
            tail = np.arange(i, stop)
            partner = m.partner[tail]
            if not self.valid[tail].all() or m.overlap[tail].min() < 0.43:
                continue
            previous = m.partner[i - 1]
            j = partner[0]
            if (
                self.ids[j] == self.ids[previous]
                or not np.all(self.ids[partner] == self.ids[j])
                or not self.valid[partner].all()
            ):
                continue
            # The destination existed before the change and keeps moving
            # independently after the copied tail ends.
            a, b = self.bounds(self.ids[j])
            if (
                j > a
                and partner[-1] + 1 < b
                and m.dt[j] < 0.15
                and m.dt[partner[-1] + 1] < 0.15
                and abs(self.x[j - 1] - self.x[i - 1]) > 0.2 * m.height[i - 1]
            ):
                yield i, 'copied_tail'

    def separations(self):
        """A box widens over two players, then leaves its old location to its neighbour."""
        m = self.m
        steps = self.steps
        for i in steps[
            (m.overlap[steps - 1] > 0.5)
            & (self.w[steps] > 1.45 * self.w[steps - 1])
            & (m.jump[steps] > 0.12)
            & (m.jump[steps] < 0.5)
        ]:
            j = m.partner[i - 1]
            if j + 1 >= len(self.ids) or self.ids[j + 1] != self.ids[j] or not 0.16 < m.dt[j + 1] < 0.8:
                continue
            a, b = self.bounds(self.ids[i])
            pre = np.arange(max(a, i - 18), i)
            shared = pre[(m.overlap[pre] > 0.5) & (m.time[i] - m.time[pre] < 0.7)]
            if np.count_nonzero(self.ids[m.partner[shared]] == self.ids[j]) < 2:
                continue
            h = m.height[i]
            origin = self.x[i - 1]
            direction = np.sign(self.x[i] - origin)
            # Locate the first narrow, separate box, not the start of the merge.
            after = np.arange(i, min(b, i + 24))
            clear = after[
                (self.w[after] < 0.85 * self.w[i])
                & (direction * (self.x[after] - origin) > 0.32 * h)
                & self.valid[after]
                & (m.time[after] - m.time[i] < 0.75)
            ]
            if not len(clear):
                continue
            k = clear[0]
            if k + 2 >= b or abs(m.time[k] - m.time[j + 1]) > 0.25 or not self.valid[j + 1]:
                continue
            if (
                abs(self.x[j + 1] - origin) < 0.2 * h
                and abs(self.box[j + 1, 1] - self.box[i - 1, 1]) < 0.2 * h
                and np.all(direction * (self.x[k : k + 3] - self.x[j + 1]) > 0.32 * h)
                and m.time[k + 2] - m.time[k] < 0.2
            ):
                yield k, 'separated_pair'


def refine_continuity(
    tracks: pl.DataFrame,
    accepted: list[Switch],
    ranked: list[Switch],
    *,
    frame_size=(1920, 1080),
) -> tuple[list[Switch], list[Switch], list[Switch]]:
    """Return final proposals, new transfers and withdrawn cuts before manual protection.

    Pass all previous proposals, including rejected ones, in ranked. Accepted
    may also contain additional discoveries. All earlier contacts block repeats.
    """
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate observations')
    if tracks.is_empty():
        if accepted or ranked:
            raise ValueError('Missing observations')
        return [], [], []
    rows = tracks.sort('track_id', 'ts')
    paths = _Paths(rows, frame_size)
    seen = defaultdict(list)
    for c in ranked:
        seen[c.track_id].append(paths.m.time[paths.index(c)])
    paired = set()
    indices = [paths.index(c) for c in accepted]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate accepted boundary')
    for pos, c in enumerate(accepted):
        if c.reason == 'short_return':
            if pos == 0 or accepted[pos - 1].track_id != c.track_id:
                raise ValueError('Unpaired return')
            paired.update((pos - 1, pos))
    kept, withdrawn, extra = [], [], []
    for pos, (c, i) in enumerate(zip(accepted, indices, strict=True)):
        seen[c.track_id].append(paths.m.time[i])
        reason = None if pos in paired else paths.continuation(i, c.reason)
        if reason is None:
            kept.append(c)
        else:
            withdrawn.append(replace(c, reason=reason))
    for i, reason in sorted([*paths.transfers(), *paths.separations()]):
        track = int(paths.ids[i])
        time = paths.m.time[i]
        if any(abs(time - other) <= 1 for other in seen[track]):
            continue
        extra.append(Switch(track, int(paths.m.frame[i]), rows['review_team'][int(i)], reason))
        seen[track].append(time)
    return kept + extra, extra, withdrawn
