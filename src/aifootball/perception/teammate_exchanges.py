"""Find simultaneous reversals between field tracks with the same assigned team.

Only propose boundaries. The caller must validate both new paths in calibrated
court coordinates before changing either. The on-screen relative displacement
cancels camera translation and is normalized by apparent player height.
"""

import numpy as np
import polars as pl

from aifootball.perception.camera_motion import BOX
from aifootball.perception.visibility import _pairs


class _Pairs:
    def __init__(self, rows, features, kit):
        field = (
            (rows if '_sample' in rows.columns else rows.with_row_index('_sample'))
            .filter((pl.col('role') == 'player') & pl.col('team').is_in(['A', 'B']))
            .sort('track_id', 'frame_id')
        )
        self.rows = field['_sample'].to_numpy()
        self.id = field['track_id'].to_numpy()
        self.team = field['team'].to_numpy()
        self.ts = field['ts'].to_numpy()
        self.frame = field['frame_id'].to_numpy()
        self.clean = (field['in_pitch'] & (field['visibility'] == 'clean')).fill_null(False).to_numpy()
        self.features = features
        self.kit = kit
        self.box = field.select(BOX).to_numpy().astype(float)
        self.center = (self.box[:, :2] + self.box[:, 2:]) / 2
        self.height = self.box[:, 3] - self.box[:, 1]

    def meetings(self):
        order = np.argsort(self.frame, kind='stable')
        frame = self.frame[order]
        hits = []
        for i, j, iou in _pairs(frame, self.box[order]):
            a, b = order[i], order[j]
            good = (iou >= 0.1) & (self.id[a] != self.id[b]) & (self.team[a] == self.team[b])
            if np.any(good):
                hits.append(np.column_stack([a[good], b[good]]))
        if not hits:
            return
        a, b = np.vstack(hits).T
        ix = np.lexsort((self.frame[a], self.id[b], self.id[a]))
        a, b = a[ix], b[ix]
        split = (np.diff(self.id[a]) != 0) | (np.diff(self.id[b]) != 0) | (np.diff(self.ts[a]) > 0.5)
        for group in np.split(np.arange(len(a)), np.flatnonzero(split) + 1):
            if len(group) < 2:
                continue
            u, v = a[group], b[group]
            sep = (self.center[u] - self.center[v]) * [1, 1.25]
            d = np.linalg.norm(sep, axis=1) / np.maximum((self.height[u] + self.height[v]) * 0.5, 1)
            k = d.argmin()
            if d[k] <= 0.42:
                yield int(self.id[u[k]]), int(self.id[v[k]]), float(self.ts[u[k]])

    def window(self, track, peak):
        start, stop = self.id.searchsorted([track, track + 1])
        lo, hi = start + self.ts[start:stop].searchsorted([peak - 1.6, peak + 1.6])
        return np.arange(lo, hi)

    def appearance(self, a, b, peak):
        """Positive gains favour exchanged tails. Missing features never vote."""
        emb = []
        kit = []
        for before in (True, False):
            for z in (a, b):
                dt = (self.ts[z] - peak) * (-1 if before else 1)
                clean = self.rows[z[self.clean[z] & (dt > 0.18)]]
                if len(clean) < 3:
                    return None, None
                _, vectors = self.features.take(clean)
                if len(vectors) >= 2:
                    v = vectors.mean(axis=0)
                    emb.append(v / max(np.linalg.norm(v), 1e-6))
                kit.append(np.median(self.kit[clean], axis=0))
        sim = None
        if len(emb) == 4:
            u, v, w, x = emb
            sim = float((u - v) @ (x - w)) / 2

        def distance(i, j):
            return np.linalg.norm(kit[i] - kit[j], axis=-1).mean()

        gain = float(distance(0, 2) + distance(1, 3) - distance(0, 3) - distance(1, 2)) / 2
        return sim, gain

    def evaluate(self, first, second, peak):
        a, b = self.window(first, peak), self.window(second, peak)
        if min(len(a), len(b)) < 10:
            return
        _, u, v = np.intersect1d(self.frame[a], self.frame[b], return_indices=True)
        left, right = a[u], b[v]
        if len(left) < 10:
            return
        height = (self.height[left] + self.height[right]) * 0.5
        if np.any(height <= 0):
            return
        pos = (self.center[left] - self.center[right]) * [1, 1.55] / height[:, None]
        dt = self.ts[left] - peak
        # Fit only the separated runs on either side. A change of sign
        # corresponds exactly to interchanging both continuations.
        good = (abs(dt) > 0.13) & (abs(dt) < 0.85) & (abs(pos[:, 0]) > 0.27) & (abs(pos[:, 0]) < 2.8)
        if min((good & (dt < 0)).sum(), (good & (dt > 0)).sum()) < 4:
            return
        x = dt[good]
        original = pos[good]
        if original[x < 0, 0].mean() * original[x > 0, 0].mean() <= 0:
            return
        design = np.column_stack([np.ones(len(x)), x])

        def fit(y):
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            error = np.linalg.norm(design @ coef - y, axis=1).mean()
            return coef, error

        coef, error = fit(original * np.sign(x)[:, None])
        _, prior = fit(original)
        speed = np.linalg.norm(coef[1])
        gain = prior - error
        if speed < 0.8 or error > 0.16 or gain < 0.04:
            return
        target = -coef[0] @ coef[1] / speed**2
        if abs(target) > 0.31:
            return
        sim, kit = self.appearance(a, b, peak)
        if (sim is not None and sim < -0.025) or (kit is not None and kit < -6):
            return
        # Check the vertical order of the feet separately, and locate the cut.
        foot = (self.box[left, 3] - self.box[right, 3]) / height
        # Permit a brief loss of either box. A foot can disappear at
        # the very boundary, so also check the strongest gap adjacent to
        # a reversal, not just the first short crop inside the contact.
        near = (dt[:-1] < target + 0.23) & (dt[1:] > target - 0.23) & (np.diff(dt) <= 0.52)
        flipped = (foot[:-1] * foot[1:] < 0) & near
        jump = np.minimum(abs(foot[:-1]), abs(foot[1:]))
        options = np.flatnonzero(flipped & (jump > 0.05))
        skipped = (np.diff(u) > 1) | (np.diff(v) > 1)
        gaps = np.flatnonzero(near & skipped)
        if len(options):
            witness = 'feet_reversal'
            k = options[np.argmax(jump[options])]
            if len(gaps) == 1 and abs(np.diff(foot)[gaps[0]]) > abs(np.diff(foot)[k]):
                gap = gaps[0]
                if flipped[gap]:
                    k = gap
                elif (
                    sim is not None
                    and sim > 0
                    and jump[gap] < 0.05
                    and abs(dt[k] - dt[gap]) < 0.2
                    and min(self.height[left[gap + 1]], self.height[right[gap + 1]]) < 0.65 * height[gap]
                ):
                    # A clipped box briefly collapses onto the other player's
                    # support. Only shift a nearby reversal with ReID support.
                    k = gap
                    witness = 'clipped_after_reversal'

            frame = self.boundary(a, b, left[k], left[k + 1])
        elif (
            len(gaps) == 1
            and sim is not None
            and sim > 0.018
            and kit is not None
            and kit > 0
            and gain > 0.09
            and error < 0.09
        ):
            witness = 'appearance_after_occlusion'
            k = gaps[0]
            frame = int(self.frame[left[k + 1]])
        else:
            return
        if sim is None and abs(foot[k + 1] - foot[k]) < 0.3:
            return
        return dict(
            first=first,
            second=second,
            frame=frame,
            evidence=dict(
                mode='relative_motion',
                witness=witness,
                peak=float(peak),
                relative_speed=float(speed),
                fit_error=float(error),
                motion_gain=float(gain),
                feet_change=float(abs(np.diff(foot)[k])),
                skipped=bool(skipped[k]),
                reid_gain=sim,
                kit_gain=kit,
            ),
        )

    def boundary(self, a, b, left, right):
        # If one path goes missing, find where the still-visible path
        # changes its vertical support. A step at either end is possible.
        start, end = self.frame[left], self.frame[right]
        paths = [z[(self.frame[z] >= start) & (self.frame[z] <= end)] for z in (a, b)]
        z = max(paths, key=len)
        steps = np.abs(np.diff(self.box[z, 3]))
        return int(self.frame[z[1 + np.argmax(steps)]])


def teammate_candidates(rows, features, kit):
    """Yield the first affected frame, inclusive, on each pair of frozen paths.

    The features and kit banks use the original ``_sample`` index. At a loss
    of visibility the boundary need only be present in one of the paths.
    """
    if not len(rows) or features is None or kit is None:
        return
    view = _Pairs(rows, features, kit)
    for first, second, peak in view.meetings():
        candidate = view.evaluate(first, second, peak)
        if candidate is not None:
            yield candidate
