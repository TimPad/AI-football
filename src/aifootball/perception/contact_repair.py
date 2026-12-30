"""Find exchanges using clean, independent observations on both sides of a contact."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from aifootball.perception.camera_motion import BOX
from aifootball.perception.identity_switches import SECOND
from aifootball.perception.reciprocal_switches import contact_peaks
from aifootball.state.quality import POSITION_TOLERANCE_M


@dataclass(frozen=True)
class _Sample:
    color: np.ndarray
    vector: np.ndarray | None


def _sample(indices, lab, features):
    if len(indices) < 3:
        return None
    samples = lab[indices]
    color = np.median(samples, axis=0)
    if np.median(np.linalg.norm(samples - color, axis=1)) > 15:
        return None
    vector = None
    if features is not None:
        _, v = features.take(indices)
        if len(v) >= 2:
            avg = v.mean(0)
            norm = np.linalg.norm(avg)
            if norm >= 0.82:
                vector = avg / norm
    return _Sample(color, vector)


def _exchange(samples):
    """Compare two complete hypotheses. A single changing shirt is insufficient."""
    a, b, c, d = samples
    if any(v is None for v in samples):
        return None
    direct, cross = (a, b), (b, a)

    def distances(left):
        return np.array([np.linalg.norm(x.color - y.color) for x, y in zip(left, (c, d), strict=True)])

    straight, swapped = distances(direct), distances(cross)
    gain = straight - swapped
    event = {'color_direct': straight.tolist(), 'color_cross': swapped.tolist()}
    strong_reid = False
    if all(v.vector is not None for v in samples):
        same = np.array([a.vector @ c.vector, b.vector @ d.vector])
        other = np.array([b.vector @ c.vector, a.vector @ d.vector])
        event.update(reid_direct=same.tolist(), reid_cross=other.tolist())
        if (other - same).mean() < -0.035 or other.min() < 0.46:
            return None
        strong_reid = other.min() >= 0.76 and (other - same).min() >= 0.10 and (other - same).mean() >= 0.16
    if strong_reid and swapped.max() <= 23 and gain.min() >= -6:
        return dict(event, evidence='reid')
    # Under a large change in illumination, demand strong separation in both directions.
    if straight.min() >= 60 and swapped.max() <= 42 and gain.min() >= 32:
        return dict(event, evidence='contrast')
    if straight.min() >= 19 and swapped.max() <= 23 and gain.min() >= 6 and gain.mean() >= 16:
        return dict(event, evidence='color')
    return None


def _boundary(a, b, peak, t, xy, speed):
    """Find one clock boundary for both directions, penalising impossible steps."""
    cuts = np.unique(t[np.r_[a, b]])
    cuts = cuts[np.abs(cuts - peak) <= 0.45]
    i, j = np.searchsorted(t[a], cuts), np.searchsorted(t[b], cuts)
    keep = (i >= 3) & (j >= 3) & (i <= len(a) - 3) & (j <= len(b) - 3)
    if not keep.any():
        return None
    i, j, cuts = i[keep], j[keep], cuts[keep]
    left, right = np.stack([a[i - 1], b[j - 1]]), np.stack([b[j], a[i]])
    dt = t[right] - t[left]
    dist = np.linalg.norm(xy[right] - xy[left], axis=2)
    ratio = dist / (speed * dt + POSITION_TOLERANCE_M)
    feasible = ((dt > 0) & (dt <= 1) & np.isfinite(dist)).all(0)
    cost = np.where(feasible, ratio.max(0) + 0.7 * abs(cuts - peak), np.inf)
    k = cost.argmin()
    if not np.isfinite(cost[k]) or ratio[:, k].max() > 1.4:
        return None
    return int(a[i[k]]), int(b[j[k]])


def contact_changes(rows, xy, clean, features, speed):
    """Locate contact boundaries on rows sorted by raw ID and time."""
    raw = rows['raw_track_id'].to_numpy()
    t = rows['ts'].to_numpy()
    frame = rows['frame_id'].to_numpy()
    boxes = rows.select(BOX).to_numpy().astype(float)
    colors = rows.select('torso_l', 'torso_a', 'torso_b').to_numpy() * [0.5, 1, 1]
    good = clean & np.isfinite(xy).all(1)
    cuts = rows['split_reason'].is_not_null().to_numpy()
    movable = rows['split_reason'].is_in(['appearance', 'reid_change']).fill_null(False).to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(raw)) + 1, len(raw)]
    limits = {raw[l]: (l, r) for l, r in zip(bounds[:-1], bounds[1:], strict=True)}

    def window(track, peak):
        l, r = limits[track]
        start, stop = l + np.searchsorted(t[l:r], [peak - 2.1, peak + 2.1])
        return np.arange(start, stop)

    proposals = []
    active = defaultdict(list)
    for first, second, us in contact_peaks(raw, frame, np.rint(t * SECOND).astype('int64'), boxes):
        peak = us / SECOND
        a, b = window(first, peak), window(second, peak)
        if min(len(a), len(b)) < 6:
            continue
        profiles = []
        for idx in (a, b):
            valid = idx[good[idx]]
            before = valid[t[valid] < peak - 0.13][-16:]
            after = valid[t[valid] > peak + 0.13][:16]
            if min(len(before), len(after)) < 3:
                break
            profiles.append(_sample(before, colors, features))
            profiles.append(_sample(after, colors, features))
        if len(profiles) != 4:
            continue
        proof = _exchange([profiles[i] for i in [0, 2, 1, 3]])
        if not proof:
            continue
        pair = _boundary(a, b, peak, t, xy, speed)
        if not pair:
            continue
        existing = [idx[cuts[idx] & (abs(t[idx] - t[k]) < 0.65)] for k, idx in zip(pair, (a, b), strict=True)]
        if any(len(e) > 1 or (len(e) and not movable[e[0]]) for e in existing):
            continue
        replace = [int(e[0]) for e in existing if len(e)]
        event = dict(
            proof,
            peak_s=peak,
            raw_ids=[first, second],
            frames=[int(frame[k]) for k in pair],
            previous_frames=[int(frame[k]) for k in replace],
        )
        for track in (first, second):
            active[track].append((len(proposals), peak))
        proposals.append((pair, replace, event))
    for k, proof in _one_sided(raw, t, xy, good, colors, features, limits, cuts, speed):
        first, second = proof['raw_ids']
        peak = proof['peak_s']
        if any(abs(u - peak) < 1.3 and len(proposals[i][0]) == 2 for i, u in active[first] + active[second]):
            continue
        for track in (first, second):
            active[track].append((len(proposals), peak))
        proposals.append(((k,), [], dict(proof, frames=[int(frame[k])])))
    # Do not choose an arbitrary partner in a three-way collision.
    ambiguous = set()
    for items in active.values():
        items.sort(key=lambda x: x[1])
        for (i, u), (j, v) in zip(items, items[1:]):
            if v - u < 1.3:
                ambiguous.update((i, j))
    return [proposal for i, proposal in enumerate(proposals) if i not in ambiguous]


def _one_sided(raw, t, xy, good, colors, features, limits, cuts, speed):
    """A new box can emerge from a single merged box. Also check time reversal.

    Require three different samples: original, changed and the competing
    trajectory with the original appearance, visible at the same time.
    """
    order = np.argsort(t, kind='stable')
    times = t[order]
    for entering in (True, False):
        for other, (start, stop) in limits.items():
            n = start if entering else stop - 1
            if stop - start < 6 or not np.isfinite(xy[n]).all():
                continue
            anchor = t[n]
            lo, hi = np.searchsorted(times, [anchor - 0.12, anchor + 0.12])
            near = order[lo:hi]
            near = near[np.linalg.norm(xy[near] - xy[n], axis=1) < 1.9]
            for main in np.unique(raw[near]):
                if main == other:
                    continue
                l, r = limits[main]
                if t[l] > anchor - 0.4 or t[r - 1] < anchor + 0.4:
                    continue
                u, v = l + np.searchsorted(t[l:r], [anchor - 2.1, anchor + 2.1])
                idx = np.arange(u, v)
                around = idx[abs(t[idx] - anchor) < 0.5]
                if (
                    not len(around)
                    or cuts[around].any()
                    or (good[around].all() and np.diff(t[around]).max(initial=0) < 0.14)
                ):
                    continue
                # Both the new and continuing player must remain visible after separation.
                side = 1 if entering else -1
                local = idx[good[idx]]
                past = local[(t[local] - anchor) * side < -0.23]
                future = local[(t[local] - anchor) * side > 0.15]
                j, k = start + np.searchsorted(t[start:stop], [anchor - 1.45, anchor + 1.45])
                target = np.arange(j, k)
                target = target[good[target] & ((t[target] - anchor) * side > 0.15)]
                if min(len(past), len(future), len(target)) < 3:
                    continue
                if not entering:
                    past, future, target = past[::-1], future[::-1], target[::-1]
                before, after, alt = [_sample(z, colors, features) for z in (past[-14:], future[:14], target[:14])]
                if before is None or after is None or alt is None:
                    continue
                change = float(np.linalg.norm(before.color - after.color))
                distance = float(np.linalg.norm(before.color - alt.color))
                if (
                    change < 28
                    or distance > 18
                    or change - distance < 20
                    or np.linalg.norm(after.color - alt.color) < 24
                ):
                    continue
                if max(t[future].min(), t[target].min()) > min(t[future].max(), t[target].max()):
                    continue
                proof = dict(
                    color_direct=change,
                    color_cross=distance,
                    evidence='exit' if entering else 'entry',
                    peak_s=float(anchor),
                    raw_ids=[int(main), int(other)],
                )
                if before.vector is not None and alt.vector is not None:
                    sim = float(before.vector @ alt.vector)
                    proof['reid_cross'] = sim
                    if sim < 0.67 or (after.vector is not None and before.vector @ after.vector > sim + 0.025):
                        continue
                steps = (anchor - t[around]) * side
                dist = np.linalg.norm(xy[around] - xy[n], axis=1)
                ok = (steps > 0) & (steps <= 0.45) & (dist <= speed * steps + POSITION_TOLERANCE_M)
                if not ok.any():
                    continue
                # Compare error relative to attainable displacement. A late cut can
                # leave a continuation only one frame to cover a metre.
                score = np.where(ok, dist / (speed * steps + POSITION_TOLERANCE_M) + steps * 0.85, np.inf)
                last = around[score.argmin()]
                k = int(last + int(entering))
                if k <= l or k >= r or cuts[max(l, k - 2) : min(r, k + 3)].any():
                    continue
                yield k, proof
