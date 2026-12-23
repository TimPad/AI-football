"""Resolve merged detections by checking both sides of the contact and nearby tracks."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from aifootball.perception.occlusion_checks import _kit
from aifootball.perception.reciprocal_switches import _iou
from aifootball.perception.switch_continuity import _Paths
from aifootball.perception.teammate_switches import Switch


@dataclass
class ContactReview:
    accepted: list[Switch]
    withdrawn: list[Switch]
    uncertain: list[Switch]
    returns: list[Switch]


def _same_player(paths, i, start, end, patches, order):
    """Distinguish a screen or an exit from a real change of target."""
    m = paths.m
    if m.dt[i] > 0.25 or m.scale[i] > 0.25 or m.jump[i] > 0.55:
        return None
    j, k = m.partner[i - 1], m.partner[i]
    if min(j, k) < 0 or paths.ids[j] != paths.ids[k]:
        return None
    # A single box grows over two players. One edge stays close to the
    # original position while the neighbour disappears behind the merge.
    edges = np.abs(paths.box[i, ::2] - paths.box[i - 1, ::2])
    merged = (
        paths.w[i] > 1.35 * paths.w[i - 1]
        and min(edges) < 0.1 * m.height[i]
        and m.overlap[i] > 0.4
        and m.jump[i] < 0.24
    )
    # Alternatively, after a short gap the two boxes continue to separate
    # with the same left/right ordering and no appreciable width change.
    exiting = (
        m.overlap[i - 1] > 0.3
        and 0.08 < m.overlap[i] < m.overlap[i - 1]
        and (paths.x[i - 1] - paths.x[j]) * (paths.x[i] - paths.x[k]) > 0
        and 0.75 * paths.w[i - 1] < paths.w[i] < 1.25 * paths.w[i - 1]
        and i + 3 < end
        and m.overlap[i + 1 : i + 4].max() < 0.15
    )
    if not (merged or exiting):
        return None
    local = np.arange(start, end)
    t = m.time[local] - m.time[i]
    clear = paths.valid[local] & (m.overlap[local] < 0.30)
    before = local[clear & (t > -1.6) & (t < -0.45)][:12]
    after = local[clear & (t > 0.55) & (t < 1.6)][-12:]
    middle = local[(t >= -0.55) & (t < 0.45)]
    if min(len(before), len(after), len(middle)) < 4:
        return None
    # Require consistent shorts in the outer windows AND a transient extra
    # jersey colour in the middle. Same-colour kits alone cannot veto a cut.
    prior, contact, later = (_kit(patches[order[x]]) for x in (before, middle, after))
    shared = np.minimum(prior[2], later[2]).sum()
    temporary = np.maximum(contact[:2] - np.maximum(prior[:2], later[:2]), 0).sum(axis=1)
    # Do not suppress a lasting change of a strongly coloured jersey, even
    # when the two players have matching shorts.
    if np.minimum(prior[0], later[0]).sum() < 0.3 * min(prior[0].sum(), later[0].sum()):
        return None
    if shared >= 0.30 and shared >= 0.4 * max(prior[2].sum(), later[2].sum()) and min(temporary) > 0.08:
        return 'screen' if merged else 'contact_exit'
    return None


def _mixed_box(paths, i, frame_rows):
    """A low-confidence box combines the head of one player and legs of another."""
    box = paths.box
    neighbours = frame_rows[paths.ids[frame_rows] != paths.ids[i]]
    if len(neighbours) < 2:
        return False
    overlap = _iou(box[neighbours], np.broadcast_to(box[i], (len(neighbours), 4)))
    candidates = neighbours[overlap > 0.22]
    if len(candidates) < 2:
        return False
    top, bottom = ((box[candidates, 1::2] - box[i, 1::2]) / paths.m.height[i]).T
    if np.any((abs(top) < 0.15) & (abs(bottom) < 0.15)):
        return False
    return bool(np.any((abs(top) < 0.12) & (bottom < -0.25)) and np.any((top > 0.2) & (bottom > -0.12)))


def _copied_return(paths, i, stop):
    """Verify an A-B-A tail using two independently visible neighbouring tracks."""
    m = paths.m
    tail = np.arange(i, stop)
    if len(tail) < 3 or m.overlap[tail].min() < 0.55:
        return None
    partner = m.partner[tail]
    ids = paths.ids[partner]
    changes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    if len(changes) != 1 or changes[0] < 2 or not paths.valid[partner].all():
        return None
    jump = i + changes[0]
    if m.jump[jump] < 0.25 or m.scale[jump] < 0.2:
        return None
    # A large intersection on its own can be caused by a merged crop.
    if (np.abs(paths.box[tail, 1::2] - paths.box[partner, 1::2]) > 0.12 * m.height[tail, None]).any():
        return None
    origin = ids[-1]
    a, _ = paths.bounds(paths.ids[i])
    pre = np.arange(max(a, i - 12), i)
    pre = pre[(m.time[i] - m.time[pre] < 0.6) & (m.overlap[pre] > 0.5)]
    if not np.any(paths.ids[m.partner[pre]] == origin):
        return None
    for j in (partner[0], partner[-1]):
        start, end = paths.bounds(paths.ids[j])
        if m.time[start] >= m.time[i] or m.time[end - 1] <= m.time[stop - 1]:
            return None
    return int(jump)


def review_context(
    tracks: pl.DataFrame, patches: np.ndarray, accepted: list[Switch], ranked: list[Switch], *, frame_size=(1920, 1080)
) -> ContactReview:
    """Check isolated proposals only. Never undo paired switches or earlier vetoes."""
    if patches.shape != (len(tracks), 32, 16, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected BGR observations')
    if not accepted:
        return ContactReview([], [], [], [])
    if tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Duplicate observations')
    rows = tracks.with_row_index('_pos').sort('track_id', 'ts')
    paths = _Paths(rows, frame_size)
    order = rows['_pos'].to_numpy()
    m = paths.m
    indices = [paths.index(c) for c in accepted]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate accepted boundary')
    known = defaultdict(set)
    for c in [*accepted, *ranked]:
        known[c.track_id].add(paths.index(c))
    paired = set()
    for pos, c in enumerate(accepted):
        if c.reason == 'short_return':
            if not pos or accepted[pos - 1].track_id != c.track_id:
                raise ValueError('Unpaired return')
            paired.update((indices[pos - 1], indices[pos]))
    frame_order = np.argsort(m.frame)
    frames = m.frame[frame_order]
    result = ContactReview([], [], [], [])
    for cut, i in zip(accepted, indices, strict=True):
        if (
            cut.reason not in ('short_contact', 'occlusion_gap', 'edge_jump', 'reacquired_profile', 'contact_jump')
            or i in paired
        ):
            result.accepted.append(cut)
            continue
        a, b = paths.bounds(cut.track_id)
        if b - i <= 5 and m.time[b - 1] - m.time[i] < 0.25:
            if b - i >= 2 and paths.conf[i:b].mean() < 0.55 and m.dt[i] > 0.14:
                lo, hi = np.searchsorted(frames, [m.frame[i], int(m.frame[i]) + 1])
                if _mixed_box(paths, i, frame_order[lo:hi]) and m.overlap[i:b].max() < 0.60:
                    result.uncertain.append(replace(cut, reason='mixed_tail'))
                    continue
            j = _copied_return(paths, i, b)
            result.accepted.append(cut)
            if j is not None and not any(abs(m.time[j] - m.time[p]) <= 1 for p in known[cut.track_id] if p != i):
                back = Switch(cut.track_id, int(m.frame[j]), rows['review_team'][j], 'copied_return')
                result.returns.append(back)
                result.accepted.append(back)
        else:
            veto = _same_player(paths, i, a, b, patches, order)
            if veto:
                result.withdrawn.append(replace(cut, reason=veto))
            else:
                result.accepted.append(cut)
    return result
