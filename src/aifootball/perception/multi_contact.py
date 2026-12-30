"""Joint recovery of two successive outfield exchanges and a clipped sideline seam.

A reciprocal swap between two IDs is unsafe if a third player lost their raw
path during the same encounter. Identify both contacts on the frozen paths,
then require support for each exit before offering any route for publication.
"""

from collections import defaultdict

import numpy as np

from aifootball.perception.field_exchanges import _field
from aifootball.perception.keeper_crossings import _split
from aifootball.perception.keeper_repair import _coverage, _match
from aifootball.perception.keeper_sequences import _event


def _reversal(v, a, b):
    """Use simultaneous box tops. Feet are unreliable when one player hides the other.

    A sustained reversal must start with an abrupt change at an actual
    overlap, not drift through level as two people pass one another.
    """
    frame, i, j = np.intersect1d(v.frame[a], v.frame[b], assume_unique=True, return_indices=True)
    if len(frame) < 6:
        return None
    x, y = a[i], b[j]
    box, other = v.box[x], v.box[y]
    scale = np.maximum(1, (box[:, 3] - box[:, 1] + other[:, 3] - other[:, 1]) / 2)
    relative = (box[:, 1] - other[:, 1]) / scale
    overlap = _coverage(box, other)
    proposals = []
    for pos in np.flatnonzero(np.abs(np.diff(relative)) >= 0.18) + 1:
        if pos < 4 or pos == len(frame) - 1 or v.ts[x[-1]] - v.ts[x[pos]] > 0.5:
            continue
        if np.max(np.diff(v.ts[x[pos - 4 : pos + 2]])) > 0.10:
            continue
        sign = np.sign(relative[pos])
        before = sign * relative[pos - 4 : pos]
        after = sign * relative[pos:]
        if before[-1] > -0.07 or np.median(before) > -0.10 or np.min(after) < 0.035:
            continue
        if min(overlap[pos - 1 : pos + 1]) < 0.45 or (v.clean[x[pos]] or v.clean[y[pos]]):
            continue
        proposals.append(int(frame[pos]))
    return proposals[0] if len(proposals) == 1 else None


def _upright(v, entry, exit_path):
    """Measure the exit only after posture recovers from a fall or a deep crouch."""
    height = v.box[exit_path, 3] - v.box[exit_path, 1]
    width = v.box[exit_path, 2] - v.box[exit_path, 0]
    normal = np.median(v.box[entry, 3] - v.box[entry, 1])
    limit = v.ts[exit_path[0]] + 8
    return exit_path[
        v.clean[exit_path] & (height >= 0.8 * normal) & (height >= 1.5 * width) & (v.ts[exit_path] <= limit)
    ]


def _three_players(v, plan, first, second, third, middle, exit_path, split_a, split_b):
    """The displaced raw path continues in the second half of the first ID.

    The first rival keeps their physical ID at the exit but their raw path
    follows the central player until the second contact. Both exchanges and
    the displaced raw join must agree with this ordering.
    """
    left, right = first[:split_a], first[split_a:]
    rival_in, rival_out = second[:split_b], second[split_b:]
    cut = _reversal(v, left, rival_in)
    again = _reversal(v, right, middle)
    if cut is None or again is None:
        return 'contact'
    a, b_short = _split(v, left, cut)
    b, relay = _split(v, rival_in, cut)
    c, a_short = _split(v, right, again)
    mid, last = _split(v, middle, again)
    plan.event.update(cut=cut, second_cut=again)
    if not (v.frame[relay[-1]] >= v.frame[b_short[-1]] and v.ts[a_short[-1]] < v.ts[exit_path[0]]):
        return 'order'
    if np.max(np.diff(v.ts[relay])) > 0.15 or np.max(np.diff(v.ts[a_short])) > 0.15:
        return 'sparse_contact'
    # Never use the collapsed or mixed boxes to build profiles.
    upright = _upright(v, third, last)
    for name, head, tail in (
        ('entry', a, mid),
        ('exit', mid, exit_path),
        ('whole', a, exit_path),
        ('first_rival', b, rival_out),
        ('displaced_raw', third, c),
        ('second_rival', third, upright),
    ):
        if not plan.evidence(v, name, head, tail, 0.86, 28, 22):
            return 'appearance'
    for name, head, tail in [('first_contact', a, rival_out), ('second_contact', mid, upright)]:
        if not plan.evidence(v, name, head, tail, -1, 255, 255):
            return 'missing_contrast'
        match = plan.event['appearance'][name]
        if match['cosine'] > 0.83 or match['shirt'] + match['shorts'] < 34:
            return 'weak_contrast'
    plan.path(int(v.ids[a[0]]), v.team[a[0]], 'player', a, relay, mid, a_short, exit_path)
    plan.path(int(v.ids[b[0]]), v.team[b[0]], 'player', b, b_short, rival_out)
    plan.path(int(v.ids[third[0]]), v.team[third[0]], 'player', third, c, last)
    return None


def _chains(v, paths):
    # Index raw ends including seams internal to a previously joined path.
    ends = defaultdict(list)
    starts = np.array([q[0] for q in paths.values()], dtype=int)
    for k, q in paths.items():
        for j in np.r_[np.flatnonzero(np.diff(v.raw[q])) + 1, len(q)]:
            ends[v.raw[q[j - 1]]].append((k, j))
    for k, first in paths.items():
        team = v.team[first[0]]
        for cut in np.flatnonzero(np.diff(v.raw[first])) + 1:
            edge = first[cut]
            t = v.ts[first[cut - 1]]
            if not (0.18 < v.ts[edge] - t <= v.limit and 0.25 < v.ts[first[-1]] - v.ts[edge] <= 2):
                continue
            origins = [
                p
                for p, j in ends[v.raw[edge]]
                if p != k
                and j == len(paths[p])
                and v.team[paths[p][-1]] != team
                and 0 < v.ts[edge] - v.ts[paths[p][-1]] <= 0.10
            ]
            if len(origins) != 1:
                continue
            third = paths[origins[0]]
            for start in starts[(v.ts[starts] > t) & (v.ts[starts] < v.ts[edge])]:
                d = int(v.ids[start])
                if v.team[start] == team or d in origins or v.ts[paths[d][-1]] <= v.ts[first[-1]]:
                    continue
                for other, pos in ends[v.raw[start]]:
                    second = paths[other]
                    if pos == len(second) or other in (k, d, origins[0]) or v.team[second[0]] == team:
                        continue
                    if not (
                        0 < v.ts[start] - v.ts[second[pos - 1]] <= 0.10
                        and v.ts[start] <= v.ts[second[pos]] < v.ts[edge]
                    ):
                        continue
                    dt = v.ts[starts] - v.ts[first[-1]]
                    for nxt in starts[(dt > 0) & (dt <= v.limit)]:
                        if v.team[nxt] != team or v.step(first[-1], nxt) is None:
                            continue
                        plan = _event('multi_chain', k)
                        plan.event['tracks'] = sorted([k, other, origins[0], d, int(v.ids[nxt])])
                        reason = _three_players(
                            v, plan, first, second, third, paths[d], paths[int(v.ids[nxt])], cut, pos
                        )
                        yield plan, reason


def _clipped(v, q, side):
    edge = v.box[q, 0] if side == 0 else v.v.frame_width - v.box[q, 2]
    return edge <= 2


def _witness(v, left, right, paths, side):
    """Another player enters from the same boundary below the new owner.

    A possible return is evidence for an incorrect bridge only. This
    observation alone is never permission to bridge a long gap.
    """
    matches = []
    for k, q in paths.items():
        if v.team[q[0]] != v.team[left[0]] or not _clipped(v, q[0], side):
            continue
        if not v.ts[right[0]] < v.ts[q[0]] <= v.ts[left[-1]] + 1.5:
            continue
        _, i, j = np.intersect1d(v.frame[right], v.frame[q], return_indices=True, assume_unique=True)
        if len(i) < 6 or not (v.box[right[i], 3] < v.box[q[j], 1]).all():
            continue
        if np.linalg.norm(v.xy[q[0]] - v.xy[left[-1]]) > 5:
            continue
        matches.append(k)
    return matches[0] if len(matches) == 1 else None


def _diverging(v, left, right, witness, event):
    """Use calibrated displacement to corroborate a clipped kit mismatch.

    The cropped arm alone cannot identify the player. Reject a camera
    change, negligible motion or a turn shared by both possible exits.
    """
    ends = [left[-1], witness[0]]
    if not v.camera.continuous(v.frame[ends], v.ts[ends], event, False):
        return False
    motion = []
    for q in (left, right, witness):
        half = len(q) // 2
        delta = np.median(v.xy[q[-half:]], axis=0) - np.median(v.xy[q[:half]], axis=0)
        length = np.linalg.norm(delta)
        if not np.isfinite(length) or length < 0.2:
            return False
        motion.append(delta / length)
    entry, exit_path, alternative = motion
    event['direction'] = dict(direct=float(entry @ exit_path), alternative=float(entry @ alternative))
    return entry @ exit_path < -0.5 and entry @ alternative > 0.55


def _separations(v, paths):
    fresh = int(max(v.ids.max(), v.raw.max(), v.frag.max())) + 1
    for k, q in paths.items():
        at = np.flatnonzero(np.diff(v.raw[q]) != 0) + 1
        if len(at) != 1:
            continue
        left, right = q[: at[0]], q[at[0] :]
        gap = v.ts[right[0]] - v.ts[left[-1]]
        if not (0.25 < gap <= v.limit and min(len(left), len(right)) >= 10):
            continue
        side = 0 if _clipped(v, left[-1], 0) else 1
        if not _clipped(v, left, side).all() or not _clipped(v, right[0], side):
            continue
        x, y = v.box[left], v.box[right]
        if (
            np.median((x[:, 2] - x[:, 0]) / np.maximum(1, x[:, 3] - x[:, 1])) > 0.2
            or np.max(x[:, 2] - x[:, 0]) > v.v.frame_width * 0.02
        ):
            continue
        if np.median((y[:, 2] - y[:, 0]) / np.maximum(1, y[:, 3] - y[:, 1])) < 0.34:
            continue
        if x[-1, 1] - y[0, 1] < 0.6 * (y[0, 3] - y[0, 1]) or np.median(y[:, 3]) >= np.median(x[:, 3]):
            continue
        witness = _witness(v, left, right, paths, side)
        if witness is None:
            continue
        plan = _event('multi_split', k)
        plan.event.update(tracks=[k], cut=int(v.frame[right[0]]), witness=witness, gap_s=float(gap))
        if not _diverging(v, left, right, paths[witness], plan.event):
            yield plan, 'direction'
            continue
        l, r = v.profile(left, True), v.profile(right, False)
        if l is None or r is None:
            yield plan, 'missing_profile'
            continue
        match = _match(l, r)
        plan.event['appearance']['seam'] = match
        if not (match['cosine'] < 0.80 and match['shorts'] > 40 and match['shirt'] > 25):
            yield plan, 'weak_contrast'
            continue
        plan.path(k, v.team[left[0]], 'player', left)
        plan.path(fresh, v.team[right[0]], 'player', right)
        fresh += 1
        yield plan, None


def multi_contacts(v):
    paths = {k: q for k, q in sorted(v.seq.items()) if k not in v.reserved and _field(v, q)}
    yield from _chains(v, paths)
    yield from _separations(v, paths)
