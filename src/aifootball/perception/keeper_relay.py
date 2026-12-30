"""Reconstruct a three-person crossing with a short, independently tracked keeper.

The first field player's ID disappears, then returns on the second player.
During that absence the first player has the ID of the returning keeper.
All three paths must close together. The caller validates and publishes them
as one plan, including all original observations.
"""

import numpy as np

from aifootball.perception.keeper_crossings import _other_rows, _Plan, _split
from aifootball.perception.keeper_handoff import _same
from aifootball.perception.keeper_repair import _coverage, _match


def _synchronous(v, a, b):
    return np.array_equal(v.frame[a], v.frame[b]) and np.array_equal(v.ts[a], v.ts[b])


def _continuous(v, z):
    pair = z[[0, -1]]
    return v.camera.continuous(v.frame[pair], v.ts[pair], {}, False) and all(
        v.step(i, j) is not None for i, j in zip(z[:-1], z[1:], strict=True)
    )


def _relay_window(v, main, new, team):
    # A nested pair separates into two boxes. The second keeper fills exactly
    # the anonymised interval while the original keeper ID is missing.
    unknown = np.flatnonzero(v.role[new] == 'unknown')
    if not 2 <= len(unknown) <= 8 or not 2 <= unknown[0] <= 8:
        return None
    local, hidden, tail = np.split(new, [unknown[0], unknown[-1] + 1])
    if (
        not _same(v, local, 'goalkeeper', team)
        or not _same(v, hidden, 'unknown', None)
        or not _same(v, tail, 'goalkeeper', team)
        or v.clean[np.r_[local, hidden]].any()
        or not 0 < v.ts[tail[0]] - v.ts[hidden[-1]] <= 0.35
        or v.ts[hidden[-1]] - v.ts[local[0]] > 0.4
    ):
        return None
    head, exit_field = _split(v, main, v.frame[hidden[0]])
    shared = head[-len(local) :]
    if (
        not _synchronous(v, shared, local)
        or v.clean[shared].any()
        or not np.all(_coverage(v.box[shared], v.box[local]) >= 0.9)
        or not len(exit_field)
        or not 0 < v.ts[exit_field[0]] - v.ts[hidden[-1]] <= 0.08
    ):
        return None
    return head, exit_field, local, hidden, tail


def _participants(v, team, local, hidden):
    """Require one short keeper, one ending field path and one returning path."""
    keepers, ending, returning = [], [], []
    contact = np.r_[local, hidden]
    for i in _other_rows(v, hidden[-1]):
        z = v.seq[v.ids[i]]
        if _same(v, z, 'goalkeeper', team) and _synchronous(v, z, hidden):
            keepers.append(z)
        elif _same(v, z, 'player', team):
            before, after = _split(v, z, v.frame[i])
            if len(before) and v.ts[i] == v.ts[hidden[-1]] and 0 < v.ts[local[0]] - v.ts[before[-1]] <= 0.2:
                returning.append((before, after))
    for i in _other_rows(v, hidden[-2]):
        z = v.seq[v.ids[i]]
        if i == z[-1] and _same(v, z, 'player', team) and _synchronous(v, z[1 - len(contact) :], contact[:-1]):
            ending.append(z)
    if len(keepers) != 1 or len(ending) != 1 or len(returning) != 1:
        return None
    return keepers[0], ending[0], *returning[0]


def _separating(v, short, ending, returning, contact, participants):
    # While the wide field box covers both bodies its outside edge stays
    # visible. Require continuation on that same side, allowing either direction.
    a = ending[1 - len(contact) :]
    cluster = np.r_[a, short, contact, returning[0]]
    if v.clean[cluster].any() or not v.inside[cluster].all():
        return False
    for i in contact:
        rows = _other_rows(v, i)
        others = rows[~np.isin(v.ids[rows], participants)]
        if np.any(_coverage(v.box[others], v.box[i : i + 1]) > 0.3):
            return False
    if not np.all(_coverage(v.box[a], v.box[contact[:-1]]) >= 0.8):
        return False
    cover = _coverage(v.box[short], v.box[contact[-len(short) :]])
    if not (np.all((cover > 0.1) & (cover < 0.8)) and cover[0] - cover[-1] > 0.1):
        return False
    left, middle, right = v.box[[returning[0], contact[-1], short[-1]]][:, [0, 2]]
    width = middle[1] - middle[0]
    side = left.mean() - middle.mean()
    if not (abs(side) > 0.6 * width and side * (right.mean() - middle.mean()) < 0):
        return False
    edge = 0 if side < 0 else 2
    return bool(np.all(abs(v.box[a, edge] - v.box[returning[0], edge]) < 0.25 * width))


def relay(v, k, plan: _Plan):
    """Propose all three routes or none. The caller runs _validate on success."""
    z = v.seq[k]
    goalie = np.flatnonzero(v.role[z] == 'goalkeeper')
    team = v.team[z[0]]
    if team not in ('A', 'B') or not len(goalie):
        return 'labels'
    start, body, end = np.split(z, [goalie[0], goalie[-1] + 1])
    if (
        not _same(v, start, 'player', team)
        or not _same(v, body, 'goalkeeper', team)
        or not _same(v, end, 'player', team)
        or v.clean[start].any()
        or v.ts[body[0]] - v.ts[start[0]] > 0.8
    ):
        return 'labels'
    candidates = []
    for new in v.seq.values():
        if v.frame[end[0]] <= v.frame[new[0]] < v.frame[end[-1]] and v.role[new[0]] == 'goalkeeper':
            window = _relay_window(v, z, new, team)
            if window:
                candidates.append(window)
    if len(candidates) != 1:
        return 'no_unique_relay'
    head, exit_field, local, hidden, tail = candidates[0]
    # Two stretches of labels change on the original path without a new
    # inter-track link. Validate them as well, right up to a clean keeper.
    clean = body[v.clean[body]]
    if (
        not len(clean)
        or not _continuous(v, head[: v.rank[clean[0]] + 1])
        or not _continuous(v, head[v.rank[clean[-1]] :])
    ):
        return 'unanchored'
    participants = _participants(v, team, local, hidden)
    if participants is None:
        return 'ambiguous_paths'
    short, ending, first, second = participants
    contact = np.r_[local, hidden]
    sources = (z, v.seq[v.ids[tail[0]]], short, ending, v.seq[v.ids[first[0]]])
    if len({int(v.raw[q[0]]) for q in sources}) != len(sources) or any(
        np.any(v.raw[q] != v.raw[q[0]]) for q in sources
    ):
        return 'mixed_sources'
    if not _separating(v, short, ending, second, contact, [v.ids[q[0]] for q in sources]):
        return 'ambiguous_exit'
    # Field kits may be identical. Use the clean profiles to distinguish
    # both from the keeper, and the continuous outside edge for their order.
    if not (
        plan.evidence(v, 'keeper', head, tail, 0.85, 30, 20)
        and plan.evidence(v, 'field', first, exit_field, 0.85, 25, 20)
        and plan.evidence(v, 'outside', ending, second, 0.75, 20, 25)
    ):
        return 'appearance'
    wrong = _match(v.profile(head, True), v.profile(exit_field, False))['cosine']
    plan.event.update(direct=wrong, contact=v.frame[contact].tolist())
    if not wrong + 0.12 <= min(plan.event['appearance'][name]['cosine'] for name in ('keeper', 'field')):
        return 'weak_margin'
    plan.path(k, team, 'goalkeeper', head, short, tail)
    plan.path(int(v.ids[first[0]]), team, 'player', first, contact, exit_field)
    plan.path(int(v.ids[ending[0]]), team, 'player', ending, second)
    return None
