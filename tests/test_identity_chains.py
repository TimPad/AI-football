"""Synthetic track segments only. No organizer DB or model needed."""

from copy import deepcopy

import numpy as np
import pytest

from aifootball.analytics.identity_chains import (
    assemble,
    distinctive_links,
    kit_profile,
    plan_transfers,
    propose_extensions,
)


def part(i, start, end, raw=1, side='A'):
    return {'track_id': i, 'intervals': [[start, end]], 'team': side, 'role': 'player', 'split_from': raw}


def samples(lo, hi, x=0):
    return np.array([[t, x, 0, x + 40, 110] for t in range(lo, hi, 40)], float) / np.array([1000, 1, 1, 1, 1])


def scene():
    tracks = {1: part(1, 0, 1), 2: part(2, 1, 3), 3: part(3, 1.2, 2, 2)}
    boxes = {1: samples(0, 1000), 2: samples(1000, 3000), 3: samples(1200, 2000, 110)}
    return tracks, boxes, {1: 'owner', 2: 'owner'}, [[1, 3]], [[1, 3]], {1: 5, 2: 5, 3: 7}


def test_inherited_slice_only_and_no_writes():
    args = scene()
    before = deepcopy(args[0])
    (move,) = plan_transfers(*args)
    assert (move.target, move.displaced, move.simultaneous) == (3, 2, 20)
    assert (move.start, move.end) == (1.2, 2)
    assert args[0] == before and args[2] == {1: 'owner', 2: 'owner'}


@pytest.mark.parametrize(
    'which', ['mixed', 'excluded', 'auto', 'protected', 'manual', 'cut', 'other_team', 'absent', 'crowd', 'second']
)
def test_cannot_displace_unrelated_labels(which):
    t, pts, owners, groups, joins, parents = scene()
    opts = {}
    if which == 'mixed':
        owners[3] = 'other'
    if which == 'excluded':
        owners[3] = None
    if which == 'auto':
        opts['automatic'] = [1]
    if which == 'protected':
        opts['protected'] = [2]
    if which == 'manual':
        parents[2] = 6
    if which == 'cut':
        opts['breaks'] = [[2, 9]]
    if which == 'other_team':
        t[3]['team'] = 'B'
    if which == 'absent':
        pts.pop(2)
    if which == 'crowd':
        pts[3] = samples(1200, 2000, 6)
    if which == 'second':
        t[4] = part(4, 1.5, 2, 3)
        owners[4] = 'owner'
    assert not plan_transfers(t, pts, owners, groups, joins, parents, **opts)


def test_partial_duplicate_trims_the_free_end_not_the_owner():
    t = {1: part(1, 0, 1), 2: part(2, 0.8, 2, 2)}
    boxes = {1: samples(0, 1000), 2: samples(800, 2000, 3)}
    moves = plan_transfers(t, boxes, {1: 'a'}, [[1, 2]], [], {}, costs={(1, 2): 1})
    assert [(m.start, m.end, m.reason, m.displaced) for m in moves] == [(1, 2, 'trim', None)]
    boxes[2] = samples(800, 2000, 95)
    assert not plan_transfers(t, boxes, {1: 'a'}, [[1, 2]], [], {}, costs={(1, 2): 1})


def test_extend_machine_siblings_and_reject_manual_boundary():
    t = {1: part(1, 0, 0.4), 2: part(2, 0.4, 1), 3: part(3, 1, 2, 3)}
    pts = {1: samples(0, 400), 2: samples(400, 1000, 1), 3: samples(1000, 2000, 5)}
    joins = [[2, 3]]
    assert propose_extensions(t, pts, {}, joins, {1: 5, 2: 5}) == [(1, 2)]
    assert not propose_extensions(t, pts, {}, joins, {1: 4, 2: 5})
    assert not propose_extensions(t, pts, {1: None}, joins, {1: 5, 2: 5})
    assert not propose_extensions(t, pts, {}, joins, {1: 5, 2: 5}, breaks=[[1, 4]])
    pts[1] = samples(0, 400, 400)
    assert not propose_extensions(t, pts, {}, joins, {1: 5, 2: 5})


def test_no_forks_or_collisions():
    t = {i: part(i, i, i + 1, i) for i in range(8)}
    g = [[1, 2], [4, 5]]
    assert assemble(g, [(2, 4)], t, {}) == [(1, 2, 4, 5)]
    assert assemble(g, [(2, 4), (2, 6)], t, {}) == [(1, 2), (4, 5)]
    assert assemble(g, [(2, 4)], t, {1: 'a', 5: 'b'}) == [(1, 2), (4, 5)]
    assert assemble(g, [(2, 4)], t, {1: None}) == [(1, 2), (4, 5)]
    assert assemble(g, [(2, 4)], t, {}, breaks=[(2, 4)]) == [(1, 2), (4, 5)]
    assert assemble(g, [(5, 1)], t, {}) == [(1, 2), (4, 5)]
    with pytest.raises(ValueError):
        assemble([[1, 2], [2, 4]], [], t, {})


def test_two_pending_fragments_cannot_claim_same_owner_at_once():
    t = {1: part(1, 0, 1), 2: part(2, 1, 2), 3: part(3, 1.5, 2.5), 4: part(4, 2.5, 3)}
    pts = {i: samples(int(t[i]['intervals'][0][0] * 1000), int(t[i]['intervals'][0][1] * 1000)) for i in t}
    g = [[1, 2], [3, 4]]
    assert not plan_transfers(t, pts, {1: 'a', 4: 'a'}, g, g, {})


def test_rare_kit_is_only_an_anonymous_link():
    t = {i: part(i, i, i + 1, i) for i in range(10)}
    g = [[i, i + 1] for i in range(0, 10, 2)]
    crop = np.zeros((80, 20, 3), np.uint8)
    common = kit_profile([crop] * 4)
    crop[:12, :, 2] = 255
    crop[37:56, :, 2] = 255
    rare = kit_profile([crop] * 4)
    assert kit_profile([crop]) is None
    profiles = {i: rare if i < 4 else common for i in t}
    assert distinctive_links(t, g, g, {}, profiles) == [(1, 2)]
    assert not distinctive_links(t, g, g, {0: 'a'}, profiles)
    profiles[4] = profiles[5] = rare
    assert not distinctive_links(t, g, g, {}, profiles)


def test_end_to_end_an_automatic_extension_is_not_a_manual_join():
    from aifootball.analytics.identity_chains import plan_identity_chains

    t = [part(1, 0, 0.4), part(2, 0.4, 1), part(3, 1, 2, 3)]
    review = {'tracks': t, 'groups': [{'track_ids': [2, 3]}], 'manual_group_joins': [[2, 3]]}
    pts = {1: samples(0, 400), 2: samples(400, 1000, 1), 3: samples(1000, 2000, 5)}
    parents = {1: 5, 2: 5}
    result = plan_identity_chains(review, pts, {2: 'a', 3: 'a'}, parents, {})
    assert result.chains == ((1, 2, 3),)
    assert result.links == ((1, 2),)
    assert [v.target for v in result.transfers] == [1]
    assert not plan_identity_chains(review, pts, {2: 'a', 3: 'a'}, parents, {}, protected=[1]).transfers
    assert review['manual_group_joins'] == [[2, 3]] and review['groups'] == [{'track_ids': [2, 3]}]
