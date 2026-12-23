"""Synthetic V26 tests. No organizer data, media files or model weights."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from scripts.eval_motion_links import CUTOFF

from aifootball.analytics.imm_cascade import Support, chain_conflicts
from aifootball.analytics.imm_recovery import Context, Evidence, context, duplicate_seam, part_agreement, recover


def boxes(start, count):
    return np.array([[t / 25, 10, 0, 50, 100] for t in range(start, start + count)], dtype=float)


def test_duplicate_requires_same_boxes_at_every_shared_frame():
    a = boxes(0, 5)
    b = boxes(3, 5)
    b[:, [1, 3]] += 5
    assert duplicate_seam(a, b, 0.04) and duplicate_seam(b, a, 0.04)
    assert duplicate_seam(a, boxes(4, 4), 0.04)
    b[0, [1, 3]] += 18
    assert not duplicate_seam(a, b, 0.04)
    assert not duplicate_seam(a, boxes(2, 5), 0.04)
    assert not duplicate_seam(a, boxes(5, 5), 0.04)
    assert not duplicate_seam(a, boxes(3, 5), 0.01)
    assert not duplicate_seam(a, boxes(3, 5)[[0, 2, 3, 4]], 0.04)


def track(i, start, end):
    return dict(track_id=i, team='A', role='player', intervals=[[start, end]])


def test_duplicate_never_overrides_cross_group_overlap_or_owner():
    review = dict(tracks=[track(1, 0, 1.01), track(2, 1, 2), track(3, 3, 4)], groups=[{'track_ids': [1, 2]}])
    rows = [dict(key='a', a=2, b=3)]

    def check(owners, protected=()):
        return chain_conflicts(rows, review, owners, protected, duplicate=lambda i, j: True)

    assert chain_conflicts(rows, review, {}, []) == {'a': 'overlap'}
    assert not check({})
    assert check({3: 'p'}) == {'a': 'overlap'}
    assert check({1: 'q', 3: 'p'}) == {'a': 'conflict'}
    assert check({}, [2]) == {'a': 'protected'}
    review['groups'] = []
    rows.append(dict(key='b', a=1, b=2))
    assert check({}) == {'a': 'overlap', 'b': 'overlap'}


def test_parts_match_distinct_samples_even_when_reordered():
    crops = np.zeros((4, 128, 64, 3), np.uint8)
    crops[:, :105] = np.array([[10, 10, 240], [10, 230, 10], [230, 10, 10], [185, 185, 185]])[:, None, None, :]
    crops[:, 105:, 12:52] = crops[:, :23, 12:52]
    assert min(part_agreement(crops, crops[::-1])) > 0.99
    assert max(part_agreement(crops, crops[[0, 0, 0, 0]])) < 0.1
    assert part_agreement(crops, crops[:2]) == (0, 0, 0, 0)


def test_view_uses_same_edge_and_camera_correction():
    pair = dict(left=[[0, 0, 20, 40, 120]], right=[[1, 300, 20, 340, 120]])
    obs = dict(left=[[0, 0, 0]], right=[[1, 0, 0]], cam=0.9)
    view = context(pair, obs, (340, 200))
    assert not view.edge and view.pan == pytest.approx(3)
    assert context(pair, dict(obs, right=[[1, 3, 0]]), (340, 200)).pan == pytest.approx(0)
    assert context(pair, obs, (340, 120)).feet_clipped
    assert context(dict(pair, right=[[1, 20, 15, 60, 115]]), obs, (340, 200)).edge
    with pytest.raises(ValueError):
        context(pair, obs, (0, 120))


def test_same_appearance_alone_is_insufficient():
    evidence = Evidence(Support(1.3, 0.8, 0.8, 0.9), (0.85, 0.9, 0.8, 0.7), Context(False, False, 0, 1))
    row = dict(gap=1, sim=0.8, BiKF=0.85)

    def rule(e, **opts):
        return e.rule(row, anchored=False, backed=False, **opts)

    assert rule(evidence) is None
    assert rule(replace(evidence, view=Context(False, False, 3, 0.1))) is None
    assert rule(replace(evidence, view=Context(False, False, 3, 0.9))) == 'pan'
    clipped = replace(evidence, view=Context(True, False, 0, 1))
    assert rule(clipped) == 'edge'
    assert rule(replace(clipped, parts=(0.9, 0.1, 0.2, 0.8))) is None
    assert rule(replace(clipped, local=Support(None, 0.8, 0.8, 0.9))) is None
    assert rule(replace(clipped, local=Support(1, 0.8, 0.8, 0.4))) is None
    assert rule(replace(clipped, local=Support(0.35, 0.8, 0.1, 0.9), parts=(0.9, 0.9, 0.9, 0.1))) is None
    assert clipped.rule(row, anchored=True, backed=False) is None
    assert clipped.rule(row, anchored=True, backed=True) == 'bridge'
    assert replace(clipped, local=Support(1, 0.9, 0.1, 0.9)).rule(row, anchored=True, backed=True) is None
    row['gap'] = 0.35
    assert rule(replace(evidence, local=Support(0.4, 0.8, 0.8, 0.9))) == 'short'


@pytest.mark.parametrize('reverse', [False, True])
def test_anchor_needs_an_opposite_v25_link_not_another_recovery(reverse):
    original = dict(
        run={'tracks': dict(tracks=[track(i, i, i + 0.5) for i in [1, 2, 3]], groups=[])},
        ass={'1': dict(player_id='p'), '3': dict(player_id='p')},
        protected=[],
    )
    rows = [
        dict(key=str(i), a=i, b=i + 1, label='anchor', g='g', gap=0.5, sim=0.75, IMM=1, CSRT=0, BiKF=0.5)
        for i in (1, 2)
    ]
    reference, other = rows[::-1] if reverse else rows
    reference['CSRT'] = 1
    pairs = {r['key']: dict(left=boxes(1, 4).tolist(), right=boxes(10, 4).tolist()) for r in rows}
    obs = {r['key']: dict(fwd=[0, 1.5], rev=[0, None], left=[[0, 0, 0]], right=[[1, 1, 0]], cam=1) for r in rows}
    red = np.full((6, 128, 64, 3), [10, 5, 220], dtype=np.uint8)

    def run(snapshot):
        return recover(rows, snapshot, pairs, obs, lambda _: red, {}, 0.04, (340, 180), CUTOFF)

    data = deepcopy(original)
    result = run(data)
    assert data == original
    assert result['base'] == {reference['key']}
    assert result['recovered'] == {other['key']: 'bridge'}
    data['ass']['3']['player_id'] = 'q'
    assert not run(data)['recovered']
    reference['CSRT'] = 0
    assert not run(original)['recovered']
