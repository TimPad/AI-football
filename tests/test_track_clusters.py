"""Группы похожих фрагментов: центрированный SigLIP 2, средняя связь, запрет одновременности, устойчивые номера."""

import numpy as np

from aifootball.analytics.track_clusters import (
    OVERLAP_S,
    THRESHOLD,
    average_linkage,
    clash_matrix,
    cluster_fragments,
    fragment_vectors,
)

DIMS = 768


def axis(i):
    v = np.zeros(DIMS)
    v[i] = 1.0
    return v


def frames(direction, count=3, common=None):
    """Кадры фрагмента: направление человека, по желанию с большой общей для всех кадров составляющей."""
    base = direction if common is None else direction + common
    return np.stack([base + 0.01 * axis(700 + k) for k in range(count)]).astype(np.float32)


def fragment(track_id, team, start, end):
    return {'track_id': track_id, 'team': team, 'intervals': [[start, end]]}


def with_cosine(c):
    return np.stack([axis(0), c * axis(0) + np.sqrt(1 - c * c) * axis(1)])


def test_constants_match_the_measurement():
    assert (THRESHOLD, OVERLAP_S) == (0.45, 0.3)


def test_centring_removes_what_all_frames_share():
    common = 5 * axis(10)
    raw = {1: frames(axis(1), common=common), 2: frames(axis(2), common=common)}
    first, second = (r.mean(0) / np.linalg.norm(r.mean(0)) for r in raw.values())
    assert first @ second > 0.9
    v = fragment_vectors(raw)
    assert np.isclose(np.linalg.norm(v[1]), 1) and v[1] @ v[2] < THRESHOLD
    clusters = cluster_fragments([fragment(1, 'A', 0, 10), fragment(2, 'A', 20, 30)], raw)
    assert clusters[1][0] != clusters[2][0]


def test_similar_fragments_merge_and_dissimilar_do_not():
    allowed = np.zeros((2, 2), bool)
    assert sorted(map(sorted, average_linkage(with_cosine(0.6), allowed))) == [[0, 1]]
    assert sorted(map(sorted, average_linkage(with_cosine(0.2), allowed))) == [[0], [1]]


def test_merging_stops_when_the_average_falls_below_the_threshold():
    # 0 и 1 похожи (0,9); 2 похож на 0 на 0,5, а на 1 на 0,1: среднее с группой 0,3 < 0,45 — остаётся один.
    b = (0.1 - 0.9 * 0.5) / np.sqrt(0.19)
    v = np.stack(
        [
            axis(0),
            0.9 * axis(0) + np.sqrt(0.19) * axis(1),
            0.5 * axis(0) + b * axis(1) + np.sqrt(1 - 0.25 - b * b) * axis(2),
        ]
    )
    assert np.allclose(v @ v.T, [[1, 0.9, 0.5], [0.9, 1, 0.1], [0.5, 0.1, 1]])
    assert sorted(map(sorted, average_linkage(v, np.zeros((3, 3), bool)))) == [[0, 1], [2]]


def test_fragments_seen_together_are_never_in_one_group():
    banned = clash_matrix([[[0, 10]], [[5, 15]], [[20, 30]]])
    assert banned[0, 1] and banned[1, 0] and not banned[0, 2] and not banned[1, 2]
    same = np.stack([axis(0)] * 2)
    assert sorted(map(sorted, average_linkage(same, clash_matrix([[[0, 10]], [[5, 15]]])))) == [[0], [1]]


def test_a_short_touch_at_a_handoff_is_allowed():
    banned = clash_matrix([[[0, 10]], [[9.8, 20]]])
    assert not banned[0, 1]
    assert clash_matrix([[[0, 10]], [[9.6, 20]]])[0, 1]
    assert clash_matrix([[[0, 1], [50, 60]], [[55, 70]]])[0, 1]


def test_a_third_fragment_seen_with_a_member_stays_out():
    # 0 и 1 — один человек в разное время; 2 похож на обоих, но виден вместе с 1.
    v = np.stack([axis(0)] * 3)
    banned = clash_matrix([[[0, 10]], [[20, 30]], [[25, 40]]])
    groups = average_linkage(v, banned)
    assert not any(1 in g and 2 in g for g in groups)


def people(*directions):
    return {tid: frames(d) for tid, d in directions}


def test_teams_never_share_a_group():
    raw = people((1, axis(1)), (2, axis(1)), (3, axis(2)), (4, axis(3)))
    clusters = cluster_fragments(
        [fragment(1, 'A', 0, 10), fragment(2, 'B', 20, 30), fragment(3, 'A', 40, 50), fragment(4, 'B', 60, 70)], raw
    )
    assert clusters[1][0] != clusters[2][0]


def test_numbers_go_team_a_then_b_by_total_time():
    raw = people((1, axis(1)), (2, axis(2)), (3, axis(3)))
    clusters = cluster_fragments([fragment(1, 'A', 0, 300), fragment(2, 'A', 300, 350), fragment(3, 'B', 0, 400)], raw)
    assert {tid: c for tid, (c, _) in clusters.items()} == {1: 0, 2: 1, 3: 2}


def test_equal_time_is_ordered_by_start_then_by_track():
    raw = people((1, axis(1)), (2, axis(2)), (3, axis(3)), (4, axis(4)))
    clusters = cluster_fragments(
        [fragment(1, 'A', 50, 150), fragment(2, 'A', 10, 110), fragment(4, 'A', 200, 300), fragment(3, 'A', 200, 300)],
        raw,
    )
    assert {tid: c for tid, (c, _) in clusters.items()} == {2: 0, 1: 1, 3: 2, 4: 3}


def test_same_input_gives_the_same_groups():
    raw = people(*[(tid, axis(tid % 4)) for tid in range(1, 13)])
    fragments = [fragment(tid, 'A' if tid % 2 else 'B', tid * 20, tid * 20 + 15) for tid in range(1, 13)]
    assert cluster_fragments(fragments, raw) == cluster_fragments(fragments, raw)


def test_fit_is_one_alone_and_lower_for_the_odd_member():
    far = 0.9 * axis(1) + np.sqrt(0.19) * axis(5)
    raw = people((1, axis(1)), (2, axis(1)), (3, axis(1)), (4, far), (5, axis(2)), (6, axis(3)), (7, axis(4)))
    fragments = [fragment(tid, 'A', tid * 20, tid * 20 + 15) for tid in range(1, 5)]
    fragments += [fragment(5, 'A', 0, 200), fragment(6, 'B', 0, 10), fragment(7, 'B', 30, 40)]
    clusters = cluster_fragments(fragments, raw)
    group = clusters[1][0]
    assert clusters[2][0] == clusters[3][0] == clusters[4][0] == group
    assert clusters[4][1] < min(clusters[1][1], clusters[2][1], clusters[3][1])
    assert clusters[5][1] == 1.0
    assert all(round(fit, 3) == fit and -1 <= fit <= 1 for _, fit in clusters.values())


def test_fragment_without_frames_gets_no_group():
    raw = people((1, axis(1)), (2, axis(2)))
    raw[3] = np.zeros((0, DIMS), np.float32)
    fragments = [fragment(1, 'A', 0, 10), fragment(2, 'A', 20, 30), fragment(3, 'A', 40, 50), fragment(4, 'B', 0, 9)]
    assert set(cluster_fragments(fragments, raw)) == {1, 2}
    assert cluster_fragments(fragments, {}) == {}
