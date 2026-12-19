import numpy as np
import polars as pl
from scripts.eval_packaged_groups import assess
from scripts.eval_track_clusters import simulate


def test_workload_includes_rejected_members_and_ungrouped_remainder():
    frags = [
        {'seconds': 25, 'player': 'a'},
        {'seconds': 7, 'player': 'b'},
        {'seconds': 8, 'player': 'b'},
        {'seconds': 6, 'player': 'a'},
    ]
    result = simulate(frags, np.zeros((4, 1)), [[0, 1, 2], [3]], min_group_s=20)
    assert result['shown'] == 3
    assert result['mixed'] == 1
    assert result['wrong'] == 2  # основной игрок определяется по времени, не по количеству фрагментов
    assert result['first'] == (3, 25 / 46)
    assert result['gallery_wrong'] == 0
    assert result['remaining'] == 3
    assert result['decisions'] + result['remaining'] == 6  # плохая группировка может увеличить работу


def test_chain_audit_separates_mixed_tracks_and_missing_or_out_of_range_labels():
    index = {
        'tracks': [
            {'track_id': i, 'role': 'player', 'team': 'A' if i < 7 else 'B', 'intervals': [[i, i + 1]]}
            for i in range(1, 8)
        ],
        'groups': [{'track_ids': [1, 2, 3, 4, 5, 6]}],
    }
    labels = pl.DataFrame(
        {
            'key': ['1_0', '2_0', '3_0', '4_0', '4_1', '5_0', '6_0'],
            'ts': [1, 2, 3, 4, 5, 5, 7.5],
            'player': ['a', 'a', 'b', 'b', 'c', 'c', 'c'],
        },
        strict=False,
    )
    assert assess(index, labels, 'A') == {'tracks': 6, 'cards': 1, 'same': 1, 'different': 1, 'mixed': 2, 'unknown': 1}
    assert assess(index, labels, 'B')['cards'] == 1
